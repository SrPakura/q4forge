"""QSA con ``torch.nn.attention.flex_attention`` v2 (Spec #5, Parte 2).

Ejecución documento por documento (usando ``cu_seqlens``) con dos rutas exactas
(100% paridad con el oráculo):

1. **Ruta rápida exacta (``T_d <= top_k_blocks * compress_ratio``, p. ej. 2.048)**:
   El indexador QSA selecciona el 100% de los bloques completos previos más el
   bloque parcial actual; no existen filas degeneradas. Por tanto la atención
   QSA es matemáticamente idéntica a causal estándar y se ejecuta directamente
   con ``F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)``
   (FlashAttention-2 / cuDNN nativo, sin materializar tablas ni BlockMask).

2. **Ruta dispersa rápida por documento (``T_d > top_k_blocks * compress_ratio``)**:
   - Bitmask compacta ``int32`` de forma ``[T_pad, n_kblk]`` (512 KiB para
     T_d=4.096 frente a los 64 MiB anteriores; cabe decenas de veces en L2).
   - ``mask_mod`` sin lecturas HBM a ``doc_ids`` ni ``kv_blk``:
     ``comp_blk = kv_idx >> 2`` en registros y 1 único load ``int32`` de L2
     ``((bitmask[q_idx, comp_blk >> 5] >> (comp_blk & 31)) & 1) != 0``.
   - ``BlockMask.from_kv_blocks`` construido directamente desde ``bitmask``
     (1 palabra de 32 bits == 1 bloque KV de 128 tokens) sin syncs CPU-GPU.
   - Padding por documento al siguiente múltiplo de 1024 (``t_bucket``:
     solo 6 buckets posibles en 2.049–8.192) con ``torch.compile(...,
     dynamic=False)`` para rendimiento estático óptimo sin explosión de
     recompilaciones.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import torch._dynamo.config as _dynamo_config

    if getattr(_dynamo_config, "recompile_limit", 8) < 64:
        _dynamo_config.recompile_limit = 64
except Exception:  # pragma: no cover - configuración defensiva
    pass

from torch.nn.attention.flex_attention import BlockMask, flex_attention

FLEX_BLOCK_SIZE = 128
BUCKET_SIZE = 1024

# Config de kernel validada para head_dim=256 en SM89 (RTX 4070, 99 KiB de
# shared memory por bloque). En fp32 se dobla la SMEM.
_KERNEL_OPTIONS = {
    torch.bfloat16: {
        "BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1,
        "bwd_BLOCK_M1": 32, "bwd_BLOCK_N1": 32, "bwd_BLOCK_M2": 32, "bwd_BLOCK_N2": 32,
    },
    torch.float32: {
        "BLOCK_M": 16, "BLOCK_N": 32, "num_stages": 1,
        "bwd_BLOCK_M1": 16, "bwd_BLOCK_N1": 16, "bwd_BLOCK_M2": 16, "bwd_BLOCK_N2": 16,
    },
}

# En SM80 (A100, 164 KiB opt-in), con head_dim=256 tiles 128x64/bwd 64x64
# excedían 255 registros/hilo provocando register spilling masivo (369 ms bwd).
# 64x64 fwd + 32x32 bwd cabe en registros sin spill y logra 2 CTAs/SM.
_KERNEL_OPTIONS_SM80 = {
    torch.bfloat16: {
        "BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1,
        "bwd_BLOCK_M1": 32, "bwd_BLOCK_N1": 32, "bwd_BLOCK_M2": 32, "bwd_BLOCK_N2": 32,
    },
}

_SMEM_CACHE: dict[int, int] = {}
_BITS_CACHE: dict[torch.device, torch.Tensor] = {}


def _smem_optin_bytes() -> int:
    """Shared memory por bloque (opt-in) del dispositivo CUDA actual."""
    try:
        idx = torch.cuda.current_device()
        if idx not in _SMEM_CACHE:
            _SMEM_CACHE[idx] = torch.cuda.get_device_properties(idx).shared_memory_per_block_optin
        return _SMEM_CACHE[idx]
    except Exception:  # pragma: no cover - sin CUDA
        return 99 * 1024


def _kernel_options(dtype: torch.dtype) -> dict:
    """Adaptativo segun shared memory: SM89 (99 KiB) intacto, SM80 (164 KiB)
    habilita tiles mayores para mayor throughput en A100."""
    if _smem_optin_bytes() >= 128 * 1024:  # SM80 A100: 164 KiB
        return _KERNEL_OPTIONS_SM80.get(dtype, _KERNEL_OPTIONS[torch.float32])
    return _KERNEL_OPTIONS.get(dtype, _KERNEL_OPTIONS[torch.float32])


def _get_bits(device: torch.device) -> torch.Tensor:
    bits = _BITS_CACHE.get(device)
    if bits is None:
        bits = 1 << torch.arange(32, device=device, dtype=torch.int32)
        _BITS_CACHE[device] = bits
    return bits


# Bucketing a múltiplos de 1024 + dynamic=False: solo 6 buckets en 2049-8192
# con formas estáticas (18% más rápido en steady state que dynamic=True).
_compiled_flex = torch.compile(flex_attention, dynamic=False)
_SM89_FALLBACK: set[int] = set()


def _run_flex(q, k, v, block_mask, dtype):
    """Llama al flex compilado con tiles SM80 (A100) y fallback seguro a SM89."""
    opts = _kernel_options(dtype)
    device = q.device.index or 0
    if device in _SM89_FALLBACK:
        opts = _KERNEL_OPTIONS.get(dtype, _KERNEL_OPTIONS[torch.float32])
    try:
        return _compiled_flex(q, k, v, block_mask=block_mask, enable_gqa=True, kernel_options=opts)
    except Exception as exc:  # pragma: no cover - solo en A100 con tiles SM80
        if opts is _KERNEL_OPTIONS.get(dtype, _KERNEL_OPTIONS[torch.float32]):
            raise
        print(
            f"[flex_qsa] WARNING: los tiles SM80 fallaron ({type(exc).__name__}: {exc}); "
            "fallback automático a los tiles SM89 validados en Spec #2."
        )
        _SM89_FALLBACK.add(device)
        opts = _KERNEL_OPTIONS.get(dtype, _KERNEL_OPTIONS[torch.float32])
        return _compiled_flex(q, k, v, block_mask=block_mask, enable_gqa=True, kernel_options=opts)


def build_doc_bitmask_and_blocks(
    sel_indices: torch.Tensor,
    doc_len: int,
    group_size: int = 4,
    block_size: int = FLEX_BLOCK_SIZE,
    is_block_indices: bool = False,
    pad_to: int = BUCKET_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construye la bitmask ``int32`` compacta ``[T_pad, n_kblk]`` y los
    bloques gruesos para ``BlockMask.from_kv_blocks`` para UN solo documento.

    Cada palabra de 32 bits en ``bitmask[q_idx, k_blk]`` representa exactamente
    los 32 bloques de compresión de tamaño 4 contenidos en el bloque KV
    ``k_blk`` de 128 tokens (0 syncs CPU-GPU).
    """
    device = sel_indices.device
    sel_2d = sel_indices[0] if sel_indices.dim() == 3 else sel_indices
    align = max(block_size, pad_to)
    t_pad = doc_len + (-doc_len) % align
    n_kblk = t_pad // block_size
    words_per_kblk = max(1, (block_size // group_size) // 32)
    n_words = n_kblk * words_per_kblk
    n_bits_cols = n_words * 32

    if is_block_indices:
        blk_raw = sel_2d
    elif group_size == 4:
        blk_raw = sel_2d >> 2
    else:
        blk_raw = sel_2d // group_size

    valid = sel_2d >= 0
    blk = torch.where(valid, blk_raw.long(), n_bits_cols)
    sel_bool = torch.zeros((t_pad, n_bits_cols + 1), dtype=torch.bool, device=device)
    sel_bool[:doc_len].scatter_(1, blk, True)

    if is_block_indices:
        r = torch.arange(doc_len, device=device)
        incomplete = (r + 1) % group_size != 0
        inc_r = r[incomplete]
        sel_bool[inc_r, inc_r // group_size] = True

    bits = _get_bits(device)
    bitmask = (
        sel_bool[:, :n_bits_cols].view(t_pad, n_words, 32).to(torch.int32) * bits
    ).sum(dim=-1, dtype=torch.int32)

    # Unión por bloque de 128 queries: cualquier bit encendido en las 32*words_per_kblk
    # posiciones del bloque KV enciende el bloque grueso k_blk.
    coarse = (
        (bitmask.view(n_kblk, block_size, n_kblk, words_per_kblk) != 0)
        .any(dim=-1)
        .any(dim=1)
    )  # [n_kblk, n_kblk]
    counts = coarse.sum(dim=-1).to(torch.int32)
    order = coarse.to(torch.int8).argsort(dim=-1, descending=True).to(torch.int32)
    in_range = torch.arange(n_kblk, device=device).unsqueeze(0) < counts.unsqueeze(1)
    kv_indices = torch.where(in_range, order, torch.full_like(order, -1))
    return (
        bitmask,
        counts.view(1, 1, n_kblk),
        kv_indices.view(1, 1, n_kblk, n_kblk),
    )


def _flex_qsa_doc_sparse(
    q_d: torch.Tensor,  # [1, Hq, T_d, D]
    k_d: torch.Tensor,  # [1, Hkv, T_d, D]
    v_d: torch.Tensor,  # [1, Hkv, T_d, D]
    sel_d: torch.Tensor,
    group_size: int = 4,
    is_block_indices: bool = False,
) -> torch.Tensor:
    """Atención QSA dispersa para UN documento largo con bitmask L2 int32."""
    doc_len = q_d.shape[2]
    dtype = q_d.dtype
    bitmask, kv_num_blocks, kv_indices = build_doc_bitmask_and_blocks(
        sel_d, doc_len, group_size=group_size, block_size=FLEX_BLOCK_SIZE,
        is_block_indices=is_block_indices, pad_to=BUCKET_SIZE,
    )
    t_pad = bitmask.shape[0]

    if group_size == 4:
        def mask_mod(b, h, q_idx, kv_idx):
            comp_blk = kv_idx >> 2
            word = bitmask[q_idx, comp_blk >> 5]
            selected = ((word >> (comp_blk & 31)) & 1) != 0
            return (kv_idx <= q_idx) & selected
    else:
        def mask_mod(b, h, q_idx, kv_idx):
            comp_blk = kv_idx // group_size
            word = bitmask[q_idx, comp_blk >> 5]
            selected = ((word >> (comp_blk & 31)) & 1) != 0
            return (kv_idx <= q_idx) & selected

    block_mask = BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        BLOCK_SIZE=FLEX_BLOCK_SIZE,
        mask_mod=mask_mod,
    )

    pad = t_pad - doc_len
    if pad:
        q = F.pad(q_d, (0, 0, 0, pad))
        k = F.pad(k_d, (0, 0, 0, pad))
        v = F.pad(v_d, (0, 0, 0, pad))
    else:
        q, k, v = q_d, k_d, v_d

    out = _run_flex(q, k, v, block_mask, dtype)
    return out[:, :, :doc_len]


def _infer_top_k_blocks(
    topk_indices_per_doc: list[torch.Tensor | None],
    compress_ratio: int,
) -> int:
    for t in topk_indices_per_doc:
        if t is not None:
            # select_compression_indices produce budget + (compress_ratio - 1) cols
            budget = max(compress_ratio, t.shape[-1] - (compress_ratio - 1))
            return max(1, budget // compress_ratio)
    return 512


def flex_qsa_attention(
    query_states: torch.Tensor,  # [1, Hq, T, D]
    key_states: torch.Tensor,  # [1, Hkv, T, D]
    value_states: torch.Tensor,  # [1, Hkv, T, D]
    topk_indices_per_doc: list[torch.Tensor | None],
    cu_seqlens: torch.Tensor,
    top_k_blocks: int | None = None,
    compress_ratio: int = 4,
    selected_blocks_per_doc: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Atención QSA v2 documento a documento (SDPA exacto si T_d <= budget,
    bitmask int32 en L2 + flex_attention si T_d > budget)."""
    if top_k_blocks is None:
        if selected_blocks_per_doc is not None:
            first_blk = next((b for b in selected_blocks_per_doc if b is not None), None)
            top_k_blocks = first_blk.shape[-1] if first_blk is not None else 512
        else:
            top_k_blocks = _infer_top_k_blocks(topk_indices_per_doc, compress_ratio)
    dense_threshold = top_k_blocks * compress_ratio

    cu_list = cu_seqlens.tolist()
    num_docs = len(cu_list) - 1
    outs = []
    for d in range(num_docs):
        s, e = int(cu_list[d]), int(cu_list[d + 1])
        doc_len = e - s
        if doc_len == 0:
            continue
        q_d = query_states[:, :, s:e]
        k_d = key_states[:, :, s:e]
        v_d = value_states[:, :, s:e]

        if doc_len <= dense_threshold:
            # Ruta 2.1: 100% idéntica a causal estándar (FlashAttention-2 / cuDNN)
            out_d = F.scaled_dot_product_attention(
                q_d, k_d, v_d, is_causal=True, enable_gqa=True
            )
        else:
            # Ruta 2.2: bitmask int32 en L2 + flex_attention por documento
            if selected_blocks_per_doc is not None and selected_blocks_per_doc[d] is not None:
                sel_d = selected_blocks_per_doc[d]
                is_blk = True
            else:
                sel_d = topk_indices_per_doc[d]
                assert sel_d is not None, "flex_qsa_attention requiere selección para T_d > dense_threshold"
                is_blk = False
            out_d = _flex_qsa_doc_sparse(
                q_d, k_d, v_d, sel_d, group_size=compress_ratio, is_block_indices=is_blk
            )
        outs.append(out_d)

    if len(outs) == 1:
        return outs[0]
    return torch.cat(outs, dim=2)
