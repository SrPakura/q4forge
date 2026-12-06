"""MoE W8A16 Grouped GEMM en Triton (Spec #3, Parte 1).

Pesos de los 256 expertos en INT8 simétrico per-output-channel + activaciones
BF16, con forward y backward (SOLO ``dX``: los pesos base están congelados y
JAMÁS se calcula ``dW``) en un único grid Triton por llamada.

Diseño del kernel:

- Los tokens llegan YA permutados por experto (``x_sorted``) con
  ``expert_offsets: [E+1]`` int32 (cumsum). Cada bloque Triton procesa un tile
  ``(BLOCK_M, BLOCK_N)`` de un experto, recorre ``K`` en pasos de ``BLOCK_K``,
  carga los pesos INT8 y los convierte a BF16 EN REGISTROS (``tl.dot`` BF16
  con acumulador FP32) y aplica ``scale`` al final (fp32).
- El mapeo bloque->(experto, tile) se calcula ENTERO en GPU: la rejilla es un
  límite superior ``cdiv(M,32) + E`` unidades de 32 filas; cada bloque hace
  una búsqueda binaria sobre el cumsum de tiles por experto (``tc32``) y sale
  inmediatamente si su unidad está más allá del total real. CERO
  sincronizaciones CPU-GPU por llamada.
- Backward: ``dX[e] = (dY[e] * scale[e]) @ Q[e]`` con ``Q[e]`` en formato
  ``[N, K]`` natural (sin transponer ni duplicar nada en VRAM). El escalado
  por ``scale`` está FUSIONADO dentro del kernel de backward (no hay kernel
  de pre-escalado): se lee ``dY`` una sola vez.
- ``ctx.save_for_backward`` NO guarda ``x_sorted`` (no se necesita: no hay
  ``dW``) -> ahorro extra de VRAM.
- ``@triton.autotune`` con configs para SM89 (99 KiB shared) y SM80 A100
  (164 KiB): el autotuner de Triton descarta en tiempo de compilación las
  configuraciones que exceden la shared memory del dispositivo actual.

Restricciones respetadas: sin FP8 hardware, sin ``torch._scaled_mm``, sin
TMA/wgmma. Solo ``int8`` -> BF16 en registros.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

# Unidad mínima de filas por tile (BLOCK_M mínimo permitido en las configs).
# En los kernels debe verse como constexpr global (Triton 3.6).
_TILE_UNIT = 32
_TILE_UNIT_CE = tl.constexpr(32)
# Alineacion de los segmentos de experto (en unidades de 32 filas) a 128
# filas: divisible por todos los BLOCK_M de las configs (32/64/128), de
# modo que NINGUN bloque salta unidades cuando el segmento de un experto
# no es multiplo del tamano de bloque (el padding es solo en el HORARIO,
# nunca en los datos).
_TILE_ALIGN_UNITS = 4


# ---------------------------------------------------------------------------
# Cuantización simétrica INT8 per-output-channel
# ---------------------------------------------------------------------------
def quantize_expert_weights_int8(weight: torch.Tensor, chunk_experts: int = 16):
    """``W: [E, N, K]`` (bf16/fp16/fp32) -> ``(qweight int8 [E, N, K], scale fp32 [E, N])``.

    Simétrico per-output-channel: ``scale = amax(|W|, dim=K)/127``.
    ``chunk_experts`` limita el pico de VRAM del intermediato fp32.
    """
    assert weight.dim() == 3, "quantize_expert_weights_int8 espera [E, N, K]"
    e_total = weight.shape[0]
    qweight = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    scale = torch.empty(weight.shape[:2], dtype=torch.float32, device=weight.device)
    for s in range(0, e_total, chunk_experts):
        e = slice(s, min(s + chunk_experts, e_total))
        w = weight[e].float()
        sc = w.abs().amax(dim=-1).clamp_min(1e-8) / 127.0  # [e, N]
        qweight[e] = torch.round(w / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        scale[e] = sc
    return qweight, scale


def dequantize_expert_weights_int8(qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``(qweight int8 [E, N, K], scale [E, N])`` -> ``W bf16 [E, N,K]`` (referencia/tests)."""
    return (qweight.float() * scale.unsqueeze(-1)).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Kernels Triton
# ---------------------------------------------------------------------------
def _make_configs():
    configs = []
    for bm in (32, 64, 128):
        for bn in (64, 128):
            for bk in (32, 64):
                for warps in (4, 8):
                    for stages in (2, 3, 4):
                        configs.append(
                            triton.Config(
                                {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
                                num_warps=warps,
                                num_stages=stages,
                            )
                        )
    return configs


_AUTOTUNE_CONFIGS = _make_configs()


@triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["N", "K"])
@triton.jit
def _w8a16_grouped_gemm_fwd(
    x_ptr,  # [M, K] bf16 (tokens permutados por experto)
    qw_ptr,  # [E, N, K] int8
    scale_ptr,  # [E, N] fp32
    off_ptr,  # [E+1] int32: offsets acumulados de tokens por experto
    tc_ptr,  # [E+1] int32: cumsum de tiles (unidades de 32 filas) por experto
    y_ptr,  # [M, N] bf16 (salida, mismo orden permutado)
    E,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    units_per_block: tl.constexpr = BLOCK_M // _TILE_UNIT_CE
    t0 = pid_m * units_per_block
    total_units = tl.load(tc_ptr + E)
    if t0 >= total_units:
        return

    # Busqueda binaria: mayor e con tc[e] <= t0 (tc[0] = 0).
    lo = 0
    hi = E - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tl.load(tc_ptr + mid) <= t0:
            lo = mid
        else:
            hi = mid - 1
    e = lo

    row0 = tl.load(off_ptr + e) + (t0 - tl.load(tc_ptr + e)) * _TILE_UNIT_CE
    m_end = tl.load(off_ptr + e + 1)
    if row0 >= m_end:
        return  # bloque enteramente en el padding del horario
    rm = row0 + tl.arange(0, BLOCK_M)
    mmask = rm < m_end

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    qw_base = qw_ptr + e.to(tl.int64) * N * K
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        kmask = rk < K
        x = tl.load(
            x_ptr + rm[:, None].to(tl.int64) * K + rk[None, :],
            mask=mmask[:, None] & kmask[None, :],
            other=0.0,
        )
        qw = tl.load(
            qw_base + rn[None, :].to(tl.int64) * K + rk[:, None],
            mask=nmask[None, :] & kmask[:, None],
            other=0,
        )  # int8 [BLOCK_K, BLOCK_N]
        acc = tl.dot(x, qw.to(tl.bfloat16), acc, out_dtype=tl.float32)

    s = tl.load(scale_ptr + e.to(tl.int64) * N + rn, mask=nmask, other=0.0)
    out = acc * s[None, :]
    tl.store(
        y_ptr + rm[:, None].to(tl.int64) * N + rn[None, :],
        out.to(tl.bfloat16),
        mask=mmask[:, None] & nmask[None, :],
    )


@triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["N", "K"])
@triton.jit
def _w8a16_grouped_gemm_bwd(
    dy_ptr,  # [M, N] bf16 (gradiente de salida, mismo orden permutado)
    qw_ptr,  # [E, N, K] int8 (mismo tensor, SIN duplicar)
    scale_ptr,  # [E, N] fp32
    off_ptr,  # [E+1] int32
    tc_ptr,  # [E+1] int32
    dx_ptr,  # [M, K] bf16 (gradiente de entrada)
    E,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    units_per_block: tl.constexpr = BLOCK_M // _TILE_UNIT_CE
    t0 = pid_m * units_per_block
    total_units = tl.load(tc_ptr + E)
    if t0 >= total_units:
        return

    lo = 0
    hi = E - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tl.load(tc_ptr + mid) <= t0:
            lo = mid
        else:
            hi = mid - 1
    e = lo

    row0 = tl.load(off_ptr + e) + (t0 - tl.load(tc_ptr + e)) * _TILE_UNIT_CE
    m_end = tl.load(off_ptr + e + 1)
    if row0 >= m_end:
        return  # bloque enteramente en el padding del horario
    rm = row0 + tl.arange(0, BLOCK_M)
    mmask = rm < m_end

    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = rk < K

    # dX[e] = (dY[e] * scale[e]) @ Q[e]  (Q[e] ya esta en [N, K])
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    qw_base = qw_ptr + e.to(tl.int64) * N * K
    for n0 in range(0, N, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        nmask = rn < N
        dy = tl.load(
            dy_ptr + rm[:, None].to(tl.int64) * N + rn[None, :],
            mask=mmask[:, None] & nmask[None, :],
            other=0.0,
        )
        s = tl.load(scale_ptr + e.to(tl.int64) * N + rn, mask=nmask, other=0.0)
        dy_scaled = (dy.to(tl.float32) * s[None, :]).to(tl.bfloat16)
        qw = tl.load(
            qw_base + rn[:, None].to(tl.int64) * K + rk[None, :],
            mask=nmask[:, None] & kmask[None, :],
            other=0,
        )  # int8 [BLOCK_N, BLOCK_K]
        acc = tl.dot(dy_scaled, qw.to(tl.bfloat16), acc, out_dtype=tl.float32)

    tl.store(
        dx_ptr + rm[:, None].to(tl.int64) * K + rk[None, :],
        acc.to(tl.bfloat16),
        mask=mmask[:, None] & kmask[None, :],
    )


def _tile_schedule(expert_offsets: torch.Tensor) -> torch.Tensor:
    """``[E+1]`` int32: cumsum de unidades de 32 filas ALINEADAS a 128 filas.

    Cada experto ocupa ``cdiv(count_e, 128) * 4`` unidades: como 4 es divisible
    por ``BLOCK_M // 32`` de todas las configs (1, 2 o 4), ningun bloque
    alineado a ``t0 = pid * (BLOCK_M // 32)`` cruza dos expertos ni salta
    unidades. Las unidades de padding quedan enmascaradas por ``rm < m_end``.
    """
    counts = expert_offsets.diff()  # int32 [E]
    blocks128 = (counts + (4 * _TILE_UNIT - 1)) // (4 * _TILE_UNIT)
    units = blocks128 * _TILE_ALIGN_UNITS
    tc = torch.zeros(expert_offsets.shape[0], dtype=torch.int32, device=expert_offsets.device)
    torch.cumsum(units, 0, dtype=torch.int32, out=tc[1:])
    return tc


def _max_tile_units(m_total: int, num_experts: int) -> int:
    """Cota superior de unidades de 32 filas (alineadas a 128): sin sync con GPU."""
    return (m_total + _TILE_UNIT - 1) // _TILE_UNIT + _TILE_ALIGN_UNITS * num_experts


# ---------------------------------------------------------------------------
# Primitiva autograd
# ---------------------------------------------------------------------------
class W8A16GroupedLinearFn(torch.autograd.Function):
    """``Y[e] = (X[e] @ Q[e]^T) * scale[e]`` con backward SOLO dX (sin dW)."""

    @staticmethod
    def forward(ctx, x_sorted, qweight, scale, expert_offsets):
        assert x_sorted.dtype == torch.bfloat16, "x_sorted debe ser bf16"
        assert qweight.dtype == torch.int8 and scale.dtype == torch.float32
        assert expert_offsets.dtype == torch.int32
        m_total, k = x_sorted.shape
        e, n, _ = qweight.shape
        assert expert_offsets.shape[0] == e + 1
        y = torch.empty((m_total, n), device=x_sorted.device, dtype=torch.bfloat16)
        tc = _tile_schedule(expert_offsets)
        max_units = _max_tile_units(m_total, e)
        _w8a16_grouped_gemm_fwd[
            lambda META: (
                triton.cdiv(max_units, META["BLOCK_M"] // _TILE_UNIT),
                triton.cdiv(n, META["BLOCK_N"]),
            )
        ](x_sorted, qweight, scale, expert_offsets, tc, y, e, m_total, n, k)
        # NO guardamos x_sorted: no hay dW (qweight congelado).
        ctx.save_for_backward(scale, expert_offsets)
        ctx.qweight = qweight
        ctx.dims = (e, n, k)
        return y

    @staticmethod
    def backward(ctx, dy):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        scale, expert_offsets = ctx.saved_tensors
        qweight = ctx.qweight
        e, n, k = ctx.dims
        if dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)
        dy = dy.contiguous()
        m_total = dy.shape[0]
        dx = torch.empty((m_total, k), device=dy.device, dtype=torch.bfloat16)
        tc = _tile_schedule(expert_offsets)
        max_units = _max_tile_units(m_total, e)
        _w8a16_grouped_gemm_bwd[
            lambda META: (
                triton.cdiv(max_units, META["BLOCK_M"] // _TILE_UNIT),
                triton.cdiv(k, META["BLOCK_K"]),
            )
        ](dy, qweight, scale, expert_offsets, tc, dx, e, m_total, n, k)
        return dx, None, None, None


def w8a16_grouped_linear(
    x_sorted: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor, expert_offsets: torch.Tensor
) -> torch.Tensor:
    """Grouped GEMM W8A16: ``x_sorted [M, K]`` bf16 -> ``[M, N]`` bf16."""
    return W8A16GroupedLinearFn.apply(x_sorted, qweight, scale, expert_offsets)


# ---------------------------------------------------------------------------
# Módulos
# ---------------------------------------------------------------------------
class W8A16Experts(nn.Module):
    """Expertos cuantizados INT8 (gate_up + down) con Grouped LoRA opcional."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.register_buffer("gate_up_qweight", torch.zeros(num_experts, 2 * intermediate_dim, hidden_dim, dtype=torch.int8))
        self.register_buffer("gate_up_scale", torch.zeros(num_experts, 2 * intermediate_dim, dtype=torch.float32))
        self.register_buffer("down_qweight", torch.zeros(num_experts, hidden_dim, intermediate_dim, dtype=torch.int8))
        self.register_buffer("down_scale", torch.zeros(num_experts, hidden_dim, dtype=torch.float32))
        self.gate_up_lora = None
        self.down_lora = None
        self.act_fn = F.silu

    def enable_grouped_lora(self, r: int, alpha: int) -> None:
        from .lora import GroupedLoRA

        device = self.gate_up_qweight.device
        self.gate_up_lora = GroupedLoRA(
            self.num_experts, r, alpha, self.hidden_dim, 2 * self.intermediate_dim,
            dtype=torch.bfloat16, base_param="gate_up_proj",
        ).to(device)
        self.down_lora = GroupedLoRA(
            self.num_experts, r, alpha, self.intermediate_dim, self.hidden_dim,
            dtype=torch.bfloat16, base_param="down_proj",
        ).to(device)

    def forward(self, x_sorted: torch.Tensor, expert_offsets: torch.Tensor) -> torch.Tensor:
        gate_up = w8a16_grouped_linear(x_sorted, self.gate_up_qweight, self.gate_up_scale, expert_offsets)
        if self.gate_up_lora is not None:
            gate_up = gate_up + self.gate_up_lora(x_sorted, expert_offsets)
        gate, up = gate_up.chunk(2, dim=-1)
        act = self.act_fn(gate) * up
        out = w8a16_grouped_linear(act, self.down_qweight, self.down_scale, expert_offsets)
        if self.down_lora is not None:
            out = out + self.down_lora(act, expert_offsets)
        return out


class W8A16MoEBlock(nn.Module):
    """SparseMoeBlock con expertos W8A16: router + shared_expert intactos en BF16.

    Flujo por capa:
      1. Routing top-k identico al oraculo (gate en BF16, congelado).
      2. Permutacion de tokens (argsort GPU por experto) + ``expert_offsets``.
      3. ``gate_up`` grouped W8A16 (+ Grouped LoRA opcional en BF16).
      4. SwiGLU (``silu(gate) * up``).
      5. ``down`` grouped W8A16 (+ Grouped LoRA opcional en BF16).
      6. Des-permutacion ponderada por ``routing_weights`` (acumulacion fp32
         para reducir el ruido atomico de ``index_add_``).
    """

    def __init__(self, gate, shared_expert, shared_expert_gate, experts: W8A16Experts):
        super().__init__()
        self.gate = gate
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.experts = experts
        # Router congelado por defecto (Spec #3 3.2: SIEMPRE congelado salvo
        # flag explicito).
        self.gate.weight.requires_grad_(False)

    @classmethod
    def from_bf16_block(cls, block) -> "W8A16MoEBlock":
        """Construye el bloque cuantizando los ``Experts`` BF16 de un ``SparseMoeBlock``."""
        experts_src = block.experts
        e = experts_src.num_experts
        h = experts_src.hidden_dim
        i = experts_src.intermediate_dim
        experts = W8A16Experts(e, h, i)
        device = experts_src.gate_up_proj.device
        experts = experts.to(device)
        with torch.no_grad():
            for src_param, q_name, s_name in (
                (experts_src.gate_up_proj, "gate_up_qweight", "gate_up_scale"),
                (experts_src.down_proj, "down_qweight", "down_scale"),
            ):
                qw, sc = quantize_expert_weights_int8(src_param.data)
                getattr(experts, q_name).copy_(qw)
                getattr(experts, s_name).copy_(sc)
        return cls(block.gate, block.shared_expert, block.shared_expert_gate, experts)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)

        shared_out = self.shared_expert(flat)
        _, routing_weights, selected_experts = self.gate(flat)
        expert_out = self._routed_experts(flat, routing_weights, selected_experts)
        shared_out = torch.sigmoid(self.shared_expert_gate(flat)) * shared_out
        return (expert_out + shared_out).reshape(batch_size, seq_len, hidden_dim)

    def _routed_experts(self, flat, routing_weights, selected_experts):
        num_experts = self.experts.num_experts
        top_k = selected_experts.shape[-1]
        num_tokens = flat.shape[0]

        flat_experts = selected_experts.reshape(-1)
        _, perm = torch.sort(flat_experts, stable=True)
        counts = torch.bincount(flat_experts, minlength=num_experts)
        expert_offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=flat.device)
        torch.cumsum(counts, 0, dtype=torch.int32, out=expert_offsets[1:])

        token_idx = perm // top_k  # [M_total] (cada token aparece top_k veces)
        x_sorted = flat[token_idx]
        out_sorted = self.experts(x_sorted, expert_offsets)

        weights_sorted = routing_weights.reshape(-1)[perm].float()
        out = torch.zeros(num_tokens, flat.shape[1], dtype=torch.float32, device=flat.device)
        out.index_add_(0, token_idx, out_sorted.float() * weights_sorted[:, None])
        return out.to(flat.dtype)


def quantize_moe_experts_w8a16(model: nn.Module) -> nn.Module:
    """Sustituye los ``Experts`` BF16 de cada capa por W8A16 INT8 (Spec #3 1.2)."""
    from .model import SparseMoeBlock

    for layer in model.layers:
        block = layer.mlp
        if isinstance(block, W8A16MoEBlock):
            continue
        if not isinstance(block, SparseMoeBlock):
            raise TypeError(f"quantize_moe_experts_w8a16: {type(block).__name__} no es SparseMoeBlock")
        layer.mlp = W8A16MoEBlock.from_bf16_block(block)
        block.experts = None  # libera la referencia a los pesos BF16 originales
        del block
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model
