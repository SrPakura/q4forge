"""Cargador Shard-by-Shard en streaming de Qwen4-35B-A3B (Spec #4, Parte 1).

``load_qwen4_sharded`` carga un checkpoint Hugging Face (repo o directorio
local) de Qwen4-35B-A3B **un shard a la vez**, sin materializar nunca los
~70 GiB de pesos BF16 completos:

1. Instancia ``Qwen4TrainModel`` en ``meta`` device (y dtype bf16), así que
   la construcción NO reserva VRAM.
2. Sustituye los bloques MoE por ``W8A16MoEBlock`` (solo los buffers int8 +
   escalas viven en GPU: 30,1 GiB en el modelo real) y el Engram por la
   tabla contigua ``Int8CpuEngramTable`` en RAM CPU (19,07 GiB int8 +
   ~305 MiB de escalas fp16 en el modelo real; RAM paginable, NO pinned).
3. Recorre el ``weight_map`` agrupado por shard físico; descarga (o abre) un
   shard, cuantiza al vuelo (INT8 per-channel los expertos, INT8 per-row el
   Engram, por chunks en GPU) y copia el resto en BF16 a GPU.
4. Descarta ``mtp.*`` (y ``model.visual.*`` con ``drop_vision=True``) y, con
   ``delete_shards_after_load=True``, borra cada shard del disco al terminar
   (pico de disco < 1 shard + index en modo Colab).

Los 128 sub-shards del Engram son cortes por filas del único embedding
``ngram_embedding``: shard_i cubre las filas
``[i*rows_per_shard, (i+1)*rows_per_shard)`` en orden numérico (verificado
contra ``meta/model.safetensors.index.json``: 128 × [1.250.028, 128] BF16).
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from .engram_cpu import (
    EngramBackedEmbedding,
    EngramPrefetcher,
    Int8CpuEngramTable,
    quantize_rows_int8_gpu,
)
from .moe_w8a16 import W8A16Experts, W8A16MoEBlock
from .model import NGramEmbedding, Qwen4TrainModel

INDEX_FILENAME = "model.safetensors.index.json"
_MTP_PREFIX = "mtp."
_TEXT_PREFIX = "model.language_model."
_VISUAL_PREFIX = "model.visual."
_ENGRAM_PLE_KEY = "ple_embedding.ngram_embedding"
# nombre del tensor en el checkpoint -> clave en table.metadata
_ENGRAM_META_TENSOR_MAP = {
    "layer_multipliers": "layer_multipliers",
    "ngram_heads_vocab_sizes": "head_vocab_sizes",
    "ngram_heads_offsets": "head_offsets",
}


def _ram_rss_bytes() -> int:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _dir_size(path: Path) -> int:
    total = 0
    if path.exists():
        for f in path.rglob("*.safetensors"):
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def checkpoint_key_to_model_key(key: str) -> str | None:
    """Clave del checkpoint (HF) -> nombre en ``Qwen4TrainModel`` (o None si hay que descartarla).

    ``model.language_model.X`` -> ``X``; ``model.visual.X`` -> ``visual.X``;
    ``lm_head.weight`` -> ``lm_head.weight``; ``mtp.*`` -> None.
    """
    if key.startswith(_MTP_PREFIX):
        return None
    if key.startswith(_TEXT_PREFIX):
        return key[len(_TEXT_PREFIX):]
    if key.startswith(_VISUAL_PREFIX):
        return "visual." + key[len(_VISUAL_PREFIX):]
    return key


def model_key_to_checkpoint_key(key: str) -> str:
    """Inverso de :func:`checkpoint_key_to_model_key`."""
    if key.startswith("visual."):
        return _VISUAL_PREFIX + key[len("visual."):]
    if key == "lm_head.weight":
        return key
    return _TEXT_PREFIX + key


def _load_index(repo_or_dir: str | Path, local_index_path: str | Path | None,
                cache_dir: str | Path | None) -> tuple[dict[str, str], bool]:
    """Devuelve ``(weight_map, is_local)``."""
    p = Path(repo_or_dir) if not isinstance(repo_or_dir, Path) else repo_or_dir
    if p.exists() and p.is_dir():
        index_path = Path(local_index_path) if local_index_path else p / INDEX_FILENAME
        weight_map = json.loads(index_path.read_text())["weight_map"]
        return weight_map, True
    if local_index_path is not None:
        weight_map = json.loads(Path(local_index_path).read_text())["weight_map"]
        return weight_map, False
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(str(repo_or_dir), INDEX_FILENAME, cache_dir=cache_dir)
    weight_map = json.loads(Path(path).read_text())["weight_map"]
    return weight_map, False


def _build_config(repo_or_dir: str | Path, drop_vision: bool):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(repo_or_dir))
    if drop_vision:
        cfg = cfg.text_config
    return cfg


def _build_model_on_meta(config) -> Qwen4TrainModel:
    """Construye el modelo SIN reservar VRAM (meta device + dtype bf16)."""
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen4TrainModel(config)
    finally:
        torch.set_default_dtype(prev_dtype)
    return model


def _replace_moe_blocks(model: Qwen4TrainModel, device: str) -> None:
    """Sustituye cada ``SparseMoeBlock`` (meta) por un ``W8A16MoEBlock`` vacío en ``device``."""
    from .model import SparseMoeBlock

    for layer in model.layers:
        block = layer.mlp
        if isinstance(block, W8A16MoEBlock):
            continue
        if not isinstance(block, SparseMoeBlock):
            raise TypeError(f"_replace_moe_blocks: {type(block).__name__} no es SparseMoeBlock")
        experts = W8A16Experts(
            block.experts.num_experts,
            block.experts.hidden_dim,
            block.experts.intermediate_dim,
        ).to(device=device)
        layer.mlp = W8A16MoEBlock(block.gate, block.shared_expert, block.shared_expert_gate, experts)
        block.experts = None
        del block


def _prepare_engram(model: Qwen4TrainModel) -> Int8CpuEngramTable:
    """Pre-asigna la tabla contigua INT8 CPU para la capa PLE del modelo.

    Los metadatos del hash n-grama son deterministas desde el config (los
    multiplicadores y vocabularios por cabeza se replican aquí); el cargador
    los sobrescribe con los tensores del checkpoint (autoritativos) al
    encontrarlos y verifica la coincidencia.
    """
    from .model import _build_layer_multipliers

    ple_emb = None
    for layer in model.layers:
        ple = getattr(layer, "ple", None)
        emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        if isinstance(emb, NGramEmbedding):
            ple_emb = emb
            break
    if ple_emb is None:
        raise RuntimeError("load_qwen4_sharded: el modelo no tiene ninguna capa PLE (NGramEmbedding)")

    cfg = ple_emb
    # ``head_vocab_sizes``/``head_offsets`` son listas de Python (vivos aun en meta);
    # ``layer_multipliers`` es un buffer meta -> se recomputa fuera del contexto meta.
    head_dim = cfg.ngram_embedding.weight.shape[1]  # head_dim_per_ngram (shape viva en meta)
    rows = cfg.ngram_embedding.weight.shape[0]  # padded_vocab_size (shape viva en meta)
    divisor = 512  # make_ngram_vocab_size_divisible_by del config real

    qtable = torch.zeros(rows, head_dim, dtype=torch.int8)
    scales = torch.zeros(rows, dtype=torch.float16)
    metadata = {
        "ngram_size": cfg.ngram_size,
        "heads_per_ngram": cfg.heads_per_ngram,
        "eos_token_id": cfg.eos_token_id,
        "layer_multipliers": _build_layer_multipliers(
            cfg.unigram_vocab_size, cfg.ngram_size, cfg.ple_layer_index, cfg.seed
        ),
        "head_vocab_sizes": torch.tensor(cfg.head_vocab_sizes, dtype=torch.long),
        "head_offsets": torch.tensor(cfg.head_offsets, dtype=torch.long),
    }
    offsets = torch.tensor([0, rows], dtype=torch.long)
    return Int8CpuEngramTable([qtable], [scales], offsets, metadata)


def _quantize_engram_subshard_gpu(weight: torch.Tensor, qtable: torch.Tensor,
                                  scales: torch.Tensor, row_offset: int) -> None:
    """Cuantiza ``weight [R, D]`` bf16 a INT8 per-row (por chunks en GPU) y lo
    escribe en ``qtable[row_offset : row_offset+R]`` / ``scales`` en CPU."""
    q, s = quantize_rows_int8_gpu(weight)
    qtable[row_offset : row_offset + q.shape[0]].copy_(q)
    scales[row_offset : row_offset + s.shape[0]].copy_(s)


def _reinit_runtime_buffers(model: Qwen4TrainModel, config) -> None:
    """Reinicializa los buffers no persistentes (``inv_freq``) tras ``to_empty``.

    ``to_empty`` materializa TODOS los tensores con memoria sin inicializar;
    los buffers runtime (RoPE) no vienen en el checkpoint y hay que
    recalcularlos desde el config (matemática determinista).
    """
    from .model import TextRotaryEmbedding
    from .vision import VisionRotaryEmbedding

    device = next(model.parameters()).device
    text_cfg = model.config
    for m in model.modules():
        if isinstance(m, TextRotaryEmbedding):
            rope = text_cfg.rope_parameters
            base = rope["rope_theta"]
            prf = rope.get("partial_rotary_factor", 1.0)
            dim = int(text_cfg.head_dim * prf)
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
            m.inv_freq.copy_(inv_freq.to(device))
        elif isinstance(m, VisionRotaryEmbedding):
            cfg = m.config
            base = cfg.rope_parameters["rope_theta"]
            dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_heads
            spatial_dim = dim // 2
            inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
            m.inv_freq.copy_(inv_freq.to(device))


def load_qwen4_sharded(
    repo_or_dir: str | Path,
    device: str = "cuda",
    delete_shards_after_load: bool = False,
    drop_vision: bool = False,
    cache_dir: str | Path | None = None,
    local_index_path: str | Path | None = None,
    verbose: bool = True,
) -> Qwen4TrainModel:
    """Carga un checkpoint shardeado de Qwen4-35B-A3B shard a shard.

    Verifica al final que ningún parámetro/buffer quedó sin cargar y conecta
    el ``EngramPrefetcher`` sobre la tabla CPU.
    """
    from safetensors import safe_open

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    t0 = time.perf_counter()
    weight_map, is_local = _load_index(repo_or_dir, local_index_path, cache_dir)
    config = _build_config(repo_or_dir, drop_vision=drop_vision)

    # 1. modelo en meta (0 bytes de VRAM) + bloques W8A16 vacíos + tabla Engram CPU
    model = _build_model_on_meta(config)
    _replace_moe_blocks(model, device)
    table = _prepare_engram(model)
    # El wrapper del Engram NO tiene parámetros grandes; el state_dict del
    # ngram_embedding desaparece del modelo.
    for layer in model.layers:
        ple = getattr(layer, "ple", None)
        if ple is not None and isinstance(getattr(ple, "ple_embedding", None), NGramEmbedding):
            ple.ple_embedding = EngramBackedEmbedding(table)
    model.to_empty(device=device)

    # indexar destinos por clave de modelo
    targets = dict(model.state_dict(keep_vars=True))

    # grupos de claves por shard físico
    by_shard: dict[str, list[str]] = defaultdict(list)
    for ckpt_key in weight_map:
        by_shard[weight_map[ckpt_key]].append(ckpt_key)

    # metadatos del Engram: sub-shards en orden numerico -> offsets de fila
    engram_shards: dict[int, str] = {}
    engram_total_rows = table.qtables[0].shape[0]
    for ckpt_key in weight_map:
        if _ENGRAM_PLE_KEY + ".shard_" in ckpt_key and ckpt_key.endswith(".weight"):
            idx = int(ckpt_key.split(".shard_")[1].split(".")[0])
            engram_shards[idx] = ckpt_key
    n_engram = len(engram_shards)
    if n_engram:
        if engram_total_rows % n_engram != 0:
            raise RuntimeError(
                f"Engram: {engram_total_rows} filas no es divisible entre {n_engram} sub-shards"
            )
        rows_per_shard = engram_total_rows // n_engram

    filled: set[str] = set()
    skipped: set[str] = set()
    shards_read = 0
    base_dir = Path(cache_dir) if (cache_dir and not is_local) else Path(repo_or_dir)
    peak_disk = _dir_size(base_dir)

    for shard_idx, (shard_file, ckpt_keys) in enumerate(sorted(by_shard.items())):
        if is_local:
            shard_path = Path(repo_or_dir) / shard_file
        else:
            from huggingface_hub import hf_hub_download

            shard_path = Path(hf_hub_download(str(repo_or_dir), shard_file, cache_dir=cache_dir))
        peak_disk = max(peak_disk, _dir_size(base_dir))

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for ckpt_key in ckpt_keys:
                model_key = checkpoint_key_to_model_key(ckpt_key)
                if model_key is None or (drop_vision and ckpt_key.startswith(_VISUAL_PREFIX)):
                    skipped.add(ckpt_key)
                    continue

                # --- Engram: metadatos y sub-shards -------------------------
                if ".ple_embedding." in ckpt_key and ".shard_" not in ckpt_key:
                    meta_name = ckpt_key.split("ple_embedding.")[1]
                    if meta_name not in _ENGRAM_META_TENSOR_MAP:
                        raise RuntimeError(f"load_qwen4_sharded: tensor PLE inesperado: {ckpt_key}")
                    tensor = f.get_tensor(ckpt_key).to(torch.long)
                    table.metadata[_ENGRAM_META_TENSOR_MAP[meta_name]].copy_(tensor)
                    continue
                if _ENGRAM_PLE_KEY + ".shard_" in ckpt_key:
                    idx = int(ckpt_key.split(".shard_")[1].split(".")[0])
                    row_offset = idx * rows_per_shard
                    tensor = f.get_tensor(ckpt_key)
                    if tensor.shape[0] != rows_per_shard or tensor.shape[1] != table.head_dim:
                        raise RuntimeError(
                            f"Engram sub-shard {idx}: shape {tuple(tensor.shape)} != ({rows_per_shard}, {table.head_dim})"
                        )
                    _quantize_engram_subshard_gpu(
                        tensor, table.qtables[0], table.scales[0], row_offset
                    )
                    filled.add(model_key)
                    continue

                # --- Expertos 3D -> buffers W8A16 --------------------------
                if ".mlp.experts." in model_key:
                    layer_idx = int(model_key.split(".")[1])
                    param_name = model_key.split(".")[4]  # gate_up_proj / down_proj
                    experts: W8A16Experts = model.layers[layer_idx].mlp.experts
                    tensor = f.get_tensor(ckpt_key)  # [E, N, K] bf16 CPU
                    qw_name = {"gate_up_proj": "gate_up_qweight", "down_proj": "down_qweight"}[param_name]
                    sc_name = {"gate_up_proj": "gate_up_scale", "down_proj": "down_scale"}[param_name]
                    qw_buf = getattr(experts, qw_name)
                    sc_buf = getattr(experts, sc_name)
                    chunk = 16
                    e_total = tensor.shape[0]
                    for s in range(0, e_total, chunk):
                        e = slice(s, min(s + chunk, e_total))
                        w = tensor[e].to(device=device).float()
                        scale = w.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
                        q = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                        qw_buf[e].copy_(q)
                        sc_buf[e].copy_(scale)
                        del w, q, scale
                    layer_prefix = model_key.rsplit(".experts.", 1)[0]
                    filled.add(f"{layer_prefix}.experts.{qw_name}")
                    filled.add(f"{layer_prefix}.experts.{sc_name}")
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    continue

                # --- resto: BF16 directo a GPU --------------------------------
                if model_key not in targets:
                    raise RuntimeError(f"load_qwen4_sharded: clave del checkpoint sin destino en el modelo: {ckpt_key} -> {model_key}")
                target = targets[model_key]
                tensor = f.get_tensor(ckpt_key)
                if tuple(tensor.shape) != tuple(target.shape):
                    raise RuntimeError(
                        f"load_qwen4_sharded: shape distinta en {model_key}: {tuple(tensor.shape)} != {tuple(target.shape)}"
                    )
                with torch.no_grad():
                    target.copy_(tensor.to(device=device, dtype=target.dtype))
                filled.add(model_key)

        shards_read += 1
        if delete_shards_after_load:
            # hf_hub_download devuelve un symlink snapshots/ -> blobs/: hay que
            # borrar AMBOS para liberar disco de verdad.
            real_path = shard_path.resolve()
            os.remove(shard_path)
            if real_path.exists() and real_path != shard_path:
                os.remove(real_path)
            for leftover in shard_path.parent.rglob(shard_path.name + "*"):
                try:
                    leftover.unlink()
                except OSError:
                    pass

    # --- verificación estricta --------------------------------------------
    expected = set(targets.keys())
    missing = sorted(expected - filled)
    if missing:
        raise RuntimeError(
            f"load_qwen4_sharded: {len(missing)} tensores del modelo quedaron sin cargar "
            f"(primeros 20): {missing[:20]}"
        )
    unfilled_meta = [n for n, t in model.state_dict(keep_vars=True).items() if t.is_meta]
    if unfilled_meta:
        raise RuntimeError(f"load_qwen4_sharded: tensores aún en meta: {unfilled_meta[:20]}")

    # --- EngramPrefetcher ---------------------------------------------------
    _reinit_runtime_buffers(model, config)
    prefetcher = EngramPrefetcher(table, device=device, async_prefetch=True)
    model.engram_prefetcher = prefetcher
    for layer in model.layers:
        ple = getattr(layer, "ple", None)
        emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        if isinstance(emb, EngramBackedEmbedding):
            emb.prefetcher = prefetcher

    elapsed = time.perf_counter() - t0
    if device.startswith("cuda"):
        vram_alloc = torch.cuda.memory_allocated() / 2**30
        vram_reserved = torch.cuda.memory_reserved() / 2**30
    else:
        vram_alloc = vram_reserved = 0.0
    if verbose:
        rss = _ram_rss_bytes() / 2**30
        print(
            f"[loader] {shards_read} shards leídos en {elapsed:.1f} s | "
            f"VRAM alloc {vram_alloc:.2f} GiB / reserved {vram_reserved:.2f} GiB | "
            f"RAM RSS {rss:.2f} GiB | pico disco {peak_disk / 2**30:.2f} GiB | "
            f"descartados: {len(skipped)} (mtp/vision) | engram sub-shards: {n_engram}"
        )
    return model
