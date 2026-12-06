"""Merge Limpio a BF16 Shard-by-Shard (Spec #4, Parte 4) + CLI ``q4forge-merge``.

Fusiona un adaptador entrenado sobre el checkpoint BF16 original leyendo y
escribiendo **un shard a la vez** (sin requerir los ~114 GB de RAM que
necesitaría cargar el modelo completo):

- Pesos Full FT (``visual.merger.*``, ``shared_expert.*``): se sustituyen
  directamente por el peso entrenado (BF16).
- Pesos con ``LoRALinear``: ``W_merged = (W + (B @ A) * scaling).to(bf16)``.
- Pesos apilados con ``GroupedLoRA`` (preset C, 256 expertos):
  ``W_merged[e] = (W[e] + (B[e] @ A[e]) * scaling).to(bf16)``.
- El resto (Engram, MTP, router, embeddings...) se copian intactos.

El ``out_dir`` queda como un checkpoint Hugging Face 100% estándar (mismos
nombres de tensor que el base) listo para inferencia o recuantización.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch

from .loader import checkpoint_key_to_model_key, model_key_to_checkpoint_key

ADAPTER_FILENAME = "adapter.safetensors"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
INDEX_FILENAME = "model.safetensors.index.json"
AUX_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "tiktoken.model",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/vocab.json",
    "tokenizer-compat/tokenizer_config.json",
)


def _load_adapter(adapter_dir: str | Path):
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    tensors = load_file(str(adapter_dir / ADAPTER_FILENAME))
    meta = json.loads((adapter_dir / ADAPTER_CONFIG_FILENAME).read_text())
    return tensors, meta


def _merge_delta(base: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor,
                 scaling: float) -> torch.Tensor:
    """``W + (B @ A) * scaling`` en fp32 -> BF16 (merge limpio por módulo)."""
    a, b = lora_a.float(), lora_b.float()
    delta = (torch.bmm(b, a) if a.dim() == 3 else torch.mm(b, a)) * scaling
    return (base.float() + delta.to(base.device)).to(base.dtype)


def _full_ft_name_to_checkpoint(model_key: str) -> str:
    """Nombre del parámetro Full-FT en el modelo entrenado -> clave del checkpoint."""
    return model_key_to_checkpoint_key(model_key)


def merge_sharded_checkpoint(
    adapter_dir: str | Path,
    base_repo_or_dir: str | Path,
    out_dir: str | Path,
    delete_base_shards: bool = False,
    cache_dir: str | Path | None = None,
    verbose: bool = True,
) -> Path:
    """Merge shard-by-shard del adaptador sobre el checkpoint BF16 base."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors, meta = _load_adapter(adapter_dir)
    base_map = meta.get("lora_base_map", {})
    scaling_map = meta.get("lora_scaling", {})
    acfg = meta.get("adapter_config", {})

    def _infer_base_and_scaling(lora_key: str) -> tuple[str, float]:
        if lora_key in base_map and lora_key in scaling_map:
            return base_map[lora_key], float(scaling_map[lora_key])
        stem = lora_key.rsplit(".", 1)[0]
        if ".experts." in stem and stem.endswith("_lora"):
            base_k = stem[:-len("_lora")]
            sc = acfg.get("expert_lora_alpha", 8) / max(acfg.get("expert_lora_r", 8), 1)
        elif stem.startswith("visual."):
            base_k = stem + ".weight"
            sc = acfg.get("vision_lora_alpha", 16) / max(acfg.get("vision_lora_r", 16), 1)
        elif ".shared_expert" in stem:
            base_k = stem + ".weight"
            sc = acfg.get("shared_expert_lora_alpha", 64) / max(acfg.get("shared_expert_lora_r", 64), 1)
        else:
            base_k = stem + ".weight"
            sc = acfg.get("attn_lora_alpha", 32) / max(acfg.get("attn_lora_r", 32), 1)
        return base_map.get(lora_key, base_k), float(scaling_map.get(lora_key, sc))

    # lora_A/lora_B por peso base, con su scaling
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    full_ft: dict[str, torch.Tensor] = {}
    for key, value in tensors.items():
        if key.endswith(".lora_A") or key.endswith(".lora_B"):
            model_base_key, sc = _infer_base_and_scaling(key)
            scaling_map.setdefault(key, sc)
            lora_pairs.setdefault(model_base_key, {})[key] = value
        else:
            full_ft[key] = value

    # claves de checkpoint para full-FT y LoRA
    full_ft_ckpt = {model_key_to_checkpoint_key(k): v for k, v in full_ft.items()}
    lora_ckpt = {model_key_to_checkpoint_key(k): v for k, v in lora_pairs.items()}

    # index del base (local o repo)
    base_path = Path(base_repo_or_dir) if not isinstance(base_repo_or_dir, Path) else base_repo_or_dir
    is_local = base_path.exists() and base_path.is_dir()
    if is_local:
        weight_map = json.loads((base_path / INDEX_FILENAME).read_text())["weight_map"]
    else:
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import hf_hub_download

        index_file = hf_hub_download(str(base_repo_or_dir), INDEX_FILENAME, cache_dir=cache_dir)
        weight_map = json.loads(Path(index_file).read_text())["weight_map"]

    # agrupar por shard físico
    by_shard: dict[str, list[str]] = {}
    for ckpt_key, shard_file in weight_map.items():
        by_shard.setdefault(shard_file, []).append(ckpt_key)

    merged_full = 0
    merged_lora = 0
    for shard_idx, (shard_file, keys) in enumerate(sorted(by_shard.items())):
        if is_local:
            shard_path = base_path / shard_file
        else:
            from huggingface_hub import hf_hub_download

            shard_path = Path(hf_hub_download(str(base_repo_or_dir), shard_file, cache_dir=cache_dir))
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for ckpt_key in keys:
                tensor = f.get_tensor(ckpt_key)  # BF16 (o int) CPU
                if ckpt_key in lora_ckpt:
                    parts = lora_ckpt[ckpt_key]
                    a = next(v for k, v in parts.items() if k.endswith(".lora_A"))
                    b = next(v for k, v in parts.items() if k.endswith(".lora_B"))
                    scaling = next(iter(scaling_map[k] for k in parts))
                    tensor = _merge_delta(tensor, a, b, scaling)
                    merged_lora += 1
                elif ckpt_key in full_ft_ckpt:
                    trained = full_ft_ckpt[ckpt_key]
                    if tuple(trained.shape) != tuple(tensor.shape):
                        raise RuntimeError(
                            f"merge: shape distinta en {ckpt_key}: "
                            f"{tuple(trained.shape)} != {tuple(tensor.shape)}"
                        )
                    tensor = trained.to(dtype=tensor.dtype)
                    merged_full += 1
                out_tensors[ckpt_key] = tensor.contiguous()
        save_file(out_tensors, str(out_dir / shard_file))
        if verbose:
            print(f"[merge] {shard_file} ({len(out_tensors)} tensores) escrito")
        if delete_base_shards and not is_local:
            real = shard_path.resolve()
            os.remove(shard_path)
            if real.exists() and real != shard_path:
                os.remove(real)

    # copiar config / index / tokenizador
    for rel in AUX_FILES:
        dst = out_dir / rel
        if is_local:
            src = base_path / rel
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
        else:
            from huggingface_hub import hf_hub_download

            try:
                src = Path(hf_hub_download(str(base_repo_or_dir), rel, cache_dir=cache_dir))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
            except Exception:
                continue
    index_src = base_path / INDEX_FILENAME if is_local else None
    if index_src is not None and index_src.exists():
        shutil.copy(index_src, out_dir / INDEX_FILENAME)
    elif not is_local:
        from huggingface_hub import hf_hub_download

        idx = Path(hf_hub_download(str(base_repo_or_dir), INDEX_FILENAME, cache_dir=cache_dir))
        shutil.copy(idx, out_dir / INDEX_FILENAME)

    if verbose:
        print(f"[merge] completo: {merged_full} pesos Full-FT sustituidos, "
              f"{merged_lora} pesos LoRA fusionados -> {out_dir}")
    return out_dir


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="q4forge-merge",
                                 description="Merge BF16 shard-by-shard del adaptador q4forge")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--base-repo", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--delete-base-shards", action="store_true")
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)
    merge_sharded_checkpoint(
        adapter_dir=args.adapter_dir,
        base_repo_or_dir=args.base_repo,
        out_dir=args.out_dir,
        delete_base_shards=args.delete_base_shards,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
