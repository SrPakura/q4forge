"""Sistema nativo de Adaptadores Entrenables (Spec #3, Parte 3).

Puro PyTorch + ``safetensors``: sin PEFT ni bitsandbytes.

- :class:`LoRALinear`: envuelve un ``nn.Linear`` congelado con un LoRA
  ``B @ A * (alpha / r)`` inicializado en identidad exacta (``lora_B`` en
  ceros -> el paso 0 reproduce la salida del modelo base).
- :class:`GroupedLoRA`: LoRA apilado ``[E, r, K] / [E, N, r]`` para los 256
  expertos enrutados de un ``W8A16MoEBlock``; el forward usa
  ``torch._grouped_mm`` (nativo de PyTorch 2.11, verificado en Spec #1)
  sobre el mismo ``x_sorted`` + ``expert_offsets`` del bloque W8A16.
- :class:`AdapterConfig` + :func:`apply_adapters`: congela TODO el modelo y
  activa selectivamente merger (Full FT), ViT (LoRA), atención GDN/QSA (LoRA,
  EXCLUYENDO el indexador QSA), ``shared_expert`` (Full o LoRA) y Grouped LoRA
  en los expertos. El router queda SIEMPRE congelado por defecto.
- Guardado/carga en ``.safetensors`` y merge limpio sobre BF16
  (:func:`save_adapter`, :func:`load_adapter`,
  :func:`merge_adapter_into_state_dict`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ADAPTER_FILENAME = "adapter.safetensors"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"


# ---------------------------------------------------------------------------
# Módulos LoRA
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """``base_layer(x) + scaling * (x @ A^T) @ B^T`` sobre un Linear congelado.

    ``lora_A: [r, in]`` (Kaiming uniform) y ``lora_B: [out, r]`` (ceros), así
    que en el paso 0 la salida es EXACTAMENTE la del modelo base.
    """

    def __init__(self, base_layer: nn.Linear, r: int, alpha: int):
        super().__init__()
        assert isinstance(base_layer, nn.Linear), "LoRALinear envuelve nn.Linear"
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=base_layer.weight.dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=base_layer.weight.dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        h = F.linear(x, self.lora_A)  # [*, r]
        return out + F.linear(h, self.lora_B) * self.scaling

    def delta_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """``(lora_B @ lora_A) * scaling`` en fp32, cast al dtype pedido."""
        delta = torch.mm(self.lora_B.float(), self.lora_A.float()) * self.scaling
        return delta.to(dtype or self.base_layer.weight.dtype)

    @torch.no_grad()
    def merge_into_linear(self, linear_bf16: nn.Linear) -> None:
        """Suma el delta LoRA directamente sobre un peso BF16 (merge limpio)."""
        assert linear_bf16.weight.shape == self.base_layer.weight.shape
        linear_bf16.weight.add_(self.delta_weight(linear_bf16.weight.dtype))


class GroupedLoRA(nn.Module):
    """LoRA apilado sobre los pesos 3D ``[E, N, K]`` de los expertos MoE.

    ``lora_A: [E, r, K]`` (Kaiming) y ``lora_B: [E, N, r]`` (ceros). El
    forward opera sobre los tokens YA permutados por experto con
    ``torch._grouped_mm`` (dos GEMM agrupados), reutilizando el
    ``x_sorted``/``expert_offsets`` del ``W8A16MoEBlock``.

    ``base_param`` es el nombre del peso apilado del modelo base
    (``gate_up_proj`` / ``down_proj``) para el mapeo en ``merge_adapter``.
    """

    def __init__(self, num_experts: int, r: int, alpha: int, in_features: int, out_features: int,
                 dtype: torch.dtype = torch.bfloat16, base_param: str = ""):
        super().__init__()
        self.r = r
        self.scaling = alpha / r
        self.base_param = base_param
        self.lora_A = nn.Parameter(torch.empty(num_experts, r, in_features, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(num_experts, out_features, r, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self):
        for e in range(self.lora_A.shape[0]):
            nn.init.kaiming_uniform_(self.lora_A[e], a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x_sorted: torch.Tensor, expert_offsets: torch.Tensor) -> torch.Tensor:
        """``x_sorted: [M, K]``, ``expert_offsets: [E+1]`` (cumsum int32)."""
        offs = expert_offsets[1:].to(torch.int32)
        h = torch._grouped_mm(x_sorted, self.lora_A.transpose(-1, -2), offs=offs)  # [M, r]
        out = torch._grouped_mm(h, self.lora_B.transpose(-1, -2), offs=offs)  # [M, N]
        return out * self.scaling

    def delta_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """``(lora_B @ lora_A) * scaling`` -> ``[E, N, K]`` en fp32 -> dtype."""
        delta = torch.bmm(self.lora_B.float(), self.lora_A.float()) * self.scaling
        return delta.to(dtype or self.lora_A.dtype)

    @torch.no_grad()
    def merge_into_stacked(self, weight_3d_bf16: torch.Tensor) -> None:
        """Funde el delta sobre un peso apilado ``[E, N, K]`` en BF16."""
        assert weight_3d_bf16.shape == (self.lora_B.shape[0], self.lora_B.shape[1], self.lora_A.shape[2])
        weight_3d_bf16.add_(self.delta_weight(weight_3d_bf16.dtype))


def _wrap_linear(parent: nn.Module, attr: str, r: int, alpha: int) -> None:
    """Sustituye ``parent.attr`` (nn.Linear) por un LoRALinear que lo envuelve."""
    base = getattr(parent, attr)
    if isinstance(base, LoRALinear):
        base.lora_A.requires_grad_(True)
        base.lora_B.requires_grad_(True)
        return
    setattr(parent, attr, LoRALinear(base, r=r, alpha=alpha))


# ---------------------------------------------------------------------------
# Config y aplicación
# ---------------------------------------------------------------------------
@dataclass
class AdapterConfig:
    train_vision_merger: bool = True
    train_vision_lora: bool = False
    vision_lora_r: int = 16
    vision_lora_alpha: int = 16
    train_attn_lora: bool = True
    attn_lora_r: int = 32
    attn_lora_alpha: int = 32
    train_shared_expert: str = "full"  # "full" | "lora" | "none"
    shared_expert_lora_r: int = 64
    shared_expert_lora_alpha: int = 64
    train_expert_lora: bool = False
    expert_lora_r: int = 8
    expert_lora_alpha: int = 8
    freeze_router: bool = True

    def validate(self):
        assert self.train_shared_expert in ("full", "lora", "none")
        assert self.expert_lora_r % 8 == 0, "expert_lora_r debe ser múltiplo de 8 (stride 16B de _grouped_mm)"


# Nombres de las proyecciones lineales de atención a envolver (NUNCA el
# indexador QSA: ``index_qk_proj`` queda fuera y sin gradiente).
_GDN_LINEAR = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
_QSA_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj")
_VIT_LINEAR = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")


def apply_adapters(model: nn.Module, cfg: AdapterConfig) -> nn.Module:
    """Congela TODO y activa selectivamente según ``cfg``.

    El router (``mlp.gate``) y el indexador QSA (``index_qk_proj``) quedan
    SIEMPRE congelados con la configuración por defecto.
    """
    cfg.validate()
    for p in model.parameters():
        p.requires_grad_(False)

    # --- visual.merger: Full FT ------------------------------------------
    if getattr(model, "visual", None) is not None:
        if cfg.train_vision_merger:
            for p in model.visual.merger.parameters():
                p.requires_grad_(True)

        # --- ViT: LoRA opcional en qkv/proj/fc1/fc2 ----------------------
        if cfg.train_vision_lora:
            for blk in model.visual.blocks:
                for path in _VIT_LINEAR:
                    parent, attr = path.rsplit(".", 1)
                    _wrap_linear(blk.get_submodule(parent), attr, cfg.vision_lora_r, cfg.vision_lora_alpha)
            model.visual.set_vision_mode("trainable_vit")
        else:
            model.visual.set_vision_mode("frozen_vit_trainable_merger")

    # --- Atención: LoRA GDN + QSA (sin indexador) --------------------------
    if cfg.train_attn_lora:
        for layer in model.layers:
            if layer.layer_type == "linear_attention":
                for name in _GDN_LINEAR:
                    if hasattr(layer.linear_attn, name):
                        _wrap_linear(layer.linear_attn, name, cfg.attn_lora_r, cfg.attn_lora_alpha)
            else:
                for name in _QSA_LINEAR:
                    if hasattr(layer.self_attn, name):
                        _wrap_linear(layer.self_attn, name, cfg.attn_lora_r, cfg.attn_lora_alpha)
                # index_qk_proj (indexador QSA): EXCLUIDO explícitamente, sin gradiente.
                if hasattr(layer.self_attn, "indexer") and hasattr(layer.self_attn.indexer, "index_qk_proj"):
                    for p in layer.self_attn.indexer.parameters():
                        p.requires_grad_(False)

    # --- shared_expert: Full FT o LoRA -------------------------------------
    if cfg.train_shared_expert in ("full", "lora"):
        for layer in model.layers:
            shared = layer.mlp.shared_expert
            if cfg.train_shared_expert == "full":
                for p in shared.parameters():
                    p.requires_grad_(True)
            else:
                for name in ("gate_proj", "up_proj", "down_proj"):
                    _wrap_linear(shared, name, cfg.shared_expert_lora_r, cfg.shared_expert_lora_alpha)

    # --- Grouped LoRA en los 256 expertos (solo ruta W8A16) ---------------
    if cfg.train_expert_lora:
        from .moe_w8a16 import W8A16MoEBlock

        for layer in model.layers:
            if isinstance(layer.mlp, W8A16MoEBlock):
                layer.mlp.experts.enable_grouped_lora(
                    r=cfg.expert_lora_r, alpha=cfg.expert_lora_alpha
                )
            else:
                raise TypeError(
                    "train_expert_lora requiere expertos W8A16 (quantize_moe_experts_w8a16); "
                    f"encontrado {type(layer.mlp).__name__}"
                )

    # --- Router: SIEMPRE congelado por defecto ----------------------------
    if cfg.freeze_router:
        for layer in model.layers:
            for p in layer.mlp.gate.parameters():
                p.requires_grad_(False)
    return model


def count_trainable_params(model: nn.Module) -> dict[str, int]:
    """Conteo de parámetros entrenables desglosado por grupo."""
    groups = {
        "vision_merger_full": 0,
        "vision_lora": 0,
        "vision_other_full": 0,
        "attn_lora": 0,
        "shared_expert_full": 0,
        "shared_expert_lora": 0,
        "expert_lora": 0,
        "other": 0,
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        is_lora = ".lora_A" in name or ".lora_B" in name
        if name.startswith("visual."):
            if name.startswith("visual.merger."):
                groups["vision_merger_full"] += n
            elif is_lora:
                groups["vision_lora"] += n
            else:
                groups["vision_other_full"] += n
        elif ".experts." in name and is_lora:
            groups["expert_lora"] += n
        elif ".shared_expert" in name:
            groups["shared_expert_lora" if is_lora else "shared_expert_full"] += n
        elif is_lora:
            groups["attn_lora"] += n
        else:
            groups["other"] += n
    groups["total"] = sum(v for k, v in groups.items() if k != "total")
    return groups


# ---------------------------------------------------------------------------
# Guardado / carga / merge
# ---------------------------------------------------------------------------
def _lora_base_map(model: nn.Module) -> dict[str, str]:
    """Mapeo nombre-de-param-LoRA -> nombre del peso base en el modelo original.

    ``X.lora_A`` (LoRALinear en la ruta ``X``) -> ``X.weight``.
    ``X.lora_A`` (GroupedLoRA en ``...experts.<base>_lora``) -> ``...experts.<base_param>``.
    """
    mapping = {}
    scaling = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            mapping[name + ".lora_A"] = name + ".weight"
            mapping[name + ".lora_B"] = name + ".weight"
            scaling[name + ".lora_A"] = module.scaling
            scaling[name + ".lora_B"] = module.scaling
        elif isinstance(module, GroupedLoRA):
            target = name.rsplit(".", 1)[0] + "." + module.base_param
            mapping[name + ".lora_A"] = target
            mapping[name + ".lora_B"] = target
            scaling[name + ".lora_A"] = module.scaling
            scaling[name + ".lora_B"] = module.scaling
    return mapping, scaling


def save_adapter(model: nn.Module, dir_path: str | Path, cfg: AdapterConfig | None = None) -> Path:
    """Guarda TODOS los parámetros entrenables en ``adapter.safetensors``."""
    from safetensors.torch import save_file

    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    trainable = {n: p.detach().detach().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}
    assert trainable, "save_adapter: no hay parámetros entrenables"
    save_file(trainable, str(dir_path / ADAPTER_FILENAME))
    base_map, scaling_map = _lora_base_map(model)
    payload = {"lora_base_map": base_map, "lora_scaling": scaling_map}
    if cfg is not None:
        payload["adapter_config"] = asdict(cfg)
    (dir_path / ADAPTER_CONFIG_FILENAME).write_text(json.dumps(payload, indent=2))
    return dir_path / ADAPTER_FILENAME


def load_adapter(model: nn.Module, dir_path: str | Path) -> None:
    """Carga un adaptador guardado (bit-exacto) sobre un modelo ya preparado
    con el MISMO ``AdapterConfig`` (``apply_adapters`` debe ejecutarse antes)."""
    from safetensors.torch import load_file

    dir_path = Path(dir_path)
    tensors = load_file(str(dir_path / ADAPTER_FILENAME))
    params = dict(model.named_parameters())
    for key, value in tensors.items():
        assert key in params, f"load_adapter: {key} no existe en el modelo (¿apply_adapters con el mismo config?)"
        target = params[key]
        assert target.shape == value.shape, f"load_adapter: shape distinta en {key}"
        with torch.no_grad():
            target.copy_(value.to(device=target.device, dtype=target.dtype))
    n_trainable = sum(1 for _, p in model.named_parameters() if p.requires_grad)
    assert len(tensors) == n_trainable, (
        f"load_adapter: {len(tensors)} tensores != {n_trainable} entrenables"
    )


def merge_adapter_into_state_dict(adapter_dir: str | Path, base_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Merge limpio en BF16: aplica un adaptador sobre un state_dict base.

    - Parámetros Full FT (merger, shared_expert) sobrescriben su entrada.
    - Parámetros LoRALinear/GroupedLoRA se funden sobre el peso base con
      ``lora_base_map`` del ``adapter_config.json`` (delta fp32 -> BF16).

    Devuelve un NUEVO state_dict; no muta el de entrada.
    """
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    tensors = load_file(str(adapter_dir / ADAPTER_FILENAME))
    meta = json.loads((adapter_dir / ADAPTER_CONFIG_FILENAME).read_text())
    base_map = meta.get("lora_base_map", {})
    scaling_map = meta.get("lora_scaling", {})

    merged = dict(base_state_dict)
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in tensors.items():
        if key.endswith(".lora_A") or key.endswith(".lora_B"):
            base_key = base_map.get(key)
            assert base_key is not None and base_key in merged, f"merge: {key} -> {base_key} no está en el state_dict base"
            lora_pairs.setdefault(base_key, {})[key] = value
        else:
            merged[key] = value.to(dtype=merged[key].dtype) if key in merged else value

    for base_key, parts in lora_pairs.items():
        a = next(v for k, v in parts.items() if k.endswith(".lora_A")).float()
        b = next(v for k, v in parts.items() if k.endswith(".lora_B")).float()
        scaling = next(iter(scaling_map[k] for k in parts))
        delta = (b @ a if a.dim() == 2 else torch.bmm(b, a)) * scaling
        base = merged[base_key]
        merged[base_key] = (base.float() + delta.to(base.device)).to(base.dtype)
    return merged
