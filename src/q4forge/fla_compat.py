"""Parches de compatibilidad de ``flash-linear-attention`` (``fla``) para SM80."""

from __future__ import annotations

import torch
import triton

SM80_SAFE_WY_BWD_CONFIGS = tuple(
    triton.Config({"BK": bk, "BV": bv}, num_warps=w, num_stages=2)
    for bk in (32, 64)
    for bv in (16, 32)
    for w in (2, 4)
)


def _unwrap_autotuner(kernel: object) -> object:
    """Desenvuelve ``@triton.heuristics`` u otros wrappers hasta el Autotuner."""
    obj = kernel
    while not hasattr(obj, "configs") and hasattr(obj, "fn"):
        obj = obj.fn
    if not hasattr(obj, "configs"):
        raise RuntimeError(
            f"No se encontró el atributo 'configs' al desenvolver {kernel!r} "
            f"(último objeto: {obj!r})."
        )
    return obj


def patch_fla_for_sm80(force: bool = False) -> bool:
    """Restringe las configs del kernel backward WY de ``fla`` a variantes seguras en SM80.

    En ``fla==0.6.1`` + ``triton==3.6.0``, ``chunk_gated_delta_rule_bwd_kernel_wy_dqkg``
    incluye configs con ``BK=128`` / ``BV>=64`` / ``num_warps=8`` / ``num_stages>2``
    que disparan ``cudaErrorIllegalAddress`` durante el autotuning en A100 (SM80).
    """
    is_sm80 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0)
    if not (is_sm80 or force):
        return False

    from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_kernel_wy_dqkg

    autotuner = _unwrap_autotuner(chunk_gated_delta_rule_bwd_kernel_wy_dqkg)
    if getattr(autotuner, "_q4forge_sm80_patched", False):
        return True

    autotuner.configs = list(SM80_SAFE_WY_BWD_CONFIGS)
    autotuner._q4forge_sm80_patched = True
    return True
