"""Tests para el parche de compatibilidad SM80 de flash-linear-attention."""

import pytest

from q4forge.fla_compat import _unwrap_autotuner, patch_fla_for_sm80


def test_patch_fla_for_sm80_replaces_configs_idempotently():
    from fla.ops.gated_delta_rule.chunk_bwd_wy import chunk_gated_delta_rule_bwd_kernel_wy_dqkg

    assert patch_fla_for_sm80(force=True) is True
    assert patch_fla_for_sm80(force=True) is True

    autotuner = _unwrap_autotuner(chunk_gated_delta_rule_bwd_kernel_wy_dqkg)
    configs = autotuner.configs
    assert len(configs) == 8

    seen = set()
    for cfg in configs:
        bk = cfg.kwargs["BK"]
        bv = cfg.kwargs["BV"]
        assert bk in (32, 64)
        assert bv in (16, 32)
        assert cfg.num_warps in (2, 4)
        assert cfg.num_stages == 2
        seen.add((bk, bv, cfg.num_warps, cfg.num_stages))

    assert len(seen) == 8


def test_unwrap_autotuner_raises_if_missing_configs():
    class Dummy:
        pass

    with pytest.raises(RuntimeError, match="configs"):
        _unwrap_autotuner(Dummy())
