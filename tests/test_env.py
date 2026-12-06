"""Test de entorno: stack CUDA + informe exacto de shapes/GiB desde meta/config.json."""

import json
import math
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = PROJECT_ROOT / "meta"


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for d in range(3, math.isqrt(value) + 1, 2):
        if value % d == 0:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def test_environment_and_report():
    # --- GPU ---
    assert torch.cuda.is_available(), "CUDA no disponible"
    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"\nGPU: {name} | compute capability: sm_{cc[0]}{cc[1]}")
    assert cc == (8, 9), f"Se esperaba SM89 (RTX 4070), recibido sm_{cc[0]}{cc[1]}"

    # --- Imports + micro-smoke en CUDA ---
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    q = torch.randn(1, 16, 4, 32, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 32, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 16, 8, 32, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(1, 16, 8, device="cuda", dtype=torch.float32)
    beta = torch.rand(1, 16, 8, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 16], device="cuda", dtype=torch.int32)
    out = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
    assert out[0].shape == (1, 16, 8, 32)
    print("fla chunk_gated_delta_rule: OK (acepta cu_seqlens)")

    from causal_conv1d import causal_conv1d_fn

    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)  # channel-last
    w = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16)
    seq_idx = torch.zeros(1, 16, device="cuda", dtype=torch.int32)
    out = causal_conv1d_fn(x, w, None, seq_idx=seq_idx, activation="silu")
    assert out.shape == x.shape
    print("causal_conv1d_fn: OK (acepta seq_idx; requiere layout channel-last)")

    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    h = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lm_w = torch.randn(1000, 128, device="cuda", dtype=torch.bfloat16)
    tgt = torch.randint(0, 1000, (16,), device="cuda")
    loss = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)(lin_weight=lm_w, _input=h, target=tgt)
    loss.backward()
    assert torch.isfinite(loss)
    print("LigerFusedLinearCrossEntropyLoss: OK (forward+backward en CUDA)")

    from torch.nn.attention.flex_attention import flex_attention

    fq = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.bfloat16)
    fk = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.bfloat16)
    fv = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.bfloat16)
    out = flex_attention(fq, fk, fv, enable_gqa=False)
    assert out.shape == fq.shape
    print("flex_attention: OK")

    # --- Informe exacto desde meta/config.json ---
    cfg = json.loads((META / "config.json").read_text())["text_config"]
    ngram_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    head_dim = cfg["ple_embed_dim"] // ngram_heads
    sizes = [
        _nth_prime_after(cfg["ngram_vocab_size_base"] - 1, head_idx + 1)
        for head_idx in range(ngram_heads)
    ]
    total = sum(sizes)
    divisor = cfg["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(total / divisor) * divisor
    parts = cfg["split_ngram_parts"]
    shard_rows = padded // parts

    ngram_params = padded * head_dim
    bf16_bytes = ngram_params * 2
    int8_bytes = ngram_params * 1

    print("\n=== INFORME Qwen4-35B-A3B (desde meta/config.json) ===")
    print(f"ngram_embedding: {parts} shards de [{shard_rows}, {head_dim}]")
    print(f"  vocab total (padded): {padded:,} filas x {head_dim} dims = {ngram_params/1e9:.3f}B params")
    print(f"  BF16: {bf16_bytes/2**30:.2f} GiB | INT8: {int8_bytes/2**30:.2f} GiB")
    print(f"  (suma de primos por cabeza: min={min(sizes):,}, max={max(sizes):,})")

    e, moe_i, h = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
    gu = e * (2 * moe_i) * h
    dn = e * h * moe_i
    print(f"expertos por capa (apilados): gate_up_proj [{e}, {2*moe_i}, {h}] ({gu/1e6:.1f}M), "
          f"down_proj [{e}, {h}, {moe_i}] ({dn/1e6:.1f}M)")
    print(f"  total expertos/capa: {(gu+dn)/1e6:.1f}M params -> BF16 {(gu+dn)*2/2**20:.1f} MiB, "
          f"INT8 {(gu+dn)/2**20:.1f} MiB")

    # El jefe estimó ~41 GB BF16 / ~20.5 GB INT8: verificamos
    assert abs(bf16_bytes / 1e9 - 41.0) < 1.0, f"BF16 esperado ~41 GB, calculado {bf16_bytes/1e9:.2f} GB"
    assert abs(int8_bytes / 1e9 - 20.5) < 0.5, f"INT8 esperado ~20.5 GB, calculado {int8_bytes/1e9:.2f} GB"
    assert shard_rows == 1_250_028, f"filas por shard esperadas 1,250,028; calculadas {shard_rows}"
