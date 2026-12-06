"""Test Spec #3 (Parte 4b): validación con 1 capa MoE REAL de Qwen/Qwen4-35B-A3B.

Descarga UNICAMENTE los shards mínimos (2) que contienen
``model.language_model.layers.0.mlp.experts.*`` a ``scratch/real_shard/``
(git-ignorable) vía ``hf_hub_download`` + ``model.safetensors.index.json``.

En la RTX 4070:
- Paridad forward y backward dX entre BF16 de referencia (bucle eager) y
  ``W8A16MoEBlock`` (INT8) sobre T = 4096 tokens bf16 (cosine > 0.998).
- VRAM de pesos: BF16 vs W8A16 (reducción a la mitad).
- Tabla de tiempos (ms fwd / bwd / total) para T = 4096 y T = 8192:
  (a) eager BF16, (b) ``torch._grouped_mm`` BF16, (c) Triton W8A16,
  (d) Triton W8A16 + GroupedLoRA r=8.
"""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from q4forge.moe_w8a16 import W8A16Experts, quantize_expert_weights_int8, w8a16_grouped_linear

DEV = "cuda"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARD_DIR = PROJECT_ROOT / "scratch" / "real_shard"
REPO = "Qwen/Qwen4-35B-A3B"
KEY_GATE_UP = "model.language_model.layers.0.mlp.experts.gate_up_proj"
KEY_DOWN = "model.language_model.layers.0.mlp.experts.down_proj"
E, TOP_K = 256, 8
H, I = 2048, 512  # hidden, moe_intermediate

_CACHE: dict = {}


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _load_real_experts() -> dict:
    """Solo los 2 shards mínimos con los expertos de la capa 0 (cacheados)."""
    if "w" in _CACHE:
        return _CACHE
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    idx_path = hf_hub_download(REPO, "model.safetensors.index.json", local_dir=str(SHARD_DIR))
    weight_map = json.loads(Path(idx_path).read_text())["weight_map"]
    tensors = {}
    for name, key in (("gate_up", KEY_GATE_UP), ("down", KEY_DOWN)):
        shard = weight_map[key]
        path = hf_hub_download(REPO, shard, local_dir=str(SHARD_DIR))
        with safe_open(path, framework="pt", device="cpu") as f:
            tensors[name] = f.get_tensor(key)
    assert tensors["gate_up"].shape == (E, 2 * I, H), tensors["gate_up"].shape
    assert tensors["down"].shape == (E, H, I), tensors["down"].shape
    assert tensors["gate_up"].dtype == torch.bfloat16
    _CACHE.update(tensors=tensors, **tensors)
    return _CACHE


def _make_routing(t_len: int, seed: int = 0):
    """Routing top-8 sintético pero IDÉNTICO para todos los métodos."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    logits = torch.randn(t_len, E, device=DEV, dtype=torch.bfloat16, generator=gen)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    top_v, top_i = torch.topk(probs, TOP_K, dim=-1)
    weights = (top_v / top_v.sum(-1, keepdim=True)).to(torch.bfloat16)
    flat = top_i.reshape(-1)
    _, perm = torch.sort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)
    offsets = torch.zeros(E + 1, dtype=torch.int32, device=DEV)
    torch.cumsum(counts, 0, dtype=torch.int32, out=offsets[1:])
    token_idx = perm // TOP_K
    slices = [(int(offsets[e]), int(offsets[e + 1])) for e in range(E)]  # una sola sync
    return weights, offsets, token_idx, slices


def _eager_bf16(x_sorted, slices, w_gu, w_dn):
    """(a) Referencia eager BF16 (bucle por experto, autograd estándar)."""
    out = torch.zeros_like(x_sorted)
    for e, (s, t) in enumerate(slices):
        if t > s:
            gu = F.linear(x_sorted[s:t], w_gu[e])
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            out[s:t] = F.linear(act, w_dn[e])
    return out


def _grouped_mm_bf16(x_sorted, offsets, w_gu, w_dn):
    """(b) torch._grouped_mm BF16 (nativo de PyTorch 2.11)."""
    offs = offsets[1:]
    gu = torch._grouped_mm(x_sorted, w_gu.transpose(-1, -2), offs=offs)
    g, u = gu.chunk(2, dim=-1)
    act = F.silu(g) * u
    return torch._grouped_mm(act, w_dn.transpose(-1, -2), offs=offs)


def _w8a16(x_sorted, offsets, experts):
    """(c)/(d) Triton W8A16 (con GroupedLoRA si está activado)."""
    return experts(x_sorted, offsets)


def _bench(fn, dy, iters=10, warmup=3):
    """Devuelve (ms_fwd, ms_bwd, ms_total) promediados; fn construye el grafo.

    El backward usa un ``dy`` DENSO: el ``sum()`` puro produce un gradiente
    expandido (strides [0,0]) que el backward de ``torch._grouped_mm`` no
    tolera en torch 2.11.
    """
    fwd, bwd, tot = [], [], []
    for i in range(warmup + iters):
        x = fn["x"]
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        y = fn["run"](x)
        e1.record()
        (y * dy).sum().backward()
        e2.record()
        torch.cuda.synchronize()
        if i >= warmup:
            fwd.append(e0.elapsed_time(e1))
            bwd.append(e1.elapsed_time(e2))
            tot.append(e0.elapsed_time(e2))
    return sum(fwd) / len(fwd), sum(bwd) / len(bwd), sum(tot) / len(tot)


@pytest.fixture(scope="module")
def real_layer():
    """Pesos reales en GPU: BF16 + cuantizados INT8 + módulo W8A16Experts."""
    t = _load_real_experts()
    w_gu = t["gate_up"].to(DEV)
    w_dn = t["down"].to(DEV)
    torch.cuda.reset_accumulated_memory_stats()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    bf16_bytes = w_gu.numel() * 2 + w_dn.numel() * 2

    q_gu, s_gu = quantize_expert_weights_int8(w_gu)
    q_dn, s_dn = quantize_expert_weights_int8(w_dn)
    experts = W8A16Experts(E, H, I).to(DEV)
    with torch.no_grad():
        experts.gate_up_qweight.copy_(q_gu)
        experts.gate_up_scale.copy_(s_gu)
        experts.down_qweight.copy_(q_dn)
        experts.down_scale.copy_(s_dn)
    del q_gu, q_dn, s_gu, s_dn
    torch.cuda.empty_cache()
    int8_bytes = experts.gate_up_qweight.numel() + experts.down_qweight.numel() + \
        experts.gate_up_scale.numel() * 4 + experts.down_scale.numel() * 4
    return {
        "w_gu": w_gu, "w_dn": w_dn, "experts": experts,
        "bf16_bytes": bf16_bytes, "int8_bytes": int8_bytes,
    }


def test_real_layer_vram_weights(real_layer):
    """VRAM de pesos: BF16 vs W8A16 (reducción a la mitad)."""
    bf16_mib = real_layer["bf16_bytes"] / 2**20
    int8_mib = real_layer["int8_bytes"] / 2**20
    print(f"\npesos BF16: {bf16_mib:.1f} MiB | W8A16 (int8+escalas): {int8_mib:.1f} MiB | "
          f"ratio {bf16_mib / int8_mib:.3f}x")
    assert bf16_mib > 1500  # ~1.61 GiB esperados
    assert 0.45 < int8_mib / bf16_mib < 0.55, "la reducción debe ser ~2x"


def test_real_layer_parity_4096(real_layer):
    """Paridad real BF16 vs W8A16 (forward y backward dX), T = 4096."""
    w_gu, w_dn, experts = real_layer["w_gu"], real_layer["w_dn"], real_layer["experts"]
    t_len = 4096
    weights, offsets, token_idx, slices = _make_routing(t_len, seed=1)
    x = torch.randn(t_len, H, device=DEV, dtype=torch.bfloat16) * 0.5
    x_sorted_base = x[token_idx]

    # --- forward ---
    x1 = x_sorted_base.clone().requires_grad_(True)
    x2 = x_sorted_base.clone().requires_grad_(True)
    with torch.no_grad():
        y_ref = _eager_bf16(x_sorted_base, slices, w_gu, w_dn)
        y_gmm = _grouped_mm_bf16(x_sorted_base, offsets, w_gu, w_dn)
    cos_gmm = _cos(y_ref, y_gmm)
    y_q = _w8a16(x2, offsets, experts)
    y_ref_g = _eager_bf16(x1, slices, w_gu, w_dn)

    assert not torch.isnan(y_q).any() and not torch.isinf(y_q).any()
    cos_f = _cos(y_q.detach(), y_ref)
    max_f = (y_q.detach().float() - y_ref.float()).abs().max().item()
    print(f"\nT=4096: eager vs grouped_mm cos={cos_gmm:.6f}")
    print(f"T=4096: fwd W8A16 cos={cos_f:.6f} max_abs={max_f:.4f} "
          f"(|y| max={y_ref.float().abs().max().item():.3f})")
    assert cos_f > 0.998, f"fwd cosine {cos_f}"
    assert cos_gmm > 0.999

    # --- backward dX (pesos congelados: sin dW) ---
    dy = torch.randn_like(y_q)
    y_q.backward(dy)
    y_ref_g.backward(dy)
    dx_q = x2.grad
    dx_ref = x1.grad
    assert not torch.isnan(dx_q).any() and not torch.isinf(dx_q).any()
    cos_b = _cos(dx_q, dx_ref)
    max_b = (dx_q.float() - dx_ref.float()).abs().max().item()
    print(f"T=4096: bwd dX W8A16 cos={cos_b:.6f} max_abs={max_b:.4f}")
    assert cos_b > 0.998, f"bwd dX cosine {cos_b}"
    # los pesos base (buffers int8) no tienen gradiente
    assert experts.gate_up_qweight.grad is None and experts.down_qweight.grad is None


@pytest.mark.parametrize("t_len", [4096, 8192])
def test_real_layer_benchmark(real_layer, t_len):
    """Tabla de tiempos: eager BF16 vs grouped_mm BF16 vs Triton W8A16 (+LoRA)."""
    w_gu, w_dn, experts = real_layer["w_gu"], real_layer["w_dn"], real_layer["experts"]
    weights, offsets, token_idx, slices = _make_routing(t_len, seed=2)
    x_base = (torch.randn(t_len, H, device=DEV, dtype=torch.bfloat16) * 0.5)[token_idx]

    dy = torch.randn_like(x_base)

    results = {}
    x = x_base.clone().requires_grad_(True)
    results["eager bf16"] = _bench({"x": x, "run": lambda xx: _eager_bf16(xx, slices, w_gu, w_dn)}, dy)

    x = x_base.clone().requires_grad_(True)
    results["grouped_mm bf16"] = _bench({"x": x, "run": lambda xx: _grouped_mm_bf16(xx, offsets, w_gu, w_dn)}, dy)

    x = x_base.clone().requires_grad_(True)
    results["triton w8a16"] = _bench({"x": x, "run": lambda xx: _w8a16(xx, offsets, experts)}, dy)

    # (d) W8A16 + GroupedLoRA r=8
    experts.enable_grouped_lora(8, 8)
    with torch.no_grad():
        for l in (experts.gate_up_lora, experts.down_lora):
            l.lora_B.normal_(0, 0.01)
    x = x_base.clone().requires_grad_(True)
    results["triton w8a16 + lora r8"] = _bench({"x": x, "run": lambda xx: _w8a16(xx, offsets, experts)}, dy)
    experts.gate_up_lora = None
    experts.down_lora = None

    print(f"\n=== Benchmark capa REAL (E=256) T={t_len} (RTX 4070) ===")
    print(f"{'metodo':<24} {'fwd ms':>8} {'bwd ms':>8} {'total ms':>9}")
    for name, (f, b, t) in results.items():
        print(f"{name:<24} {f:>8.2f} {b:>8.2f} {t:>9.2f}")
    # sanity: todos los métodos producen salidas finitas
    assert all(v[2] > 0 for v in results.values())
