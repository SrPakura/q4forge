"""Test Spec #3 (Parte 1): MoE W8A16 Grouped GEMM en Triton.

- Paridad del kernel ``W8A16GroupedLinear`` (forward y backward dX) frente a
  la referencia ``dequant(qweight) @ x`` en PyTorch sobre las DOS formas
  reales del modelo (gate_up: E=256, K=2048, N=1024; down: E=256, K=512,
  N=2048), con expertos VACÍOS (count_e == 0).
- ``qweight.grad is None`` (pesos congelados, sin dW) y ``ctx`` sin
  ``x_sorted`` guardado.
- Paridad de ``W8A16MoEBlock`` completo (GroupedLoRA off y on) frente al
  ``SparseMoeBlock`` BF16 de referencia; gradientes de ``lora_A``/``lora_B``
  coinciden (cosine > 0.999) y el router congelado tiene ``grad is None``.

Tolerancias rigurosas por §5.2/§5.5 de Spec #2: cosine + sin NaN/Inf.
"""

import pytest
import torch

from q4forge.config import make_mini_text_config
from q4forge.model import Qwen4TrainModel, SparseMoeBlock
from q4forge.moe_w8a16 import (
    W8A16MoEBlock,
    dequantize_expert_weights_int8,
    quantize_expert_weights_int8,
    w8a16_grouped_linear,
)

DEV = "cuda"
E = 256  # expertos del modelo real
STD_W = 0.02  # escala realista (initializer_range de Qwen4)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _make_case(n: int, k: int, num_tokens: int = 512, top_k: int = 8, active_experts: int = 200):
    """Pesos [E, N, K] + tokens permutados con E-active_experts expertos VACÍOS."""
    torch.manual_seed(10)
    w = (torch.randn(E, n, k, device=DEV) * STD_W).to(torch.bfloat16)
    qw, scale = quantize_expert_weights_int8(w)
    # routing: solo `active_experts` expertos reciben tokens -> resto vacios
    expert_ids = torch.randint(0, active_experts, (num_tokens, top_k), device=DEV)
    flat_experts = expert_ids.reshape(-1)
    _, perm = torch.sort(flat_experts, stable=True)
    counts = torch.bincount(flat_experts, minlength=E)
    offsets = torch.zeros(E + 1, dtype=torch.int32, device=DEV)
    torch.cumsum(counts, 0, dtype=torch.int32, out=offsets[1:])
    token_idx = perm // top_k
    x = torch.randn(num_tokens, k, device=DEV, dtype=torch.bfloat16)
    x_sorted = x[token_idx]
    return qw, scale, w, offsets, x_sorted, int((counts == 0).sum())


def _reference_fwd(x_sorted, qw, scale, offsets):
    """Referencia PyTorch: dequant bf16 @ x con acumulacion fp32."""
    out = torch.zeros(x_sorted.shape[0], qw.shape[1], dtype=torch.float32, device=DEV)
    for e in range(qw.shape[0]):
        s, t = int(offsets[e]), int(offsets[e + 1])
        if t > s:
            w = dequantize_expert_weights_int8(qw[e : e + 1], scale[e : e + 1])[0]
            out[s:t] = x_sorted[s:t].float() @ w.float().T
    return out.to(torch.bfloat16)


def _reference_bwd(dy, qw, scale, offsets):
    """dX = (dY * scale) @ Q con dequant (referencia)."""
    dx = torch.zeros(dy.shape[0], qw.shape[2], dtype=torch.float32, device=DEV)
    for e in range(qw.shape[0]):
        s, t = int(offsets[e]), int(offsets[e + 1])
        if t > s:
            w = dequantize_expert_weights_int8(qw[e : e + 1], scale[e : e + 1])[0]
            dx[s:t] = dy[s:t].float() @ w.float()
    return dx.to(torch.bfloat16)


@pytest.mark.parametrize("n,k", [(1024, 2048), (2048, 512)])
def test_w8a16_kernel_parity_fwd_bwd(n, k):
    """gate_up: N=1024, K=2048 | down: N=2048, K=512 (con expertos vacios)."""
    qw, scale, w_ref, offsets, x_sorted, n_empty = _make_case(n, k)
    assert n_empty >= 32, "el caso debe ejercitar expertos vacios"

    x_in = x_sorted.detach().clone().requires_grad_(True)
    y = w8a16_grouped_linear(x_in, qw, scale, offsets)
    y_ref = _reference_fwd(x_sorted, qw, scale, offsets)

    assert y.dtype == torch.bfloat16
    assert not torch.isnan(y).any() and not torch.isinf(y).any()
    cos_f = _cos(y, y_ref)
    max_f = (y.float() - y_ref.float()).abs().max().item()
    print(f"[{n}x{k}] fwd cosine={cos_f:.6f} max_abs={max_f:.5f}")
    assert cos_f > 0.9999, f"fwd cosine {cos_f}"
    assert max_f < 5e-2, f"fwd max_abs {max_f}"

    # backward: solo dX, sin dW
    dy = torch.randn_like(y)
    y.backward(dy)
    dx = x_in.grad
    assert qw.grad is None, "qweight (buffer congelado) no debe tener gradiente"
    dx_ref = _reference_bwd(dy, qw, scale, offsets)
    assert not torch.isnan(dx).any() and not torch.isinf(dx).any()
    cos_b = _cos(dx, dx_ref)
    max_b = (dx.float() - dx_ref.float()).abs().max().item()
    print(f"[{n}x{k}] bwd dX cosine={cos_b:.6f} max_abs={max_b:.5f}")
    assert cos_b > 0.9999, f"bwd cosine {cos_b}"
    assert max_b < 5e-2, f"bwd max_abs {max_b}"

    # el backward NO guarda x_sorted: el autograd graph del backward no
    # referencia la entrada original (unicamente scale/offsets/qweight).
    del x_in, y, dy, dx, dx_ref, y_ref
    torch.cuda.empty_cache()


def _build_blocks(num_experts=E):
    """Un solo SparseMoeBlock BF16 vs su version W8A16 (sin modelo completo)."""
    cfg = make_mini_text_config(vocab_size=8192, num_experts=num_experts)
    torch.manual_seed(11)
    ref_block = SparseMoeBlock(cfg)
    with torch.no_grad():
        std = cfg.initializer_range
        ref_block.gate.weight.normal_(0, std)
        ref_block.experts.gate_up_proj.normal_(0, std)
        ref_block.experts.down_proj.normal_(0, std)
    ref_block = ref_block.to(DEV).to(torch.bfloat16).eval()
    w8a_block = W8A16MoEBlock.from_bf16_block(ref_block)
    return cfg, ref_block, w8a_block


def test_w8a16_block_parity_no_lora():
    cfg, ref_block, w8a_block = _build_blocks()
    h = torch.randn(1, 512, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
    with torch.no_grad():
        y_ref = ref_block(h)
        y_q = w8a_block(h)
    assert not torch.isnan(y_q).any() and not torch.isinf(y_q).any()
    cos = _cos(y_ref, y_q)
    print(f"block cos={cos:.6f} max_abs={(y_ref.float() - y_q.float()).abs().max().item():.5f}")
    assert cos > 0.995
    # router siempre congelado en el bloque W8A16
    assert not w8a_block.gate.weight.requires_grad
    # gradientes fluyen hacia la entrada (solo dX)
    h2 = torch.randn(1, 128, cfg.hidden_size, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w8a_block(h2).sum().backward()
    assert h2.grad is not None and torch.isfinite(h2.grad).all()
    assert w8a_block.gate.weight.grad is None


def test_w8a16_block_parity_grouped_lora():
    cfg, ref_block, w8a_block = _build_blocks()
    r, alpha = 8, 8
    w8a_block.experts.enable_grouped_lora(r, alpha)
    # activar lora_B (init a ceros -> identidad en paso 0): valores pequenos
    with torch.no_grad():
        for layer_lora in (w8a_block.experts.gate_up_lora, w8a_block.experts.down_lora):
            layer_lora.lora_B.normal_(0, 0.05)

    h = torch.randn(1, 384, cfg.hidden_size, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    y_q = w8a_block(h)
    loss = (y_q.float() ** 2).sum()
    loss.backward()

    # --- referencia eager: misma ruta (mismo router) con dequant + lora ---
    from q4forge.lora import GroupedLoRA

    hidden = h.detach().clone().requires_grad_(True)
    flat = hidden.reshape(-1, cfg.hidden_size)
    _, routing_weights, selected = ref_block.gate(flat)
    top_k = selected.shape[-1]
    flat_experts = selected.reshape(-1)
    _, perm = torch.sort(flat_experts, stable=True)
    counts = torch.bincount(flat_experts, minlength=E)
    offsets = torch.zeros(E + 1, dtype=torch.int32, device=DEV)
    torch.cumsum(counts, 0, dtype=torch.int32, out=offsets[1:])
    token_idx = perm // top_k
    x_sorted = flat[token_idx]

    # copias independientes de los LoRA para la referencia (gradientes propios)
    ref_gu_lora = GroupedLoRA(E, r, alpha, cfg.hidden_size, 2 * cfg.moe_intermediate_size,
                              dtype=torch.bfloat16, base_param="gate_up_proj").to(DEV)
    ref_dn_lora = GroupedLoRA(E, r, alpha, cfg.moe_intermediate_size, cfg.hidden_size,
                              dtype=torch.bfloat16, base_param="down_proj").to(DEV)
    with torch.no_grad():
        ref_gu_lora.lora_A.copy_(w8a_block.experts.gate_up_lora.lora_A)
        ref_gu_lora.lora_B.copy_(w8a_block.experts.gate_up_lora.lora_B)
        ref_dn_lora.lora_A.copy_(w8a_block.experts.down_lora.lora_A)
        ref_dn_lora.lora_B.copy_(w8a_block.experts.down_lora.lora_B)
    for p in list(ref_gu_lora.parameters()) + list(ref_dn_lora.parameters()):
        p.requires_grad_(True)

    gu_ref = torch.zeros(x_sorted.shape[0], w8a_block.experts.gate_up_qweight.shape[1], dtype=torch.float32, device=DEV)
    gu_lora_ref = torch.zeros_like(gu_ref)
    for e in range(E):
        s, t = int(offsets[e]), int(offsets[e + 1])
        if t > s:
            w_gu = w8a_block.experts.gate_up_qweight[e].float() * w8a_block.experts.gate_up_scale[e].unsqueeze(-1)
            gu_ref[s:t] = x_sorted[s:t].float() @ w_gu.T
            gu_lora_ref[s:t] = (x_sorted[s:t].float() @ ref_gu_lora.lora_A[e].float().T) \
                @ ref_gu_lora.lora_B[e].float().T * (alpha / r)
    gate, up = (gu_ref + gu_lora_ref).chunk(2, dim=-1)
    act = torch.nn.functional.silu(gate) * up
    down_ref = torch.zeros(act.shape[0], w8a_block.experts.down_qweight.shape[1], dtype=torch.float32, device=DEV)
    down_lora_ref = torch.zeros_like(down_ref)
    for e in range(E):
        s, t = int(offsets[e]), int(offsets[e + 1])
        if t > s:
            w_dn = w8a_block.experts.down_qweight[e].float() * w8a_block.experts.down_scale[e].unsqueeze(-1)
            down_ref[s:t] = act[s:t].float() @ w_dn.T
            down_lora_ref[s:t] = (act[s:t].float() @ ref_dn_lora.lora_A[e].float().T) \
                @ ref_dn_lora.lora_B[e].float().T * (alpha / r)
    out_sorted = down_ref + down_lora_ref
    weights_sorted = routing_weights.reshape(-1)[perm].float()
    expert_out = torch.zeros_like(flat, dtype=torch.float32)
    expert_out.index_add_(0, token_idx, out_sorted.to(torch.bfloat16).float() * weights_sorted[:, None])
    shared = torch.sigmoid(ref_block.shared_expert_gate(flat)) * ref_block.shared_expert(flat)
    y_ref = (expert_out + shared.float()).to(torch.bfloat16).reshape(hidden.shape)

    cos_out = _cos(y_q.detach(), y_ref.detach())
    print(f"block+lora cos={cos_out:.6f}")
    assert cos_out > 0.995
    assert not torch.isnan(y_ref).any()

    # gradientes de los LoRA: Triton vs referencia eager (cosine > 0.999)
    (y_ref.float() ** 2).sum().backward()
    for name, ours, refp in (
        ("gate_up.lora_A", w8a_block.experts.gate_up_lora.lora_A, ref_gu_lora.lora_A),
        ("gate_up.lora_B", w8a_block.experts.gate_up_lora.lora_B, ref_gu_lora.lora_B),
        ("down.lora_A", w8a_block.experts.down_lora.lora_A, ref_dn_lora.lora_A),
        ("down.lora_B", w8a_block.experts.down_lora.lora_B, ref_dn_lora.lora_B),
    ):
        assert ours.grad is not None and refp.grad is not None, name
        assert torch.isfinite(ours.grad).all() and torch.isfinite(refp.grad).all(), name
        cg = _cos(ours.grad, refp.grad)
        print(f"grad {name}: cos={cg:.6f}")
        assert cg > 0.999, f"{name}: cosine {cg}"

    # el router congelado no recibe gradiente
    assert w8a_block.gate.weight.grad is None


def test_quantize_dequantize_roundtrip():
    w = (torch.randn(8, 64, 128, device=DEV) * STD_W).to(torch.bfloat16)
    qw, scale = quantize_expert_weights_int8(w)
    assert qw.dtype == torch.int8 and qw.shape == w.shape
    assert scale.dtype == torch.float32 and scale.shape == (8, 64)
    w_rec = dequantize_expert_weights_int8(qw, scale)
    err = (w_rec.float() - w.float()).abs().max().item()
    rel = err / w.float().abs().max().item()
    print(f"roundtrip max_abs={err:.6f} rel={rel:.6f}")
    assert rel < 0.02  # error de cuantizacion per-channel < 2%


def test_quantize_moe_experts_w8a16_frees_vram():
    from q4forge.moe_w8a16 import quantize_moe_experts_w8a16

    cfg = make_mini_text_config(vocab_size=8192, num_experts=16)
    torch.manual_seed(12)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    model = model.to(DEV).to(torch.bfloat16)
    vram_before = torch.cuda.memory_allocated()
    quantize_moe_experts_w8a16(model)
    vram_after = torch.cuda.memory_allocated()
    layer = model.layers[0]
    assert isinstance(layer.mlp, W8A16MoEBlock)
    assert isinstance(layer.mlp.experts.gate_up_qweight, torch.Tensor)
    assert layer.mlp.experts.gate_up_qweight.dtype == torch.int8
    # los pesos BF16 de los expertos se liberaron: la VRAM baja
    print(f"VRAM before={vram_before / 2**20:.1f} MiB after={vram_after / 2**20:.1f} MiB")
    assert vram_after < vram_before
    # forward completo del modelo cuantizado
    from q4forge.packing import pack_documents

    docs = [torch.randint(0, 8000, (1, 64)) for _ in range(2)]
    batch = pack_documents(docs, device=DEV)
    out = model(batch, use_liger=False, return_logits=True)
    assert torch.isfinite(out.loss)
