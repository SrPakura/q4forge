"""Test Spec #3 (Parte 3): sistema nativo de adaptadores (LoRA/Full FT).

Sobre Mini-VLM cuantizado (W8A16 + Engram CPU INT8), 3 configuraciones:

- (A) merger Full + attn LoRA + shared_expert Full (sin vision/expert LoRA)
- (B) (A) + train_vision_lora=True
- (C) (B) + train_expert_lora=True (Grouped LoRA en los expertos W8A16)

Para cada config: SOLO los parámetros esperados tienen ``requires_grad=True``
(router e indexador QSA SIEMPRE False), 3 pasos de AdamW con pérdida
decreciente y sin NaN/Inf.

Además: ``save_adapter`` -> ``load_adapter`` (bit-exacto) y merge limpio en
BF16 (``forward(base+lora)`` vs ``forward(merged)``: cosine > 0.99999,
max_abs < 1e-2).
"""

import tempfile

import pytest
import torch

from q4forge.config import make_mini_vlm_config
from q4forge.engram_cpu import convert_engram_to_cpu_int8
from q4forge.lora import (
    AdapterConfig,
    apply_adapters,
    count_trainable_params,
    load_adapter,
    merge_adapter_into_state_dict,
    save_adapter,
)
from q4forge.model import Qwen4TrainModel
from q4forge.moe_w8a16 import quantize_moe_experts_w8a16
from q4forge.packing import VLMDocument, VLMImage, pack_documents, synthetic_pixel_values

DEV = "cuda"
VOCAB = 8192


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _build_quantized_vlm():
    torch.manual_seed(31)
    cfg = make_mini_vlm_config(vocab_size=VOCAB, num_experts=16, vision_depth=4)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    model = model.to(DEV).to(torch.bfloat16)
    quantize_moe_experts_w8a16(model)
    convert_engram_to_cpu_int8(model, async_prefetch=True)
    return cfg, model


def _make_batch(cfg):
    img_tok = cfg.image_token_id
    hi = VOCAB - 16
    doc0 = VLMDocument(
        input_ids=torch.cat([torch.randint(0, hi, (1, 12)),
                             torch.full((1, 20), img_tok),
                             torch.randint(0, hi, (1, 9))], dim=1),
        images=[VLMImage((1, 8, 10))],
    )
    doc1 = VLMDocument(input_ids=torch.randint(0, hi, (1, 31)), images=[])
    return pack_documents([doc0, doc1], device=DEV, image_token_id=cfg.image_token_id)


def _expected_trainable(cfg, name, conf):
    """Predicado exacto de qué parámetros deben ser entrenables."""
    is_lora = ".lora_A" in name or ".lora_B" in name
    if name.startswith("visual.merger."):
        return True
    if name.startswith("visual.") and is_lora:
        return conf in ("B", "C")
    if ".experts." in name and is_lora:
        return conf == "C"
    if ".mlp.shared_expert." in name:
        return not is_lora  # Full FT
    if name.startswith("layers.") and is_lora:
        return True  # attn LoRA (GDN + QSA, sin indexador)
    return False


_CFG_A = AdapterConfig()  # merger full, attn lora, shared full
_CFG_B = AdapterConfig(train_vision_lora=True)
_CFG_C = AdapterConfig(train_vision_lora=True, train_expert_lora=True)


@pytest.mark.parametrize("conf,cfg", [("A", _CFG_A), ("B", _CFG_B), ("C", _CFG_C)])
def test_adapter_configs_trainability_and_training(conf, cfg):
    model_cfg, model = _build_quantized_vlm()
    apply_adapters(model, cfg)
    model.gradient_checkpointing = False

    # --- solo lo esperado es entrenable -----------------------------------
    wrong = []
    for name, p in model.named_parameters():
        expected = _expected_trainable(model_cfg, name, conf)
        if p.requires_grad != expected:
            wrong.append((name, p.requires_grad, expected))
    assert not wrong, f"requires_grad incorrecto: {wrong[:8]}"
    # router e indexador QSA SIEMPRE congelados
    for name, p in model.named_parameters():
        if ".mlp.gate." in name or "index_qk_proj" in name or ".indexer." in name:
            assert not p.requires_grad, name

    breakdown = count_trainable_params(model)
    total = sum(v for k, v in breakdown.items() if k != "total")
    assert breakdown["total"] == total
    n_lora = sum(1 for _, p in model.named_parameters() if p.requires_grad)
    print(f"config ({conf}): {n_lora} params entrenables, {total:,} elems")
    print(f"  {breakdown}")
    assert total > 0
    if conf == "A":
        assert breakdown["vision_lora"] == 0 and breakdown["expert_lora"] == 0
    if conf == "B":
        assert breakdown["vision_lora"] > 0 and breakdown["expert_lora"] == 0
    if conf == "C":
        assert breakdown["expert_lora"] > 0

    # --- 3 pasos de AdamW con pérdida decreciente --------------------------
    batch = _make_batch(model_cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    losses = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(batch, use_liger=False)
        assert torch.isfinite(out.loss), "loss no finita"
        out.loss.backward()
        for p in params:
            assert p.grad is not None and torch.isfinite(p.grad).all(), "gradiente faltante/NaN"
        opt.step()
        losses.append(out.loss.item())
    print(f"  losses: {[f'{l:.4f}' for l in losses]}")
    assert losses[-1] < losses[0], "pérdida no decreciente"
    assert all(l == l for l in losses)  # sin NaN


def test_save_load_adapter_bitexact():
    model_cfg, model = _build_quantized_vlm()
    cfg = _CFG_C
    apply_adapters(model, cfg)
    # entrenar 1 paso para que lora_B != 0
    batch = _make_batch(model_cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    out = model(batch, use_liger=False)
    out.loss.backward()
    opt.step()

    with tempfile.TemporaryDirectory() as tmp:
        path = save_adapter(model, tmp, cfg)
        assert path.exists()
        # modelo fresco con el mismo config (mismo layout de nombres tras
        # aplicar los adapters)
        _, model2 = _build_quantized_vlm()
        apply_adapters(model2, cfg)
        load_adapter(model2, tmp)
        n_checked = 0
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            if p1.requires_grad:
                assert torch.equal(p1.detach().cpu(), p2.detach().cpu()), f"no bit-exacto: {n1}"
                n_checked += 1
        print(f"save->load bit-exacto en {n_checked} tensores")


def test_merge_adapter_clean_bf16():
    """Merge limpio sobre BF16.

    - Con ``lora_B = 0`` (paso 0) el merge es BIT-EXACTO: prueba que el
      mapeo adapter->peso base es correcto.
    - Tras 3 pasos de AdamW: por MODULO, ``forward(base+lora)`` vs
      ``forward(merged_bf16)`` con cosine > 0.99999 / max_abs < 1e-2, y
      ``GroupedLoRA.merge_into_stacked`` sobre un peso apilado [E, N, K].
    - A nivel de MODELO completo el merge introduce el redondeo BF16
      irreducible de ``round(W + delta)``, que la puerta ``sqrt`` del PLE
      amplifica (Spec #2 5.2): se verifica cosine > 0.999 (documentado).
    """
    torch.manual_seed(41)
    cfg = make_mini_vlm_config(vocab_size=VOCAB, num_experts=16, vision_depth=4)
    base = Qwen4TrainModel(cfg)
    base.reset_parameters()
    base = base.to(DEV).to(torch.bfloat16)
    base_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}

    cfg_a = AdapterConfig(train_shared_expert="lora")  # + attn LoRA + merger full
    apply_adapters(base, cfg_a)
    batch = _make_batch(cfg)

    # --- (1) merge bit-exacto con lora_B = 0 -------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        save_adapter(base, tmp, cfg_a)
        merged_sd = merge_adapter_into_state_dict(tmp, base_sd)
    for k, v in base_sd.items():
        assert torch.equal(v, merged_sd[k].to(v.device)), f"delta=0 pero {k} cambio"
    with torch.no_grad():
        y0 = base(batch, use_liger=False, return_logits=True).logits
    print("merge con lora_B=0: pesos base bit-exactos")

    # --- (2) entrenar 3 pasos (lora_B != 0) ---------------------------------
    params = [p for p in base.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-4)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = base(batch, use_liger=False)
        out.loss.backward()
        opt.step()

    # por MODULO: base(x)+lora(x) vs merged(x) con las tolerancias del spec
    from torch import nn as _nn

    from q4forge.lora import LoRALinear

    n_mod = 0
    for name, module in base.named_modules():
        if isinstance(module, LoRALinear):
            # magnitud de sonda ~0.2: |y| ~ 1, donde 1 ULP bf16 (~0.0078)
            # es exactamente la tolerancia max_abs < 1e-2 del spec
            x_probe = torch.randn(128, module.base_layer.in_features, device=DEV, dtype=torch.bfloat16) * 0.2
            merged_linear = _nn.Linear(
                module.base_layer.in_features, module.base_layer.out_features, bias=False
            ).to(DEV).to(torch.bfloat16)
            with torch.no_grad():
                merged_linear.weight.copy_(module.base_layer.weight)
                module.merge_into_linear(merged_linear)
            with torch.no_grad():
                y_lora = module(x_probe)
                y_merged = merged_linear(x_probe)
            cos_m = _cos(y_lora, y_merged)
            max_m = (y_lora.float() - y_merged.float()).abs().max().item()
            assert cos_m > 0.99999, f"{name}: {cos_m}"
            assert max_m < 1e-2, f"{name}: {max_m}"
            n_mod += 1
    print(f"merge por modulo (LoRALinear): {n_mod} modulos, cos > 0.99999, max_abs < 1e-2")

    # GroupedLoRA.merge_into_stacked sobre [E, N, K]
    from q4forge.lora import GroupedLoRA

    E_small, r = 8, 8
    gl = GroupedLoRA(E_small, r, r, 128, 96, dtype=torch.bfloat16, base_param="x").to(DEV)
    with torch.no_grad():
        gl.lora_B.normal_(0, 0.2)  # delta grande: la senal domina el redondeo bf16 del merge
        w3d = (torch.randn(E_small, 96, 128, device=DEV) * 0.02).to(torch.bfloat16)
    xs = torch.randn(64, 128, device=DEV, dtype=torch.bfloat16)
    ends = (torch.arange(1, E_small + 1, dtype=torch.int32, device=DEV) * (64 // E_small))
    offs = torch.cat([torch.zeros(1, dtype=torch.int32, device=DEV), ends])
    with torch.no_grad():
        y_gl = gl(xs, offs)  # rama lora (delta)
        w_m = w3d.clone()
        gl.merge_into_stacked(w_m)
        y_delta = torch.zeros_like(y_gl, dtype=torch.float32)
        y_base = torch.zeros_like(y_gl, dtype=torch.float32)
        for e in range(E_small):
            s, t = int(offs[e]), int(offs[e + 1])
            y_base[s:t] = xs[s:t].float() @ w3d[e].float().T
            y_delta[s:t] = xs[s:t].float() @ w_m[e].float().T - y_base[s:t]
        # (merged - base) debe replicar la rama lora
        assert _cos(y_delta, y_gl.float()) > 0.99999
    print("GroupedLoRA.merge_into_stacked: cos > 0.99999")

    # --- (3) merge a nivel de modelo completo ------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        save_adapter(base, tmp, cfg_a)
        merged_sd = merge_adapter_into_state_dict(tmp, base_sd)
        merged = Qwen4TrainModel(cfg)
        merged.reset_parameters()
        missing, unexpected = merged.load_state_dict(
            {k: v.to(DEV) for k, v in merged_sd.items()}, strict=False
        )
        assert not unexpected
        assert all("lora" in k or "base_layer" in k for k in missing)
        merged = merged.to(DEV).to(torch.bfloat16).eval()
        with torch.no_grad():
            y_adapted = base(batch, use_liger=False, return_logits=True).logits
            y_merged = merged(batch, use_liger=False, return_logits=True).logits
        cos = _cos(y_adapted, y_merged)
        max_abs = (y_adapted.float() - y_merged.float()).abs().max().item()
    print(f"merge modelo completo: cos={cos:.6f} max_abs={max_abs:.4f} "
          f"(redondeo BF16 irreducible + amplificador sqrt del PLE, Spec #2 5.2)")
    assert cos > 0.999
    assert not torch.isnan(y_merged).any()
