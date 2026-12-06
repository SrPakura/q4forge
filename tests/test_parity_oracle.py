"""Test 1: paridad de Qwen4TrainModel con el oráculo oficial (transformers 5.26.0).

Compara logits, loss y gradientes entre nuestro modelo y ``Qwen4MoeTextModel``
con EXACTAMENTE los mismos pesos, en BF16, con T=73 (no múltiplo de 4).
Incluye el test de memoria de Liger CE con el vocabulario real (248.320).
"""

import math

import pytest
import torch
import torch.nn.functional as F

from q4forge.config import make_mini_text_config
from q4forge.model import Qwen4TrainModel
from q4forge.packing import pack_documents

DEV = "cuda"


def _build_pair(vocab_size=4096, num_experts=16, seed=0):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    cfg = make_mini_text_config(vocab_size=vocab_size, num_experts=num_experts)
    cfg._attn_implementation = "eager"
    # El oráculo despacha a `grouped_mm` por defecto; para el test de paridad usamos
    # la MISMA matemática de referencia (bucle eager) que replica q4forge.
    cfg._experts_implementation = "eager"

    torch.manual_seed(seed)
    oracle = Qwen4MoeTextModel(cfg)
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    ours = Qwen4TrainModel(cfg)
    ours.load_from_oracle(oracle, lm_head.weight)
    # Paridad contra el oráculo EAGER: el umbral bf16 (max_abs < 5e-2) está
    # afinado para la matemática eager bit-idéntica. Spec #2 Parte 3: la ruta
    # eager queda disponible vía qsa_backend="eager" para tests de paridad
    # (flex es el backend por defecto del modelo).
    ours.qsa_backend = "eager"

    oracle.to(DEV).to(torch.bfloat16)
    ours.to(DEV).to(torch.bfloat16)
    lm_head.to(DEV).to(torch.bfloat16)
    oracle.eval()
    ours.eval()
    return cfg, oracle, lm_head, ours


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def test_parity_logits_loss_grads():
    cfg, oracle, lm_head, ours = _build_pair()
    T = 73
    torch.manual_seed(42)
    ids = torch.randint(0, cfg.vocab_size, (1, T), device=DEV)
    labels = torch.cat([ids[0, 1:], torch.full((1,), -100, device=DEV)]).unsqueeze(0)
    batch = pack_documents([ids], device=DEV)

    # --- forward oráculo ---
    with torch.no_grad():
        hs_o = oracle(input_ids=ids).last_hidden_state
    logits_o = lm_head(hs_o)
    valid = labels.ne(-100)
    loss_o = F.cross_entropy(
        logits_o.reshape(-1, cfg.vocab_size).float(), labels.reshape(-1), ignore_index=-100
    )

    # --- forward nuestro (sin Liger, para comparar logits) ---
    out = ours(batch, use_liger=False, return_logits=True)
    logits_u = out.logits
    loss_u = F.cross_entropy(
        logits_u.reshape(-1, cfg.vocab_size).float(), labels.reshape(-1), ignore_index=-100
    )

    mad = _max_abs(logits_o, logits_u)
    cos = _cos(logits_o, logits_u)
    print(f"\n[paridad] logits: max_abs_diff={mad:.4e}, cosine={cos:.6f}")
    print(f"[paridad] loss F.cross_entropy: oracle={loss_o.item():.6f} ours={loss_u.item():.6f} "
          f"abs_diff={abs(loss_o.item()-loss_u.item()):.4e}")
    assert cos > 0.9999, f"cosine logits {cos:.6f} <= 0.9999"
    assert mad < 5e-2, f"max_abs_diff logits {mad:.4e} >= 5e-2"

    # --- Liger vs F.cross_entropy (mismos pesos y datos) ---
    out2 = ours(batch, use_liger=True, return_logits=False)
    loss_liger = out2.loss
    print(f"[paridad] Liger FLCE vs F.cross_entropy: abs_diff={abs(loss_liger.item()-loss_u.item()):.4e}")
    assert abs(loss_liger.item() - loss_u.item()) < 1e-3

    # --- gradientes ---
    named = dict(ours.named_parameters())
    targets = [
        "embed_tokens.weight",
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.0.linear_attn.conv1d.weight",
        "layers.0.mlp.experts.gate_up_proj",
        "layers.0.mlp.gate.weight",
        "layers.1.ple.key_proj.weight",
        "layers.1.ple.ple_embedding.ngram_embedding.weight",
        "layers.3.self_attn.q_proj.weight",
        "layers.3.self_attn.o_proj.weight",
        # NOTA: indexer.index_qk_proj NO recibe gradiente: sus scores solo producen
        # indices enteros de seleccion (ruta no diferenciable), en el oráculo igual.
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "lm_head.weight",
    ]
    oracle_named = dict(oracle.named_parameters())

    # backward nuestro
    ours.zero_grad(set_to_none=True)
    out3 = ours(batch, use_liger=False, return_logits=True)
    loss_b = F.cross_entropy(
        out3.logits.reshape(-1, cfg.vocab_size).float(), labels.reshape(-1), ignore_index=-100
    )
    loss_b.backward()

    # backward oráculo
    oracle.zero_grad(set_to_none=True)
    lm_head.weight.grad = None
    logits_o2 = lm_head(oracle(input_ids=ids).last_hidden_state)
    loss_o2 = F.cross_entropy(
        logits_o2.reshape(-1, cfg.vocab_size).float(), labels.reshape(-1), ignore_index=-100
    )
    loss_o2.backward()

    for name in targets:
        if name == "lm_head.weight":
            g_ours, g_oracle = ours.lm_head.weight.grad, lm_head.weight.grad
        else:
            g_ours = named[name].grad
            g_oracle = oracle_named[name].grad
        assert g_ours is not None and g_oracle is not None, f"grad None en {name}"
        assert torch.isfinite(g_ours).all() and torch.isfinite(g_oracle).all(), f"grad no finito en {name}"
        c = _cos(g_ours, g_oracle)
        rel = (g_ours.float() - g_oracle.float()).norm() / (g_oracle.float().norm() + 1e-8)
        print(f"[paridad] grad {name}: cosine={c:.6f} rel_err={rel.item():.4e}")
        assert c > 0.999, f"cosine grad {name} = {c:.6f} <= 0.999"


def test_liger_vocab_248320_memory():
    """Liger FLCE con vocabulario real (248.320) y T=4096 en BF16 sin OOM."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = make_mini_text_config(vocab_size=None, num_experts=16)  # vocab real 248.320
    torch.manual_seed(0)
    ours = Qwen4TrainModel(cfg)
    ours.reset_parameters()
    ours.to(DEV).to(torch.bfloat16)
    ours.gradient_checkpointing = True
    ours.eval()

    T = 4096
    torch.manual_seed(1)
    # 4 documentos de 1024: la atención QSA exacta es O(T_d^2) POR DOCUMENTO, así que
    # empaquetar mantiene el pico de VRAM acotado (un doc de 4096 materializaría
    # una matriz de atención de 512 MiB y reventaría los 12 GB junto a los pesos).
    docs = [torch.randint(0, cfg.vocab_size, (1, 1024), device=DEV) for _ in range(4)]
    batch = pack_documents(docs, device=DEV)

    for p in ours.parameters():
        p.requires_grad_(True)

    out = ours(batch, use_liger=True, return_logits=False)
    out.loss.backward()
    torch.cuda.synchronize()

    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    print(f"\n[liger 248K] loss={out.loss.item():.6f}")
    print(f"[liger 248K] pico VRAM: alloc={peak_alloc:.0f} MiB, reserved={peak_reserved:.0f} MiB")
    assert torch.isfinite(out.loss)
    for p in ours.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    del ours, out
    torch.cuda.empty_cache()
