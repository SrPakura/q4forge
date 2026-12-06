"""Test 4 (Spec #2) — EL TEST DE ORO del Packing MULTIMODAL.

3 documentos heterogéneos empaquetados en un PackedBatch:

- doc_0: 1 imagen (grid [1, 8, 10] -> 20 tokens) + 13 de texto = 33 (no mult. de 4)
- doc_1: solo texto, 27 tokens (no mult. de 4)
- doc_2: 2 imágenes ([1, 12, 8] -> 24 tokens, [1, 6, 6] -> 9 tokens) + 10 texto = 43

Corrida A (cada doc por separado, loss ponderada por tokens válidos y
gradientes acumulados) vs Corrida B (un único PackedBatch): logits, loss y
TODOS los gradientes (incluyendo visual y merger) deben coincidir, con el
error concentrado en fronteras < 3x (chequeo anti-contaminación).
"""

import math

import pytest
import torch
import torch.nn.functional as F

from q4forge.config import make_mini_vlm_config
from q4forge.model import Qwen4TrainModel
from q4forge.packing import VLMDocument, VLMImage, pack_documents, synthetic_pixel_values

DEV = "cuda"
VOCAB = 8192


def _make_docs(cfg, vocab_hi):
    """Documentos heterogéneos con imágenes sintéticas deterministas.

    Seed 2024: sin gates del PLE degenerados (~0). El gate del PLE usa
    ``|x|.clamp_min(1e-6).sqrt()`` (matemática EXACTA del oráculo): con gates
    ~0, el ruido de redondeo de cuBLAS por forma de batch (runs de distinta
    longitud) se amplifica ~250x y contamina la comparación A/B con ruido que
    no es contaminación de packing (documentado en spec2_resultados.md).
    """
    img = cfg.image_token_id
    gen = torch.Generator(device="cpu").manual_seed(2024)

    def text(n):
        return torch.randint(0, vocab_hi, (1, n), generator=gen)

    pv_a = synthetic_pixel_values((1, 8, 10), generator=gen)
    pv_c1 = synthetic_pixel_values((1, 12, 8), generator=gen)
    pv_c2 = synthetic_pixel_values((1, 6, 6), generator=gen)

    doc0 = VLMDocument(
        input_ids=torch.cat([text(9), torch.full((1, 20), img), text(4)], dim=1),
        images=[VLMImage((1, 8, 10), pv_a)],
    )
    doc1 = text(27)
    doc2 = VLMDocument(
        input_ids=torch.cat([text(3), torch.full((1, 24), img), text(2), torch.full((1, 9), img), text(5)], dim=1),
        images=[VLMImage((1, 12, 8), pv_c1), VLMImage((1, 6, 6), pv_c2)],
    )
    return [doc0, doc1, doc2]


def _gold(dtype: torch.dtype, use_liger: bool, logits_tol, logits_cos_tol, loss_tol,
          grad_mode, grad_cos_tol, grad_rel_tol=0.0, grad_scaled_tol=0.0):
    cfg = make_mini_vlm_config(vocab_size=VOCAB, num_experts=16, vision_depth=4)
    torch.manual_seed(0)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    model.to(DEV).to(dtype)
    model.eval()
    model.qsa_backend = "eager"  # packing: aislamiento, no kernel
    model.visual.vision_mode = "trainable_vit"  # gradientes también del ViT

    vocab_hi = VOCAB - 8
    docs = _make_docs(cfg, vocab_hi)

    def doc_len(d):
        ids = d.input_ids if isinstance(d, VLMDocument) else d
        return ids.shape[-1] if isinstance(ids, torch.Tensor) else ids.numel()

    lens = [doc_len(d) for d in docs]
    assert [L % 4 for L in lens] == [1, 3, 3], f"longitudes no múltiplo de 4: {lens}"
    total_valid = sum(L - 1 for L in lens)

    tag = f"[gold-vlm {str(dtype).replace('torch.', '')}]"

    # ---------------- Corrida A: documentos por separado ----------------
    model.zero_grad(set_to_none=True)
    logits_a, loss_a, counts = [], 0.0, 0
    for d in docs:
        b = pack_documents([d], device=DEV, image_token_id=cfg.image_token_id)
        out = model(b, use_liger=use_liger, return_logits=True)
        n = int(b.labels.ne(-100).sum())
        (out.loss * (n / total_valid)).backward()
        logits_a.append(out.logits.detach())
        loss_a += out.loss.item() * n
        counts += n
    loss_a = loss_a / counts
    grads_a = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}

    # ---------------- Corrida B: empaquetado ----------------
    model.zero_grad(set_to_none=True)
    batch = pack_documents(docs, device=DEV, image_token_id=cfg.image_token_id)
    assert batch.total_len == sum(lens)
    assert batch.position_ids.shape[0] == 3, "el pack multimodal lleva MRoPE [3, 1, T]"
    out_b = model(batch, use_liger=use_liger, return_logits=True)
    out_b.loss.backward()
    loss_b = out_b.loss.item()
    grads_b = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}

    # ---------------- logits por documento + fronteras ----------------
    boundary, interior = [], []
    s = 0
    for i, (d, la) in enumerate(zip(docs, logits_a)):
        L = lens[i]
        lb = out_b.logits[:, s : s + L].detach()
        diff = (la.float() - lb.float()).abs()
        mad = diff.max().item()
        cos = F.cosine_similarity(la.float().flatten().unsqueeze(0), lb.float().flatten().unsqueeze(0)).item()
        boundary.append(diff[:, :8].mean().item())
        interior.append(diff[:, 8:].mean().item())
        print(f"{tag} doc{i} (L={L}): logits max_abs_diff={mad:.4e}, cosine={cos:.6f}")
        assert mad < logits_tol, f"logits doc{i}: max_abs_diff {mad:.4e} >= {logits_tol}"
        assert cos > logits_cos_tol, f"logits doc{i}: cosine {cos:.6f} <= {logits_cos_tol}"
        s += L

    b_mean = sum(boundary) / len(boundary)
    i_mean = sum(interior) / len(interior)
    ratio = b_mean / max(i_mean, 1e-12)
    print(f"{tag} error medio en fronteras (primeros 8 toks): {b_mean:.4e} | interior: {i_mean:.4e} | ratio {ratio:.2f}x")
    assert b_mean < 3 * max(i_mean, 1e-12), "error concentrado en fronteras: posible contaminación"

    dl = abs(loss_a - loss_b)
    print(f"{tag} loss: separada={loss_a:.6f} empaquetada={loss_b:.6f} abs_diff={dl:.4e}")
    assert dl < loss_tol, f"loss abs_diff {dl:.4e} >= {loss_tol}"

    # ---------------- gradientes ----------------
    per_param = []
    dot = na2 = nb2 = 0.0
    gmax = 0.0
    for k, ga in grads_a.items():
        gb = grads_b[k]
        assert torch.isfinite(ga).all() and torch.isfinite(gb).all(), f"grad no finito: {k}"
        a, b = ga.float(), gb.float()
        na, nb = a.norm().item(), b.norm().item()
        if na < 1e-12 and nb < 1e-12:
            continue
        dot += (a * b).sum().item()
        na2 += na * na
        nb2 += nb * nb
        gmax = max(gmax, na)
        c = F.cosine_similarity(a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item()
        rel = ((a - b).norm() / (na + 1e-8)).item()
        per_param.append((c, rel, (a - b).norm().item(), k))
    global_cos = dot / (math.sqrt(na2) * math.sqrt(nb2) + 1e-12)
    per_param.sort()
    for c, rel, adiff, k in per_param[:3]:
        print(f"{tag} peor grad: {k}: cosine={c:.6f} rel_err={rel:.4e} |ga-gb|={adiff:.3e}")
    print(f"{tag} cosine GLOBAL de todos los gradientes: {global_cos:.6f} | gmax={gmax:.3f}")

    if grad_mode == "strict":
        assert per_param[0][0] > grad_cos_tol, f"peor cosine {per_param[0][3]} = {per_param[0][0]:.6f}"
        assert max(p[1] for p in per_param) < grad_rel_tol, "rel_err de gradiente excedido"
    else:
        worst = max(p[2] for p in per_param) / gmax
        print(f"{tag} peor |ga-gb|/gmax = {worst:.3e}")
        assert worst < grad_scaled_tol, f"peor |ga-gb|/gmax = {worst:.3e} >= {grad_scaled_tol}"
        assert global_cos > grad_cos_tol, f"cosine global de gradientes {global_cos:.6f} <= {grad_cos_tol}"

    del model
    torch.cuda.empty_cache()


def test_vlm_packing_gold_bf16():
    _gold(torch.bfloat16, use_liger=True, logits_tol=5e-1, logits_cos_tol=0.999,
          loss_tol=5e-3, grad_mode="scaled", grad_cos_tol=0.99, grad_scaled_tol=8e-2)


def test_vlm_packing_gold_fp32_diagnostic():
    _gold(torch.float32, use_liger=True, logits_tol=1e-2, logits_cos_tol=0.9999,
          loss_tol=5e-4, grad_mode="strict", grad_cos_tol=0.9999, grad_rel_tol=1e-2)
