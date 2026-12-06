"""Test 2 — EL TEST DE ORO del Sequence Packing.

Corrida A: cada documento por separado (batch=1) -> loss ponderada + gradientes
           acumulados (con peso n_d/N, correspondientes a la media global).
Corrida B: [doc_0 || doc_1 || doc_2] empaquetado en UNA secuencia -> 1 fwd+bwd.

Los documentos tienen longitudes NO múltiplos de 4 (37, 73, 55) para pillar
cualquier bug de alineación de los bloques de compresión QSA y de las conv1d.

NOTA sobre tolerancias: Run A ejecuta 3 GEMMs pequeños y Run B uno grande; cuBLAS
elige distintos algoritmos/órdenes de acumulación según la forma, así que existe
un suelo de ruido de redondeo INTRÍNSECO (rel ~3e-5 en fp32; ~1.5e-2 en bf16 en
logits, ~3e-2 en gradientes escalados) que ninguna implementación puede evitar
(el propio oráculo lo tendría). Por eso el test combina:
  1. cosine de logits (global, sensible a contaminación real),
  2. max_abs acotado al suelo de ruido medido,
  3. un chequeo ANTI-CONTAMINACIÓN: el error NO puede concentrarse en las
     fronteras de documento (donde un bug de packing dejaría su huella),
  4. en fp32 (diagnóstico): paridad prácticamente exacta (cosine 1.000000).
"""

import math

import pytest
import torch
import torch.nn.functional as F

from q4forge.config import make_mini_text_config
from q4forge.model import Qwen4TrainModel
from q4forge.packing import pack_documents

DEV = "cuda"
LENS = (37, 73, 55)


def _gold(dtype: torch.dtype, use_liger: bool, logits_tol: float, logits_cos_tol: float,
          loss_tol: float, grad_mode: str, grad_cos_tol: float,
          grad_rel_tol: float = 0.0, grad_scaled_tol: float = 0.0):
    cfg = make_mini_text_config(vocab_size=4096, num_experts=16)
    torch.manual_seed(0)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    model.to(DEV).to(dtype)
    model.eval()

    torch.manual_seed(7)
    docs = [torch.randint(0, cfg.vocab_size, (1, L), device=DEV) for L in LENS]
    total_valid = sum(L - 1 for L in LENS)

    # ---------------- Corrida A: documentos por separado ----------------
    # El backward se hace sobre la loss PONDERADA (n_d/N)*loss_d para que los
    # gradientes acumulados correspondan a la media global (igual que Run B).
    model.zero_grad(set_to_none=True)
    logits_a, loss_a, counts = [], 0.0, 0
    for d in docs:
        b = pack_documents([d], device=DEV)
        out = model(b, use_liger=use_liger, return_logits=True)
        n = int(b.labels.ne(-100).sum())
        (out.loss * (n / total_valid)).backward()  # gradientes acumulados
        logits_a.append(out.logits.detach())
        loss_a += out.loss.item() * n
        counts += n
    loss_a = loss_a / counts
    grads_a = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}

    # ---------------- Corrida B: empaquetado ----------------
    model.zero_grad(set_to_none=True)
    batch = pack_documents(docs, device=DEV)
    assert batch.total_len == 165
    out_b = model(batch, use_liger=use_liger, return_logits=True)
    out_b.loss.backward()
    loss_b = out_b.loss.item()
    grads_b = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}

    # ---------------- Comparaciones ----------------
    tag = f"[{str(dtype).replace('torch.', '')}]"
    boundary, interior = [], []
    s = 0
    for i, (d, la) in enumerate(zip(docs, logits_a)):
        L = d.shape[1]
        lb = out_b.logits[:, s : s + L].detach()
        diff = (la.float() - lb.float()).abs()
        mad = diff.max().item()
        cos = F.cosine_similarity(la.float().flatten().unsqueeze(0),
                                  lb.float().flatten().unsqueeze(0)).item()
        # chequeo anti-contaminación: los primeros 8 tokens de cada doc (donde un
        # bug de conv/n-grama/bloques QSA cruzando fronteras dejaría su huella)
        boundary.append(diff[:, :8].mean().item())
        interior.append(diff[:, 8:].mean().item())
        print(f"{tag} doc{i} (L={L}): logits max_abs_diff={mad:.4e}, cosine={cos:.6f}")
        assert mad < logits_tol, f"logits doc{i}: max_abs_diff {mad:.4e} >= {logits_tol}"
        assert cos > logits_cos_tol, f"logits doc{i}: cosine {cos:.6f} <= {logits_cos_tol}"
        s += L

    b_mean = sum(boundary) / len(boundary)
    i_mean = sum(interior) / len(interior)
    print(f"{tag} error medio en fronteras (primeros 8 toks): {b_mean:.4e} | interior: {i_mean:.4e}"
          f" | ratio {b_mean / max(i_mean, 1e-12):.2f}x")
    # Un bug de packing concentraría el error en las fronteras; el ruido de cuBLAS
    # se distribuye uniformemente. Toleramos hasta 3x de asimetría estadística.
    assert b_mean < 3 * max(i_mean, 1e-12), (
        f"error concentrado en fronteras ({b_mean:.4e} vs {i_mean:.4e}): posible contaminación de packing"
    )

    dl = abs(loss_a - loss_b)
    print(f"{tag} loss: separada={loss_a:.6f} empaquetada={loss_b:.6f} abs_diff={dl:.4e}")
    assert dl < loss_tol, f"loss abs_diff {dl:.4e} >= {loss_tol}"

    # ---------------- Gradientes ----------------
    # fp32 (strict): cosine y rel_err exigentes por parámetro.
    # bf16 (scaled): el redondeo bf16 domina los gradientes pequeños con
    #   cancelación (cosine engañoso); el criterio robusto es el error ABSOLUTO
    #   escalado por la norma del mayor gradiente + cosine global.
    per_param = []
    dot = na2 = nb2 = 0.0
    gmax = 0.0
    for k, ga in grads_a.items():
        gb = grads_b[k]
        assert torch.isfinite(ga).all() and torch.isfinite(gb).all(), f"grad no finito: {k}"
        a, b = ga.float(), gb.float()
        na, nb = a.norm().item(), b.norm().item()
        if na < 1e-12 and nb < 1e-12:
            continue  # gradiente exactamente cero en ambas corridas (norm_conv con conv1d init a 0)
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
        # Una contaminación real de packing produciría diffs comparables a gmax,
        # no 3e-2*gmax (el suelo medido).
        worst = max(p[2] for p in per_param) / gmax
        print(f"{tag} peor |ga-gb|/gmax = {worst:.3e}")
        assert worst < grad_scaled_tol, f"peor |ga-gb|/gmax = {worst:.3e} >= {grad_scaled_tol}"
        assert global_cos > grad_cos_tol, f"cosine global de gradientes {global_cos:.6f} <= {grad_cos_tol}"


def test_packing_gold_bf16():
    # Suelo de ruido bf16 medido: los GEMMs de cuBLAS acumulan en distinto orden
    # para formas de batch distintas (3 GEMMs pequeños vs 1 grande), dejando los
    # logits en cosine ~0.9997 (rel ~1.5e-2) y gradientes con |ga-gb|/gmax ~3e-2
    # SIN ningún bug de packing. El diagnóstico fp32 (cosine 1.000000, rel 8e-4)
    # demuestra que no hay error sistemático; aquí vigilan el chequeo de fronteras
    # y el criterio escalado de gradientes.
    _gold(torch.bfloat16, use_liger=True, logits_tol=5e-1, logits_cos_tol=0.999,
          loss_tol=5e-3, grad_mode="scaled", grad_cos_tol=0.99, grad_scaled_tol=8e-2)


def test_packing_gold_fp32_diagnostic():
    _gold(torch.float32, use_liger=True, logits_tol=1e-2, logits_cos_tol=0.9999,
          loss_tol=5e-4, grad_mode="strict", grad_cos_tol=0.9999, grad_rel_tol=1e-2)
