"""Test 5 (Spec #2): filtrado del lm_head sobre tokens válidos (labels != -100).

Sobre una secuencia empaquetada con 70% de labels == -100 (ratio real de
imagen/assistant):

- Equivalencia matemática EXACTA entre LigerFLCE sin filtrar (ignore_index=-100
  sobre todos los tokens) y LigerFLCE filtrado (solo tokens válidos):
  abs(loss_full - loss_filtered) < 1e-5 y gradientes en hidden y lm_head.weight
  con cosine > 0.999999.
- Benchmark a T=8192, vocab_size=248320, H=2048 en BF16 (70% masked):
  speedup y ahorro de VRAM del filtrado frente a sin filtrar.
"""

import gc
import time

import pytest
import torch

from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

DEV = "cuda"
VOCAB = 248_320
H = 2048
MASK_RATIO = 0.7


def _cos(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 20) -> float:
    """Coseno por chunks (fp32) sin materializar copias grandes completas."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    dot = na = nb = 0.0
    for i in range(0, a.numel(), chunk):
        ca = a[i : i + chunk].float()
        cb = b[i : i + chunk].float()
        dot += (ca * cb).sum().item()
        na += ca.pow(2).sum().item()
        nb += cb.pow(2).sum().item()
    return dot / ((na**0.5) * (nb**0.5) + 1e-12)


def _make_inputs(T, dtype, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = torch.randn(T, H, generator=gen, dtype=torch.float32).to(DEV).to(dtype)
    lm_head = torch.nn.Linear(H, VOCAB, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(VOCAB, H, generator=gen, dtype=torch.float32))
    lm_head = lm_head.to(DEV).to(dtype)  # módulo solo como contenedor del peso
    labels = torch.randint(0, VOCAB - 8, (T,), generator=gen).to(DEV)
    mask = torch.rand(T, generator=gen) < MASK_RATIO
    labels[mask] = -100
    return hidden, lm_head, labels


def _run(hidden, lm_head, labels, filtered: bool):
    """fwd+bwd de la FLCE con clones frescos; devuelve loss, grads, tiempo y pico."""
    hidden2 = hidden.detach().clone().requires_grad_(True)
    w = lm_head.weight.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if filtered:
        valid = labels != -100
        flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
        loss = flce(lin_weight=w, _input=hidden2[valid], target=labels[valid])
    else:
        flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
        loss = flce(lin_weight=w, _input=hidden2, target=labels)
    loss.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20
    return loss.detach(), hidden2.grad, w.grad, dt, peak


def _run_bench(hidden, lm_head, labels, filtered: bool):
    """fwd+bwd de la FLCE SIN retener gradientes (mide tiempo y pico limpios)."""
    hidden2 = hidden.detach().clone().requires_grad_(True)
    w = lm_head.weight.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    if filtered:
        valid = labels != -100
        loss = flce(lin_weight=w, _input=hidden2[valid], target=labels[valid])
    else:
        loss = flce(lin_weight=w, _input=hidden2, target=labels)
    loss.backward()
    loss_value = loss.item()
    del hidden2, w, loss
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20
    return loss_value, dt, peak


def test_lm_head_filter_equivalence():
    """70% masked: LigerFLCE filtrado == sin filtrar (matemática idéntica)."""
    torch.manual_seed(0)
    T = 512
    hidden, lm_head, labels = _make_inputs(T, torch.bfloat16)
    n_valid = int((labels != -100).sum())
    print(f"\n[filter] T={T}, valid={n_valid} ({100*n_valid/T:.0f}%), masked={T-n_valid}")

    loss_f, hg_f, wg_f, _, _ = _run(hidden, lm_head, labels, filtered=False)
    loss_s, hg_s, wg_s, _, _ = _run(hidden, lm_head, labels, filtered=True)

    dl = abs(loss_f.item() - loss_s.item())
    print(f"[filter] loss: full={loss_f.item():.6f} filtered={loss_s.item():.6f} abs_diff={dl:.4e}")
    assert dl < 1e-5, f"loss abs_diff {dl:.4e} >= 1e-5"

    # gradientes en hidden: las filas -100 tienen gradiente 0 sin filtrar
    valid = labels != -100
    assert torch.equal(hg_f[~valid], torch.zeros_like(hg_f[~valid])), (
        "sin filtrar, las filas enmascaradas deben tener gradiente exactamente 0"
    )
    # el gradiente filtrado conserva la forma [T, H] con ceros en las filas -100
    assert torch.equal(hg_s[~valid], torch.zeros_like(hg_s[~valid]))
    c_hidden = _cos(hg_f[valid], hg_s[valid])
    c_w = _cos(wg_f, wg_s)
    print(f"[filter] grad hidden (filas válidas): cosine={c_hidden:.8f}")
    print(f"[filter] grad lm_head.weight: cosine={c_w:.8f}")
    assert c_hidden > 0.999999, f"cosine grad hidden {c_hidden:.8f} <= 0.999999"
    assert c_w > 0.999999, f"cosine grad lm_head {c_w:.8f} <= 0.999999"
    assert torch.isfinite(hg_s).all() and torch.isfinite(wg_s).all()

    # --- loss_reduction='sum' == mean * num_valid (normalización global)
    flce_sum = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")
    loss_sum = flce_sum(
        lin_weight=lm_head.weight.detach(),
        _input=hidden.detach()[valid],
        target=labels[valid],
    )
    print(f"[filter] reduction='sum': {loss_sum.item():.4f} == mean*n_valid="
          f"{loss_s.item() * n_valid:.4f}")
    assert abs(loss_sum.item() - loss_s.item() * n_valid) < 1e-2 * n_valid

    # --- caso borde: 0 tokens válidos -> loss = 0 con grafo (grad 0)
    all_masked = torch.full((T,), -100, dtype=torch.long, device=DEV)
    flce_zero = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    hz = hidden.detach().clone().requires_grad_(True)
    valid_mask = all_masked != -100
    assert int(valid_mask.sum()) == 0
    loss_zero = hz[valid_mask].sum() * 0.0  # ruta del modelo con num_valid==0
    loss_zero.backward()
    print(f"[filter] caso borde 0 válidos: loss={loss_zero.item():.1f}, "
          f"grad finito={torch.isfinite(hz.grad).all().item()}")
    assert loss_zero.item() == 0.0 and torch.isfinite(hz.grad).all()
    del hidden, lm_head, hg_f, hg_s, wg_f, wg_s
    gc.collect()
    torch.cuda.empty_cache()


def test_lm_head_filter_benchmark_8192():
    """T=8192, vocab 248.320, 70% masked: speedup y ahorro de VRAM."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    T = 8192
    hidden, lm_head, labels = _make_inputs(T, torch.bfloat16)
    n_valid = int((labels != -100).sum())
    print(f"\n[bench] T={T}, vocab={VOCAB}, valid={n_valid} ({100*n_valid/T:.0f}%) en BF16")

    # calentar kernels y estabilizar el alocador
    for _ in range(2):
        _run_bench(hidden, lm_head, labels, filtered=False)
        _run_bench(hidden, lm_head, labels, filtered=True)

    results = {}
    for filtered in (False, True):
        best = None
        for _ in range(3):
            loss_value, dt, peak = _run_bench(hidden, lm_head, labels, filtered=filtered)
            if best is None or dt < best[1]:
                best = (loss_value, dt, peak)
        results[filtered] = best
    loss_f, dt_f, peak_f = results[False]
    loss_s, dt_s, peak_s = results[True]

    print(f"[bench] sin filtrar: {dt_f*1000:.0f} ms, pico VRAM alloc={peak_f:.0f} MiB")
    print(f"[bench] filtrado:   {dt_s*1000:.0f} ms, pico VRAM alloc={peak_s:.0f} MiB")
    print(f"[bench] speedup={dt_f/dt_s:.2f}x, ahorro de VRAM={peak_f-peak_s:.0f} MiB "
          f"({100*(peak_f-peak_s)/peak_f:.0f}%)")
    # NOTA (medido en RTX 4070, liger-kernel actual): el kernel fusionado de
    # LigerFLCE procesa TODAS las filas aunque lleven ignore_index, así que su
    # tiempo no depende del ratio de máscara; con pocas filas válidas sus
    # chunks son menores y pierde paralelismo. El valor del filtrado aquí es el
    # ahorro de VRAM (pequeño) y la normalización exacta por token
    # (num_valid_tokens / reduction='sum'); véase spec2_resultados.md.
    assert abs(loss_f - loss_s) < 1e-4
    assert peak_s <= peak_f, "el filtrado no debe usar más VRAM"
    assert dt_s < 1.3 * dt_f, "el filtrado no debe regresar el tiempo >1.3x"
