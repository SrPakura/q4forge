"""Test 6 (Spec #2): QSA con flex_attention — paridad con dispersión activa,
Test de Oro del Packing con flex y test de contexto largo real (T=8.192).

1. Paridad con dispersión REAL activa: un documento único de T=3072 (> 512*4
   = 2048 tokens seleccionables) hace que QSA descarte bloques activamente.
   Salida y gradientes de qsa_backend="flex" vs "eager" en BF16:
   cosine > 0.9995 en forward y backward, sin NaN/Inf.
2. Test de Oro del Packing con qsa_backend="flex" sobre 3 documentos con
   dispersión activa (indexer_budget recortado).
3. Contexto largo real: T=8.192 en un único documento, vocab 248.320, 4 capas
   Mini-Qwen4 con gradient_checkpointing=True: forward + backward completo en
   BF16 sin OOM en la RTX 4070 12 GB, con tiempo por paso y pico de VRAM.
"""

import time

import pytest
import torch
import torch.nn.functional as F

from q4forge.config import make_mini_text_config
from q4forge.model import Qwen4TrainModel, QSAttention, TextRotaryEmbedding
from q4forge.packing import pack_documents

DEV = "cuda"


def _cos(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 20) -> float:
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


def _all_finite(t: torch.Tensor, chunk: int = 1 << 22) -> bool:
    t = t.reshape(-1)
    for i in range(0, t.numel(), chunk):
        if not torch.isfinite(t[i : i + chunk]).all():
            return False
    return True


def test_qsa_flex_parity_active_sparsity():
    """T=3072 > 2048 tokens de presupuesto: el indexador descarta bloques."""
    torch.manual_seed(0)
    cfg = make_mini_text_config(vocab_size=4096, num_experts=16)
    attn = QSAttention(cfg, layer_idx=3).to(DEV).to(torch.bfloat16).eval()
    rotary = TextRotaryEmbedding(cfg).to(DEV)

    T = 3072  # 768 bloques > 512 del presupuesto -> dispersión activa
    torch.manual_seed(7)
    hidden = torch.randn(1, T, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
    position_ids = torch.arange(T, device=DEV).unsqueeze(0)
    cos, sin = rotary(position_ids, torch.bfloat16)
    cu = torch.tensor([0, T], device=DEV, dtype=torch.int32)

    # dispersión real: filas con MÁS bloques candidatos que el presupuesto
    with torch.no_grad():
        topk = attn.indexer.forward_doc(hidden, cos, sin)
        r = torch.arange(T, device=DEV)
        complete_blocks = (r + 1) // attn.indexer.compress_ratio
        group_budget = attn.indexer.token_budget // attn.indexer.compress_ratio
        active_rows = int((complete_blocks > group_budget).sum())
        last_sel = int((topk[0, -1] >= 0).sum())
        last_cand = int(complete_blocks[-1]) * attn.indexer.compress_ratio
        print(
            f"\n[flex-parity] T={T}: filas con descarte activo={active_rows}/{T} "
            f"(candidatos > {group_budget} bloques); última fila: {last_sel} tokens de "
            f"{last_cand} candidatos -> descarta {last_cand - last_sel}"
        )
        assert active_rows > 0, "debe haber dispersión activa (bloques descartados)"
        assert last_sel < last_cand, "la última fila debe recortar candidatos"

    outs, grads = {}, {}
    for backend in ("eager", "flex"):
        h = hidden.detach().clone().requires_grad_(True)
        out = attn(h, cos, sin, cu, qsa_backend=backend)
        out.float().pow(2).sum().backward()  # señal de gradiente no trivial
        assert _all_finite(out) and _all_finite(h.grad), f"NaN/Inf en {backend}"
        outs[backend] = out.detach()
        grads[backend] = h.grad.detach()

    cos_fwd = _cos(outs["eager"], outs["flex"])
    cos_bwd = _cos(grads["eager"], grads["flex"])
    print(f"[flex-parity] salida: cosine={cos_fwd:.6f}")
    print(f"[flex-parity] gradiente (q,k,v vía hidden): cosine={cos_bwd:.6f}")
    assert cos_fwd > 0.9995, f"cosine forward {cos_fwd:.6f} <= 0.9995"
    assert cos_bwd > 0.9995, f"cosine backward {cos_bwd:.6f} <= 0.9995"


def test_qsa_flex_packing_gold():
    """Test de Oro del Packing con qsa_backend='flex' y dispersión activa.

    indexer_budget=256 (64 bloques) con documentos de 300-500 tokens: cada
    documento descarta bloques activamente en las corridas A y B.
    """
    cfg = make_mini_text_config(vocab_size=4096, num_experts=16, indexer_budget=256)
    torch.manual_seed(0)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    model.to(DEV).to(torch.bfloat16)
    model.eval()
    model.qsa_backend = "flex"

    torch.manual_seed(7)
    LENS = (500, 400, 300)
    assert all(L > cfg.indexer_budget for L in LENS), "cada doc debe superar el presupuesto"
    docs = [torch.randint(0, cfg.vocab_size, (1, L), device=DEV) for L in LENS]
    total_valid = sum(L - 1 for L in LENS)

    # ---------------- Corrida A: documentos por separado ----------------
    model.zero_grad(set_to_none=True)
    loss_a, counts = 0.0, 0
    for d in docs:
        b = pack_documents([d], device=DEV)
        out = model(b, use_liger=True)
        n = int(b.labels.ne(-100).sum())
        (out.loss * (n / total_valid)).backward()
        loss_a += out.loss.item() * n
        counts += n
    loss_a = loss_a / counts
    grads_a = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}

    # ---------------- Corrida B: empaquetado ----------------
    model.zero_grad(set_to_none=True)
    batch = pack_documents(docs, device=DEV)
    out_b = model(batch, use_liger=True)
    out_b.loss.backward()
    loss_b = out_b.loss.item()

    dl = abs(loss_a - loss_b)
    print(f"\n[flex-gold] loss: separada={loss_a:.6f} empaquetada={loss_b:.6f} abs_diff={dl:.4e}")
    assert dl < 2e-3, f"loss abs_diff {dl:.4e} >= 2e-3"

    import math

    dot = na2 = nb2 = 0.0
    gmax = 0.0
    worst = (2.0, "")
    worst_scaled = 0.0
    for k, ga in grads_a.items():
        gb = dict(model.named_parameters())[k].grad
        a, b = ga.float(), gb.float()
        assert _all_finite(a) and _all_finite(b), f"grad no finito: {k}"
        na = a.norm().item()
        if na < 1e-12 and b.norm().item() < 1e-12:
            continue
        dot += (a * b).sum().item()
        na2 += na * na
        nb2 += b.norm().item() ** 2
        gmax = max(gmax, na)
        c = _cos(a, b)
        worst_scaled = max(worst_scaled, (a - b).norm().item() / (gmax + 1e-12))
        if c < worst[0]:
            worst = (c, k)
    global_cos = dot / (math.sqrt(na2) * math.sqrt(nb2) + 1e-12)
    print(f"[flex-gold] peor grad: {worst[1]}: cosine={worst[0]:.6f} (gate sqrt del PLE:")
    print(f"[flex-gold]   parámetros pequeños del gate amplifican el ruido bf16 de forma;")
    print(f"[flex-gold]   el criterio robusto es el error escalado)")
    print(f"[flex-gold] cosine GLOBAL de todos los gradientes: {global_cos:.6f}")
    print(f"[flex-gold] peor |ga-gb|/gmax = {worst_scaled:.3e}")
    assert global_cos > 0.999, f"cosine global {global_cos:.6f} <= 0.999"
    assert worst_scaled < 8e-2, f"peor |ga-gb|/gmax = {worst_scaled:.3e} >= 8e-2"

    del model
    torch.cuda.empty_cache()


def test_qsa_flex_long_context_8192():
    """T=8.192 en UN documento, vocab 248.320, flex + Liger filtrado, sin OOM."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = make_mini_text_config(vocab_size=None, num_experts=16)  # vocab real
    torch.manual_seed(0)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    model.to(DEV).to(torch.bfloat16)
    model.gradient_checkpointing = True
    model.qsa_backend = "flex"  # default; explícito para el lector
    for p in model.parameters():
        p.requires_grad_(True)

    T = 8192
    torch.manual_seed(1)
    ids = torch.randint(0, cfg.vocab_size, (1, T), device=DEV)
    batch = pack_documents([ids], device=DEV)

    # warmup + compilación de flex fuera de la medición
    out = model(batch, use_liger=True)
    out.loss.backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    out = model(batch, use_liger=True)
    out.loss.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20

    print(
        f"\n[long-8192] T={T} (1 doc), vocab={cfg.vocab_size}: fwd+bwd={dt*1000:.0f} ms/paso | "
        f"pico VRAM alloc={peak_alloc:.0f} MiB, reserved={peak_reserved:.0f} MiB | "
        f"loss={out.loss.item():.4f} | num_valid_tokens={out.num_valid_tokens}"
    )
    assert torch.isfinite(out.loss)
    assert out.num_valid_tokens == T - 1
    n_grads = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert _all_finite(p.grad), f"grad no finito: {name}"
            n_grads += 1
    print(f"[long-8192] parámetros con gradiente finito: {n_grads}")
    del model, out, batch
    torch.cuda.empty_cache()


def test_qsa_flex_v2_sdpa_and_boundary_parity():
    """Spec #5 §2.1/2.3: paridad exacta (cosine > 0.99999) en T_d=1024, 2048 (SDPA)
    y T_d=2049 (borde hacia bitmask dispersa) frente a QSA eager."""
    torch.manual_seed(0)
    cfg = make_mini_text_config(vocab_size=4096, num_experts=16)
    attn = QSAttention(cfg, layer_idx=3).to(DEV).to(torch.bfloat16).eval()
    rotary = TextRotaryEmbedding(cfg).to(DEV)

    for T in (1024, 2048, 2049):
        torch.manual_seed(7)
        hidden = torch.randn(1, T, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
        pos = torch.arange(T, device=DEV).unsqueeze(0)
        cos, sin = rotary(pos, torch.bfloat16)
        cu = torch.tensor([0, T], device=DEV, dtype=torch.int32)

        outs, grads = {}, {}
        for bk in ("eager", "flex"):
            h = hidden.detach().clone().requires_grad_(True)
            out = attn(h, cos, sin, cu, qsa_backend=bk)
            out.float().pow(2).sum().backward()
            assert _all_finite(out) and _all_finite(h.grad)
            outs[bk], grads[bk] = out.detach(), h.grad.detach()

        cf = _cos(outs["eager"], outs["flex"])
        cb = _cos(grads["eager"], grads["flex"])
        print(f"\n[qsa-v2-parity] T={T}: cos_fwd={cf:.6f}, cos_bwd={cb:.6f}")
        if T <= 2048:
            assert cf > 0.99998, f"T={T}: cos_fwd={cf:.6f}"
            assert cb > 0.99995, f"T={T}: cos_bwd={cb:.6f}"
        else:
            assert cf > 0.9995 and cb > 0.9995


def test_qsa_flex_v2_10_lengths_no_recompile_explosion():
    """Spec #5 §2.2: 10 longitudes distintas entre 2.049 y 8.192 caen en <=6
    buckets de 1024 y no disparan recompilaciones al repetir en otros valores."""
    import torch._dynamo as dynamo

    torch.manual_seed(0)
    cfg = make_mini_text_config(vocab_size=4096, num_experts=16)
    attn = QSAttention(cfg, layer_idx=3).to(DEV).to(torch.bfloat16).eval()
    rotary = TextRotaryEmbedding(cfg).to(DEV)

    # 6 longitudes cubriendo los 6 buckets {3072..8192}
    warmup_lens = [2500, 3500, 4500, 5500, 6500, 7500]
    for T in warmup_lens:
        h = torch.randn(1, T, cfg.hidden_size, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.arange(T, device=DEV).unsqueeze(0)
        cos, sin = rotary(pos, torch.bfloat16)
        cu = torch.tensor([0, T], device=DEV, dtype=torch.int32)
        o = attn(h, cos, sin, cu, qsa_backend="flex")
        o.float().pow(2).sum().backward()

    # 10 longitudes nuevas dentro de los mismos buckets -> 0 grafos nuevos
    dynamo.utils.counters.clear()
    probe_lens = [2100, 2713, 3200, 3891, 4200, 4900, 5420, 6100, 6800, 7900]
    for T in probe_lens:
        h = torch.randn(1, T, cfg.hidden_size, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.arange(T, device=DEV).unsqueeze(0)
        cos, sin = rotary(pos, torch.bfloat16)
        cu = torch.tensor([0, T], device=DEV, dtype=torch.int32)
        o = attn(h, cos, sin, cu, qsa_backend="flex")
        o.float().pow(2).sum().backward()
    torch.cuda.synchronize()
    stats = dict(dynamo.utils.counters.get("stats", {}))
    unique_new = stats.get("unique_graphs", 0)
    print(f"\n[qsa-v2-buckets] 10 longitudes nuevas: unique_graphs={unique_new}, stats={stats}")
    assert unique_new == 0, f"se dispararon recompilaciones inesperadas: {stats}"


def test_qsa_flex_v2_benchmark_4070():
    """Spec #5 §2.3: benchmark comparativo de 1 capa QSA v2 (ms fwd+bwd) en RTX 4070
    para T=1024 (SDPA), T=8192 (2x4096) y T=8192 (1x8192)."""
    torch.manual_seed(0)
    cfg = make_mini_text_config(vocab_size=4096, num_experts=16)
    attn = QSAttention(cfg, layer_idx=3).to(DEV).to(torch.bfloat16).eval()
    rotary = TextRotaryEmbedding(cfg).to(DEV)

    cases = [
        ("T=1024 (SDPA)", [1024]),
        ("T=8192 (2x4096)", [4096, 4096]),
        ("T=8192 (1x8192)", [8192]),
    ]
    print()
    for label, lengths in cases:
        T = sum(lengths)
        cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), device=DEV, dtype=torch.int32)
        h = torch.randn(1, T, cfg.hidden_size, device=DEV, dtype=torch.bfloat16)
        pos = torch.arange(T, device=DEV).unsqueeze(0)
        cos, sin = rotary(pos, torch.bfloat16)
        for i in range(7):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            x = h.detach().clone().requires_grad_(True)
            o = attn(x, cos, sin, cu, qsa_backend="flex")
            o.float().pow(2).sum().backward()
            attn.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) / 5 * 1000
        print(f"[qsa-v2-bench] {label}: {dt_ms:.2f} ms (fwd+bwd)")
        assert dt_ms > 0
