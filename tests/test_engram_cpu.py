"""Test Spec #3 (Parte 2): Engram INT8 en RAM CPU con prefetch asíncrono.

- Paridad de ``Int8CpuEngramTable`` + ``EngramPrefetcher`` frente al PLE BF16
  original de Mini-Qwen4 en una secuencia empaquetada de 3 documentos
  (cosine > 0.999 en embeddings y en la salida de ``layers.1.ple``),
  manteniendo el aislamiento EXACTO de fronteras de documento: el embedding
  de cada doc en el pack es IDENTICO al de ese doc procesado solo.
- Stress de 50 pasos consecutivos con ``prefetch_async_thread``: 0 fugas de
  RAM/VRAM y tiempos de lookup CPU + H2D para T = 8192 y T = 16384.
"""

import time

import pytest
import torch

from q4forge.config import make_mini_text_config
from q4forge.engram_cpu import Int8CpuEngramTable, convert_engram_to_cpu_int8
from q4forge.model import Qwen4TrainModel
from q4forge.packing import pack_documents

DEV = "cuda"


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _rss_mib() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 2**20


def _build_model(vocab_size=8192):
    torch.manual_seed(21)
    cfg = make_mini_text_config(vocab_size=vocab_size)
    model = Qwen4TrainModel(cfg)
    model.reset_parameters()
    return cfg, model.to(DEV).to(torch.bfloat16).eval()


def _three_docs(vocab_size, seed=7):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab_size - 8, (1, n), generator=gen) for n in (97, 131, 61)]


def test_engram_cpu_parity_ple():
    cfg, model = _build_model()
    docs = _three_docs(cfg.vocab_size)
    batch = pack_documents(docs, device=DEV)
    ple = model.layers[1].ple

    # referencia BF16: embeddings del NGramEmbedding + salida de layers.1.ple
    with torch.no_grad():
        doc_starts = torch.zeros(1, batch.input_ids.shape[1], dtype=torch.long, device=DEV)
        if batch.cu_seqlens is not None and batch.cu_seqlens.numel() > 2:
            boundaries = batch.cu_seqlens[1:-1].long()
            seg = torch.searchsorted(boundaries, torch.arange(batch.input_ids.shape[1], device=DEV), right=True)
            starts = torch.cat([torch.zeros(1, dtype=torch.long, device=DEV), boundaries])
            doc_starts = starts[seg].unsqueeze(0)
        ref_emb = ple.ple_embedding(batch.input_ids, doc_starts).clone()

        hook_out = {}

        def hook(mod, args, out):
            hook_out["ple"] = out

        h = ple.register_forward_hook(hook)
        model(batch, use_liger=False)
        h.remove()
        ref_ple = hook_out["ple"].clone()

    # conversion a CPU INT8 (in-situ) + forward con prefetch async
    pf = convert_engram_to_cpu_int8(model, async_prefetch=True)
    assert pf.table.total_rows == ple.ple_embedding.table.total_rows
    vram_after = torch.cuda.memory_allocated()
    print(f"VRAM tras conversion: {vram_after / 2**20:.1f} MiB (tabla en RAM CPU: {pf.table.total_rows * pf.table.head_dim / 2**20:.1f} MiB)")

    hook_out.clear()
    h = ple.register_forward_hook(hook)
    with torch.no_grad():
        model(batch, use_liger=False)
    h.remove()
    new_ple = hook_out["ple"]

    # embeddings: sync lookup del wrapper == prefetch consume (bit-exacto).
    # (desde Spec #4 el wrapper consume EN el forward, así que relanzamos el
    # prefetch del mismo batch para comparar su buffer con el lookup síncrono)
    wrapper = ple.ple_embedding
    pf.stage_and_launch(batch.input_ids, batch.cu_seqlens)
    emb_pf = pf.consume()
    ids_cpu = batch.input_ids.detach().cpu()
    cu_cpu = batch.cu_seqlens.detach().cpu()
    doc_starts_cpu = pf._doc_starts_cpu(ids_cpu, cu_cpu, ids_cpu.shape[1])
    ngram_ids = pf.table.compute_ngram_ids(ids_cpu, doc_starts_cpu)
    emb_sync = torch.empty(1, ids_cpu.shape[1], wrapper._heads() * pf.table.head_dim, dtype=torch.bfloat16)
    pf.table.lookup(ngram_ids, emb_sync)
    assert torch.equal(emb_sync.to(DEV), emb_pf)

    cos_emb = _cos(ref_emb, emb_pf)
    cos_ple = _cos(ref_ple, new_ple)
    print(f"embeddings cos={cos_emb:.6f} | ple out cos={cos_ple:.6f}")
    assert cos_emb > 0.999, f"embeddings cosine {cos_emb}"
    assert cos_ple > 0.999, f"ple cosine {cos_ple}"
    assert not torch.isnan(new_ple).any() and not torch.isinf(new_ple).any()

    # --- aislamiento exacto de fronteras: cada doc del pack == doc solo ---
    t0 = int(batch.cu_seqlens[0])
    for i in range(3):
        s, e = int(batch.cu_seqlens[i]), int(batch.cu_seqlens[i + 1])
        ids_solo = docs[i]
        pf.launch(docs[i], torch.tensor([0, e - s], dtype=torch.int32), seq_len=e - s)
        emb_solo = pf.consume()
        emb_pack_doc = emb_pf[:, s:e]
        assert torch.equal(emb_solo, emb_pack_doc), f"doc {i}: violacion de aislamiento"
    print("aislamiento por documento: EXACTO (bit-identico)")


def test_engram_stress_50_steps_no_leaks():
    cfg, model = _build_model()
    docs = _three_docs(cfg.vocab_size)
    batch = pack_documents(docs, device=DEV)
    convert_engram_to_cpu_int8(model, async_prefetch=True)
    pf = model.engram_prefetcher

    # entrenamiento simulado: 50 pasos launch+consume (async) sin fugas.
    # warm-up: el anillo de 3 buffers (pinned + GPU) se materializa en los
    # primeros pasos; medimos DESPUES para verificar que queda estable.
    for _ in range(3):
        pf.stage_and_launch(batch.input_ids, batch.cu_seqlens)
        pf.consume()
    torch.cuda.synchronize()
    rss0 = _rss_mib()
    vram0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(50):
        pf.stage_and_launch(batch.input_ids, batch.cu_seqlens)
        emb = pf.consume()
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / 50 * 1000
    rss1 = _rss_mib()
    vram1 = torch.cuda.memory_allocated()
    print(f"50 pasos: {elapsed:.2f} ms/paso | RSS {rss0:.1f} -> {rss1:.1f} MiB | "
          f"VRAM {vram0 / 2**20:.1f} -> {vram1 / 2**20:.1f} MiB")
    assert not torch.isnan(emb).any()
    assert abs(vram1 - vram0) < 2 * 2**20, f"fuga de VRAM: {vram1 - vram0} bytes"
    assert rss1 - rss0 < 64, f"fuga de RAM: {rss1 - rss0:.1f} MiB"


@pytest.mark.parametrize("t_len", [8192, 16384])
def test_engram_lookup_h2d_timing(t_len):
    """Tiempos reales de lookup CPU + H2D async para T = 8192 / 16384."""
    cfg, model = _build_model()
    pf = convert_engram_to_cpu_int8(model, async_prefetch=False)
    gen = torch.Generator().manual_seed(5)
    ids = torch.randint(0, cfg.vocab_size - 8, (1, t_len), generator=gen)
    cu = torch.tensor([0, t_len // 3, 2 * t_len // 3, t_len], dtype=torch.int32)
    doc_starts = pf._doc_starts_cpu(ids, cu, t_len)

    # calentar
    pf.launch(ids, cu)
    pf.consume()
    torch.cuda.synchronize()

    # lookup CPU (hash + gather + dequant) con H2D ya separado por eventos
    lookup_ms = []
    h2d_ms = []
    for _ in range(5):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ngram_ids = pf.table.compute_ngram_ids(ids, doc_starts)
        pinned = pf._pinned_out(t_len)
        pf.table.lookup(ngram_ids, pinned)
        cpu_done = time.perf_counter()
        gpu_buf = pf._gpu_out(t_len)
        ev0.record(pf.copy_stream)
        with torch.cuda.stream(pf.copy_stream):
            gpu_buf.copy_(pinned, non_blocking=True)
        ev1.record(pf.copy_stream)
        torch.cuda.synchronize()
        lookup_ms.append((cpu_done - t0) * 1000)
        h2d_ms.append(ev0.elapsed_time(ev1))
    pf._current = pf._gpu_out(t_len)
    print(f"T={t_len}: lookup CPU {sum(lookup_ms) / len(lookup_ms):.2f} ms | "
          f"H2D {sum(h2d_ms) / len(h2d_ms):.2f} ms | "
          f"total {sum(lookup_ms) / len(lookup_ms) + sum(h2d_ms) / len(h2d_ms):.2f} ms")
    assert not torch.isnan(pf.consume()).any()
