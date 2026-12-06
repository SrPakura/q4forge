"""Test Spec #4 (Parte 6.4): Motor de Entrenamiento y ``--benchmark``.

1. Normalización exacta de loss con ``grad_accum = 3`` donde los 3
   micro-batches tienen distinto nº de tokens válidos (comparando contra 1
   batch equivalente: gradientes idénticos, ``cosine > 0.9999``).
2. Mini-entrenamiento end-to-end (Preset B, 4 pasos, eval sobre
   ``val_packed.bin``, checkpoint asíncrono en paso 2 y ``--resume`` desde
   paso 2 hasta paso 4 con continuidad EXACTA del estado).
3. Modo ``--benchmark --mini`` end-to-end (Test A, Test B, proyección 30M y
   Top-12 de ``torch.profiler``).
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from q4forge.config import make_mini_vlm_config
from q4forge.engram_cpu import convert_engram_to_cpu_int8
from q4forge.model import Qwen4TrainModel
from q4forge.moe_w8a16 import quantize_moe_experts_w8a16
from q4forge.packing import pack_documents
from q4forge.train import (Trainer, build_arg_parser, build_mini_model,
                            main, normalize_grads, preset_adapter_config,
                            resume_from_checkpoint, snapshot_training_state,
                            build_optimizer)
from q4forge.lora import apply_adapters

DEV = "cuda"
TRITON_CACHE = Path(__file__).resolve().parents[1] / "scratch" / "triton_cache"


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _build_model(vocab_size=2048):
    """Mini en FP32 sin cuantizar (mismo modo estricto que el gold de Spec #1:
    el suelo de ruido bf16 por composición de GEMMs --- 3 batches pequeños vs
    1 grande eligen kernels cuBLAS distintos --- es cos ~0,9997; en fp32 la
    paridad de la normalización es la que la spec exige: > 0,9999)."""
    torch.manual_seed(0)
    cfg = make_mini_vlm_config(vocab_size=vocab_size, num_experts=16,
                               vision_depth=4, ngram_vocab_size_base=1024,
                               num_hidden_layers=4)
    model = Qwen4TrainModel(cfg).to(DEV).to(torch.float32)
    model.reset_parameters()
    model.qsa_backend = "eager"
    return model, cfg


def _text_batch(docs_tokens, vocab, device=DEV):
    return pack_documents([torch.tensor([d], dtype=torch.long) for d in docs_tokens]).to(device)


@pytest.fixture(scope="module")
def model_norm():
    model, _cfg = _build_model()
    cfga = preset_adapter_config("A")
    model = apply_adapters(model, cfga)
    yield model, cfga
    del model
    torch.cuda.empty_cache()


def test_exact_loss_normalization_grad_accum3(model_norm):
    """3 micro-batches con distinto nº de tokens válidos == 1 batch equivalente."""
    model, _cfg = model_norm
    vocab = model.config.vocab_size
    gen = torch.Generator().manual_seed(3)
    # docs de distinta longitud => distinto nº de tokens válidos por micro-batch
    docs_b0 = [torch.randint(10, vocab - 10, (1, 40), generator=gen).tolist()[0]]
    docs_b1 = [torch.randint(10, vocab - 10, (1, 130), generator=gen).tolist()[0],
               torch.randint(10, vocab - 10, (1, 65), generator=gen).tolist()[0]]
    docs_b2 = [torch.randint(10, vocab - 10, (1, 200), generator=gen).tolist()[0]]
    batches = [_text_batch(d, vocab) for d in (docs_b0, docs_b1, docs_b2)]
    valid_counts = []
    for b in batches:
        valid_counts.append(int((b.labels != -100).sum()))
    assert len(set(valid_counts)) == 3, "los micro-batches deben tener nº distintos de válidos"

    # --- corrida A: grad_accum = 3 (losses sum sin normalizar, división final)
    model.zero_grad(set_to_none=True)
    total_valid = 0
    for b in batches:
        out = model(b, loss_reduction="sum")
        assert out.num_valid_tokens > 0
        out.loss.backward()
        total_valid += out.num_valid_tokens
    normalize_grads(model, total_valid)
    grads_accum = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    # --- corrida B: 1 batch equivalente (los MISMOS 4 docs en un PackedBatch)
    model.zero_grad(set_to_none=True)
    eq_batch = _text_batch([docs_b0[0], docs_b1[0], docs_b1[1], docs_b2[0]], vocab)
    out = model(eq_batch, loss_reduction="sum")
    assert out.num_valid_tokens == total_valid
    out.loss.backward()
    normalize_grads(model, out.num_valid_tokens)
    grads_single = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    assert set(grads_accum) == set(grads_single)
    checked = 0
    for name in grads_accum:
        g_a, g_b = grads_accum[name], grads_single[name]
        if g_a.abs().sum() == 0 and g_b.abs().sum() == 0:
            continue  # p. ej. lora_A con lora_B=0: gradiente exactamente 0 en ambas
        cos = _cos(g_a, g_b)
        assert cos > 0.9999, f"gradiente {name}: cos {cos}"
        checked += 1
    assert checked > 10
    model.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# Mini-entrenamiento end-to-end con resume
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mini_packed(tmp_path_factory):
    """data_packed mini con 4 bloques de train y val (dataset reducido)."""
    import io

    from PIL import Image

    from q4forge.dataset import pack_raw_dataset

    raw_dir = tmp_path_factory.mktemp("data_raw")
    out_dir = tmp_path_factory.mktemp("data_packed")
    (raw_dir / "images").mkdir()
    rng = np.random.default_rng(1)
    lines = []
    for i in range(8):
        w, h = 64 + 32 * (i % 3), 64 + 32 * (i % 2)
        img = Image.fromarray(rng.integers(0, 255, (h, w, 3)).astype(np.uint8), "RGB")
        img.save(raw_dir / "images" / f"{i:06d}.webp", "WEBP", quality=92)
        lines.append({
            "id": f"{i:06d}", "image": f"{i:06d}.webp",
            "prompt": "Describe la imagen con detalle.",
            "reasoning": f"Observo la escena {i}. " * 2,
            "response": f"La escena {i} contiene varios elementos descritos. " * 3,
            "width": w, "height": h,
        })
    with open(raw_dir / "raw_distill.jsonl", "w") as fh:
        for rec in lines:
            fh.write(json.dumps(rec) + "\n")
    manifest = pack_raw_dataset(raw_dir, out_dir, pack_len=512, max_doc_len=8000,
                                val_ratio=0.25, tar_max_bytes=1_000_000, seed=42,
                                meta_dir=Path(__file__).resolve().parents[1] / "meta",
                                verbose=False)
    return out_dir, manifest


def _train_args(out_dir, data_dir, **kw):
    defaults = dict(preset="B", mini=True, repo="Qwen/Qwen4-35B-A3B", benchmark=False,
                    also_preset_b=False, delete_shards=False, cache_dir=None,
                    triton_cache=str(TRITON_CACHE), data_dir=str(data_dir),
                    out_dir=str(out_dir), epochs=1, max_steps=4, grad_accum=1,
                    lr=3e-4, full_lr=2e-4, warmup_steps=1, max_grad_norm=1.0,
                    save_every_minutes=0, save_every_steps=2, eval_every_steps=4,
                    resume=None, num_workers=0, grad_ckpt=True,
                    schedule_steps=4, attn_r=None, vit_r=None, expert_r=None)
    defaults.update(kw)
    return type("Args", (), defaults)()


def test_mini_training_end_to_end_with_resume(mini_packed, tmp_path):
    data_dir, manifest = mini_packed
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from q4forge.dataset import PackedTarDataset

    train_ds = PackedTarDataset(data_dir, "train")
    val_ds = PackedTarDataset(data_dir, "val")
    assert len(train_ds) >= 1 and len(val_ds) >= 1

    # FlashAttention-2 backward en head_dim=256 usa atomicAdd no-determinista
    # (1 ULP bf16); fijamos backend determinista para verificar bit-exactitud.
    with sdpa_kernel(SDPBackend.MATH):
        # --- fase 1: 4 pasos sin interrupción (referencia de continuidad)
        args = _train_args(tmp_path / "run_full", data_dir)
        model1, cfg1 = build_mini_model(), preset_adapter_config("B")
        model1 = apply_adapters(model1, cfg1)
        tr1 = Trainer(model1, cfg1, args, train_ds, val_ds)
        tr1.train()
        # la referencia de continuidad se guarda en CPU: solo 1 modelo en GPU
        ref_full = {n: p.detach().cpu().clone() for n, p in model1.named_parameters()}
        tokens_full, steps_full = tr1.tokens_seen, tr1.global_step
        del model1, tr1
        torch.cuda.empty_cache()

        # --- fase 2: 2 pasos, checkpoint async (el resume sigue después)
        args2 = _train_args(tmp_path / "run_resumed", data_dir, max_steps=2,
                            save_every_steps=2, eval_every_steps=0)
        model2, cfg2 = build_mini_model(), preset_adapter_config("B")
        model2 = apply_adapters(model2, cfg2)
        tr2 = Trainer(model2, cfg2, args2, train_ds, val_ds)
        tr2.train()
        del model2, tr2
        torch.cuda.empty_cache()
        ckpt = tmp_path / "run_resumed" / "checkpoints" / "latest"
        assert (ckpt / "trainer_state.json").exists(), "checkpoint asíncrono no escrito"
        state = json.loads((ckpt / "trainer_state.json").read_text())
        assert state["global_step"] == 2

        args3 = _train_args(tmp_path / "run_resumed", data_dir, max_steps=4,
                            save_every_steps=0, eval_every_steps=0,
                            resume=str(ckpt))
        model3, cfg3 = build_mini_model(), preset_adapter_config("B")
        model3 = apply_adapters(model3, cfg3)
        tr3 = Trainer(model3, cfg3, args3, train_ds, val_ds)
        state_r = resume_from_checkpoint(model3, tr3.optimizer, tr3.scheduler, ckpt)
        tr3.global_step = state_r["global_step"]
        tr3.epoch = state_r["epoch"]
        tr3.dataset_idx = state_r["dataset_idx"]
        tr3.tokens_seen = state_r["tokens_seen"]
        tr3.best_val_loss = state_r["best_val_loss"]
        assert tr3.global_step == 2
        assert tr3.dataset_idx == state["dataset_idx"] and tr3.epoch == state["epoch"]
        tr3.train()

    # continuidad EXACTA: el estado final del resume == la corrida continua
    assert tr3.global_step == steps_full == 4
    assert tr3.tokens_seen == tokens_full
    p_res = dict(model3.named_parameters())
    for name in p_res:
        assert torch.equal(ref_full[name], p_res[name].cpu()), \
            f"parámetro {name} difiere tras resume"
    del model3, tr3
    torch.cuda.empty_cache()


def test_benchmark_mini_end_to_end(capsys, monkeypatch):
    """``--benchmark --mini --also-preset-b`` carga el modelo UNA sola vez,
    imprime Test A, Test B, selective ckpt, proyección 30M y Top-20."""
    import q4forge.train as train_mod

    build_calls = 0
    orig_build = train_mod.build_mini_model

    def counting_build(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(train_mod, "build_mini_model", counting_build)
    TRITON_CACHE.mkdir(parents=True, exist_ok=True)
    argv = ["--benchmark", "--mini", "--preset", "A", "--also-preset-b",
            "--triton-cache", str(TRITON_CACHE)]
    main(argv)
    captured = capsys.readouterr().out
    assert build_calls == 1, f"se esperaba 1 sola carga del modelo en --also-preset-b, hubo {build_calls}"
    assert "preset A:" in captured and "preset B:" in captured
    assert "Test A" in captured
    assert "Test B" in captured
    assert "selective ckpt" in captured
    assert "proyección para 30M tokens" in captured
    assert "Top 20" in captured
    assert "self_cuda_time_total" in captured
    assert "s/step" in captured
    torch.cuda.empty_cache()


def test_ckpt_mode_selective_parity_and_speedup():
    """Spec #5 Parte 3: ckpt_mode='selective' produce gradientes idénticos a 'full'
    (cosine > 0.9999) y menor tiempo/step."""
    import time

    model, cfg = _build_model(vocab_size=2048)
    cfgb = preset_adapter_config("B")
    model = apply_adapters(model, cfgb)
    vocab = cfg.text_config.vocab_size
    gen = torch.Generator().manual_seed(17)
    batch = pack_documents([torch.randint(10, vocab - 10, (1, 512), generator=gen)]).to(DEV)

    grads_by_mode = {}
    for mode in ("full", "selective"):
        model.zero_grad(set_to_none=True)
        model.ckpt_mode = mode
        out = model(batch, use_liger=False, loss_reduction="sum")
        out.loss.backward()
        grads_by_mode[mode] = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

    checked = 0
    for name in grads_by_mode["full"]:
        ga = grads_by_mode["full"][name]
        gb = grads_by_mode["selective"][name]
        if ga.abs().sum() == 0 and gb.abs().sum() == 0:
            continue
        c = _cos(ga, gb)
        assert c > 0.9999, f"gradiente {name} difiere entre full y selective: cos={c:.6f}"
        checked += 1
    assert checked > 10

    # Medir tiempo/step en Mini-VLM BF16 (T=2048)
    del model
    torch.cuda.empty_cache()
    mini = build_mini_model()
    mini = apply_adapters(mini, cfgb)
    b2048 = pack_documents([torch.randint(10, mini.config.vocab_size - 10, (1, 2048))]).to(DEV)

    timings = {}
    for mode in ("full", "selective"):
        mini.ckpt_mode = mode
        for i in range(5):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            mini.zero_grad(set_to_none=True)
            out = mini(b2048, loss_reduction="sum")
            out.loss.backward()
        torch.cuda.synchronize()
        timings[mode] = (time.perf_counter() - t0) / 3 * 1000

    print(
        f"\n[ckpt-selective] full={timings['full']:.1f} ms | "
        f"selective={timings['selective']:.1f} ms | "
        f"speedup={timings['full'] / timings['selective']:.2f}x"
    )
    assert timings["selective"] < timings["full"], (
        f"selective ({timings['selective']:.1f} ms) no fue más rápido que full ({timings['full']:.1f} ms)"
    )
    del mini
    torch.cuda.empty_cache()
