"""Test 3 (Spec #2): paridad del Qwen4TrainModel multimodal vs el oráculo oficial.

Mini VLM (4 capas ViT + 4 capas texto) con una entrada de 2 imágenes de
DISTINTA resolución + texto y longitud total NO múltiplo de 4:

- MRoPE [3, 1, T] idéntico (torch.equal) a ``Qwen4MoeModel.get_rope_index``.
- Logits: cosine > 0.9999 en BF16 (vocab real 248.320) y paridad prácticamente
  exacta en FP32 diagnóstico (vocab reducido para caber en 12 GB).
- Loss y gradientes (visual, merger, embed, GDN, QSA, ple, hyper_connection,
  lm_head): cosine > 0.999, sin NaN/Inf.
- Estrés 4,09 MP con el ViT REAL de 27 capas (grid [1, 128, 124]): forward +
  backward sin OOM en frozen_vit_trainable_merger y trainable_vit, con tiempo
  (ms) y pico de VRAM (MiB).
"""

import time

import pytest
import torch
import torch.nn.functional as F

from q4forge.config import make_mini_vlm_config
from q4forge.model import Qwen4TrainModel
from q4forge.packing import VLMDocument, VLMImage, pack_documents, synthetic_pixel_values

DEV = "cuda"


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


def _build_pair(vocab_size, vision_depth=4, seed=1):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    cfg = make_mini_vlm_config(vocab_size=vocab_size, num_experts=16, vision_depth=vision_depth)
    cfg.text_config._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"

    torch.manual_seed(seed)
    oracle = Qwen4MoeForConditionalGeneration(cfg)
    ours = Qwen4TrainModel(cfg)
    ours.load_from_vlm_oracle(oracle)

    oracle.to(DEV).to(torch.bfloat16).eval()
    ours.to(DEV).to(torch.bfloat16).eval()
    ours.qsa_backend = "eager"  # paridad: matemática eager bit-idéntica al oráculo
    return cfg, oracle, ours


def _make_multimodal_doc(cfg, gen):
    """1 doc: 10 text + imagen[1,8,10] (20 toks) + 7 text + imagen[1,6,6] (9 toks) + 5 text = 51."""
    img_tok = cfg.image_token_id
    hi = min(200_000, cfg.text_config.vocab_size - 8)
    texts = [torch.randint(0, hi, (1, n), generator=gen) for n in (10, 7, 5)]
    pv1 = synthetic_pixel_values((1, 8, 10), generator=gen)
    pv2 = synthetic_pixel_values((1, 6, 6), generator=gen)
    ids = torch.cat(
        [texts[0], torch.full((1, 20), img_tok), texts[1], torch.full((1, 9), img_tok), texts[2]],
        dim=1,
    )
    return VLMDocument(
        input_ids=ids,
        images=[VLMImage((1, 8, 10), pv1), VLMImage((1, 6, 6), pv2)],
    )


def _grad_targets():
    return [
        "visual.patch_embed.proj.weight",
        "visual.pos_embed.weight",
        "visual.blocks.0.attn.qkv.weight",
        "visual.blocks.0.mlp.linear_fc2.weight",
        "visual.merger.linear_fc1.weight",
        "visual.merger.linear_fc2.weight",
        "embed_tokens.weight",
        "layers.0.linear_attn.in_proj_qkv.weight",
        "layers.1.ple.key_proj.weight",
        "layers.1.ple.ple_embedding.ngram_embedding.weight",
        "layers.3.self_attn.q_proj.weight",
        "layers.3.self_attn.o_proj.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "lm_head.weight",
    ]


def _oracle_name(ours_name: str) -> str:
    if ours_name.startswith("visual."):
        return "model." + ours_name
    if ours_name == "lm_head.weight":
        return "lm_head.weight"
    return "model.language_model." + ours_name


def _oracle_mm_encoder_outputs(oracle, batch):
    """Features visuales del ORÁCULO, imagen a imagen.

    Nuestra torre visual procesa cada imagen de forma independiente (misma
    matemática que el oráculo, pero determinista respecto a la composición del
    pack: los kernels de conv/GEMM se eligen por la forma de cada imagen). Para
    una paridad bit-exacta pasamos al oráculo sus propias features por imagen
    vía ``mm_encoder_outputs`` (ruta documentada de su forward), de modo que
    ambas torres corren con formas idénticas.
    """
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    grids = batch.image_grid_thw.tolist()
    counts = [t * h * w for t, h, w in grids]
    pooled, last = [], []
    start = 0
    for (t, h, w), n in zip(grids, counts):
        out_i = oracle.model.visual(
            batch.pixel_values[start : start + n], grid_thw=torch.tensor([[t, h, w]], device=batch.pixel_values.device)
        )
        pooled.append(out_i.pooler_output)
        last.append(out_i.last_hidden_state)
        start += n
    return {
        "image": BaseModelOutputWithPooling(
            last_hidden_state=torch.cat(last, dim=0), pooler_output=pooled
        )
    }


def _run_parity(vocab_size, dtype, tag):
    cfg, oracle, ours = _build_pair(vocab_size)
    if dtype != torch.bfloat16:
        oracle.to(dtype)
        ours.to(dtype)

    gen = torch.Generator(device="cpu").manual_seed(42)
    doc = _make_multimodal_doc(cfg, gen)
    batch = pack_documents([doc], device=DEV, image_token_id=cfg.image_token_id)
    assert batch.total_len % 4 != 0, "la longitud total debe NO ser múltiplo de 4"
    ids = doc.input_ids
    mm = (ids == cfg.image_token_id).int()

    # --- MRoPE exacto vs get_rope_index del oráculo
    pos_o, _ = oracle.model.get_rope_index(ids, mm, image_grid_thw=batch.image_grid_thw.cpu())
    assert torch.equal(pos_o.to(DEV), batch.position_ids), "MRoPE != get_rope_index del oráculo"
    print(f"\n[{tag}] MRoPE [3,1,{batch.total_len}] == get_rope_index: torch.equal OK")

    # --- features visuales: NUESTRA torre vs la del oráculo, por imagen
    mm_enc = _oracle_mm_encoder_outputs(oracle, batch)
    with torch.no_grad():
        ours_feats = ours.visual(batch.pixel_values, batch.image_grid_thw)
        oracle_feats = torch.cat(mm_enc["image"].pooler_output, dim=0)
        feats_mad = (ours_feats.float() - oracle_feats.float()).abs().max().item()
    print(f"[{tag}] torre visual (por imagen) vs oráculo: max_abs_diff={feats_mad:.4e}")
    assert feats_mad == 0.0, "la torre visual debe ser bit-idéntica al oráculo por imagen"

    # --- forward logits
    with torch.no_grad():
        logits_o = oracle(
            input_ids=ids.to(DEV),
            image_grid_thw=batch.image_grid_thw,
            mm_token_type_ids=mm.to(DEV),
            position_ids=pos_o.to(DEV),
            mm_encoder_outputs=mm_enc,
        ).logits
        logits_u = ours(batch, use_liger=False, return_logits=True).logits

    mad = (logits_o.float() - logits_u.float()).abs().max().item()
    cos = _cos(logits_o, logits_u)
    print(f"[{tag}] logits: max_abs_diff={mad:.4e}, cosine={cos:.6f}")
    assert cos > 0.9999, f"cosine logits {cos:.6f} <= 0.9999"
    if dtype == torch.float32:
        assert mad < 1e-3, f"FP32 diagnóstico: max_abs_diff {mad:.4e} >= 1e-3"

    # --- loss + gradientes (backwards SECUENCIALES para no reventar 12 GB)
    ours.visual.vision_mode = "trainable_vit"
    labels_raw = ids.clone().to(DEV)
    labels_raw[0, 0] = -100  # el primer token del doc jamás es objetivo

    oracle.zero_grad(set_to_none=True)
    out_o = oracle(
        input_ids=ids.to(DEV),
        image_grid_thw=batch.image_grid_thw,
        mm_token_type_ids=mm.to(DEV),
        position_ids=pos_o.to(DEV),
        labels=labels_raw,
        mm_encoder_outputs=mm_enc,
    )
    loss_o = out_o.loss.item()
    out_o.loss.backward()
    del out_o
    oracle_grads = {
        k: p.grad.detach().cpu() for k, p in oracle.named_parameters() if p.grad is not None
    }
    oracle.zero_grad(set_to_none=True)
    oracle.to("cpu")  # liberar los pesos del oráculo antes del backward nuestro
    torch.cuda.empty_cache()

    ours.zero_grad(set_to_none=True)
    out_u = ours(batch, use_liger=True)
    out_u.loss.backward()
    loss_u = out_u.loss.item()

    print(
        f"[{tag}] loss: oracle={loss_o:.6f} ours={loss_u:.6f} abs_diff={abs(loss_o - loss_u):.4e} "
        f"num_valid_tokens={out_u.num_valid_tokens}"
    )
    assert abs(loss_o - loss_u) < 1e-3, f"loss diff {abs(loss_o - loss_u):.4e} >= 1e-3"

    ours_named = dict(ours.named_parameters())
    for name in _grad_targets():
        g_ours = ours_named[name].grad
        g_oracle = oracle_grads.get(_oracle_name(name))
        assert g_ours is not None, f"grad None (ours) en {name}"
        assert g_oracle is not None, f"grad None (oracle) en {name}"
        assert torch.isfinite(g_ours).all(), f"grad no finito en {name}"
        c = _cos(g_ours, g_oracle.to(g_ours.device))
        print(f"[{tag}] grad {name}: cosine={c:.6f}")
        assert c > 0.999, f"cosine grad {name} = {c:.6f} <= 0.999"

    del oracle, ours, oracle_grads
    torch.cuda.empty_cache()


def test_vlm_parity_bf16_real_vocab():
    """Paridad VLM en BF16 con el vocabulario real (248.320)."""
    _run_parity(vocab_size=None, dtype=torch.bfloat16, tag="vlm-bf16")


def test_vlm_parity_fp32_diagnostic():
    """Paridad VLM en FP32 (diagnóstico) con vocab reducido (memoria)."""
    _run_parity(vocab_size=8192, dtype=torch.float32, tag="vlm-fp32")


def _all_finite(t: torch.Tensor, chunk: int = 1 << 22) -> bool:
    """Finitud por chunks (isfinite() materializa un bool del tamaño completo)."""
    t = t.reshape(-1)
    for i in range(0, t.numel(), chunk):
        if not torch.isfinite(t[i : i + chunk]).all():
            return False
    return True


def _stress_409mp(vision_mode: str):
    """ViT REAL (27 capas) con una imagen grid [1,128,124] (~4,06 MP)."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = make_mini_vlm_config(vocab_size=None, num_experts=16, vision_depth=27)
    torch.manual_seed(0)
    model = Qwen4TrainModel(cfg, vision_mode=vision_mode)
    model.to(DEV).to(torch.bfloat16)
    model.gradient_checkpointing = True
    model.visual.gradient_checkpointing = True
    model.visual.set_vision_mode(vision_mode)
    for p in model.parameters():
        p.requires_grad_(True)

    gen = torch.Generator(device="cpu").manual_seed(7)
    grid = (1, 128, 124)  # 15.872 parches -> 3.968 tokens visuales (~4,06 MP)
    pv = synthetic_pixel_values(grid, generator=gen).to(DEV).to(torch.bfloat16)
    n_vis = (128 // 2) * (124 // 2)
    text = torch.randint(0, 200_000, (1, 131), generator=gen)  # total 4.099 (no múltiplo de 4)
    ids = torch.cat([text, torch.full((1, n_vis), cfg.image_token_id)], dim=1)
    doc = VLMDocument(input_ids=ids, images=[VLMImage(grid, pv)])
    batch = pack_documents([doc], device=DEV, image_token_id=cfg.image_token_id)
    assert batch.total_len == 4099

    torch.cuda.synchronize()
    t0 = time.time()
    out = model(batch, use_liger=True)
    out.loss.backward()
    torch.cuda.synchronize()
    dt_ms = (time.time() - t0) * 1000
    peak = torch.cuda.max_memory_allocated() / 2**20

    print(
        f"\n[estrés 4,06 MP | {vision_mode}] T={batch.total_len} "
        f"tiempo fwd+bwd={dt_ms:.0f} ms | pico VRAM alloc={peak:.0f} MiB | loss={out.loss.item():.4f}"
    )
    assert torch.isfinite(out.loss)
    n_grad = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert _all_finite(p.grad), f"grad no finito: {name}"
            n_grad += 1
    if vision_mode == "frozen_vit_trainable_merger":
        # el ViT no deja gradiente (bloques en no_grad); el merger sí
        assert model.visual.merger.linear_fc1.weight.grad is not None
        assert model.visual.patch_embed.proj.weight.grad is None
    else:
        assert model.visual.patch_embed.proj.weight.grad is not None
        assert model.visual.blocks[0].attn.qkv.weight.grad is not None
    del model, out, batch
    torch.cuda.empty_cache()
    return dt_ms, peak


def test_vlm_stress_409mp_frozen():
    _stress_409mp("frozen_vit_trainable_merger")


def test_vlm_stress_409mp_trainable():
    _stress_409mp("trainable_vit")


def test_vit_27layer_preset_b_checkpointing_vram_and_calls(monkeypatch):
    """Spec #5 Parte 1: ViT real de 27 capas en Preset B (LoRA r=16) con
    model.gradient_checkpointing = True debe invocar checkpoint por bloque
    (54 llamadas para 2 imágenes de 2.048 tokens) y usar ~2-4 GiB extra (NO +26 GiB).
    """
    from q4forge.lora import AdapterConfig, apply_adapters

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = make_mini_vlm_config(vocab_size=4096, num_experts=16, vision_depth=27, num_hidden_layers=4)
    torch.manual_seed(0)
    model = Qwen4TrainModel(cfg).to(DEV).to(torch.bfloat16)
    apply_adapters(
        model,
        AdapterConfig(
            train_vision_merger=True,
            train_vision_lora=True,
            vision_lora_r=16,
            vision_lora_alpha=16,
        ),
    )
    # Propagación automática desde model.gradient_checkpointing = True DESPUÉS de apply_adapters
    model.gradient_checkpointing = True
    assert model.visual.vision_mode == "trainable_vit"
    assert model.visual.gradient_checkpointing is True
    assert all(blk.gradient_checkpointing for blk in model.visual.blocks)

    torch.cuda.synchronize()
    base_alloc_gib = torch.cuda.memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()

    # 2 imágenes seguidas de 2.048 tokens visuales cada una (8.192 parches c/u)
    gen = torch.Generator(device="cpu").manual_seed(11)
    grid = (1, 64, 128)  # 64*128 = 8192 parches -> 32*64 = 2048 tokens visuales
    pv1 = synthetic_pixel_values(grid, generator=gen).to(DEV).to(torch.bfloat16)
    pv2 = synthetic_pixel_values(grid, generator=gen).to(DEV).to(torch.bfloat16)
    pv = torch.cat([pv1, pv2], dim=0)
    grid_thw = torch.tensor([grid, grid], device=DEV, dtype=torch.int64)

    ckpt_calls = 0
    orig_ckpt = torch.utils.checkpoint.checkpoint

    def wrapped_ckpt(*args, **kwargs):
        nonlocal ckpt_calls
        ckpt_calls += 1
        assert kwargs.get("use_reentrant") is False
        return orig_ckpt(*args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", wrapped_ckpt)

    out = model.visual(pv, grid_thw)
    assert out.shape == (4096, cfg.text_config.hidden_size)
    loss = out.float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()

    peak_alloc_gib = torch.cuda.max_memory_allocated() / 2**30
    extra_vram_gib = peak_alloc_gib - base_alloc_gib

    print(
        f"\n[vit-27-presetB] ckpt_calls={ckpt_calls} (esperado 54) | "
        f"base={base_alloc_gib:.2f} GiB | pico={peak_alloc_gib:.2f} GiB | "
        f"extra_ViT_VRAM={extra_vram_gib:.2f} GiB"
    )
    assert ckpt_calls == 27 * 2, f"se esperaban 54 llamadas a checkpoint, hubo {ckpt_calls}"
    assert extra_vram_gib < 4.5, f"pico extra ViT demasiado alto: {extra_vram_gib:.2f} GiB"
    assert model.visual.blocks[0].attn.qkv.lora_B.grad is not None
    assert model.visual.blocks[26].mlp.linear_fc2.lora_B.grad is not None
    assert torch.isfinite(model.visual.blocks[0].attn.qkv.lora_B.grad).all()
    assert model.visual.merger.linear_fc2.weight.grad is not None

    del model, out, loss, pv, pv1, pv2
    torch.cuda.empty_cache()
