"""Test Spec #4 (Parte 6.5): Merge Limpio a BF16 Shard-by-Shard.

Aplica Preset B (y Preset C) sobre el mini-VLM, corre 2 pasos de
entrenamiento para tener deltas no nulos en ``visual.merger``, ViT LoRA,
Atención LoRA, ``shared_expert`` y ``GroupedLoRA``, guarda el adaptador y
ejecuta ``merge_sharded_checkpoint()`` sobre el mini-checkpoint BF16 de
3 shards.

Verifica:

1. **Igualdad tensor bit-exacta** del checkpoint mergeado contra la
   referencia in-memory ``merge_adapter_into_state_dict`` (Spec #3): valida
   el merge shard-by-shard completo, incluidos Full-FT, LoRALinear,
   GroupedLoRA (preset C) y la copia intacta del resto.
2. **Paridad forward por módulo > 0.99995** (mismo criterio que el merge
   limpio de Spec #3): ``forward(base+lora)`` vs ``F.linear(x, W_merged)``.
3. **Paridad forward a nivel de modelo > 0.999** (el redondeo BF16
   irreducible de ``round(W+delta)`` amplificado por la puerta ``sqrt`` del
   PLE está documentado en Spec #3 §5.7: cos modelo-completo ~0,9998) y
   sin NaN/Inf.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from q4forge.config import make_mini_vlm_config
from q4forge.lora import (AdapterConfig, apply_adapters, load_adapter,
                          merge_adapter_into_state_dict, save_adapter)
from q4forge.merge import merge_sharded_checkpoint
from q4forge.model import Qwen4TrainModel
from q4forge.packing import VLMImage, VLMDocument, pack_documents, synthetic_pixel_values
from q4forge.train import build_optimizer, normalize_grads
from q4forge.loader import model_key_to_checkpoint_key

DEV = "cuda"
N_SHARDS = 3

_PRESET_B = AdapterConfig(train_vision_merger=True, train_vision_lora=True,
                          vision_lora_r=16, vision_lora_alpha=16,
                          train_attn_lora=True, attn_lora_r=32, attn_lora_alpha=32,
                          train_shared_expert="full")
_PRESET_C = AdapterConfig(train_vision_merger=True, train_vision_lora=True,
                          vision_lora_r=16, vision_lora_alpha=16,
                          train_attn_lora=True, attn_lora_r=32, attn_lora_alpha=32,
                          train_shared_expert="full",
                          train_expert_lora=True, expert_lora_r=8, expert_lora_alpha=8)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _build_bf16(cfg):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen4TrainModel(cfg).to(DEV)
    torch.set_default_dtype(prev)
    return model


@pytest.fixture(scope="module")
def mini_vlm():
    torch.manual_seed(0)
    cfg = make_mini_vlm_config(vocab_size=4096, num_experts=16, vision_depth=4,
                               ngram_vocab_size_base=1024, num_hidden_layers=4)
    model = _build_bf16(cfg)
    model.reset_parameters()
    yield model, cfg
    del model
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def base_checkpoint(mini_vlm, tmp_path_factory):
    """Exporta el mini-VLM BF16 base como checkpoint de 3 shards + config."""
    model, cfg = mini_vlm
    out_dir = tmp_path_factory.mktemp("base_ckpt")
    cfg.save_pretrained(str(out_dir))
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    export = {model_key_to_checkpoint_key(k): v.contiguous() for k, v in sd.items()}
    shards = [{"name": f"model-0000{i + 1}-of-0000{N_SHARDS}.safetensors", "tensors": {}}
              for i in range(N_SHARDS)]
    for idx, (k, v) in enumerate(sorted(export.items())):
        shards[idx % N_SHARDS]["tensors"][k] = v
    weight_map = {}
    for s in shards:
        for k in s["tensors"]:
            weight_map[k] = s["name"]
        save_file(s["tensors"], str(out_dir / s["name"]))
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return out_dir


def _prepare_quantized(model):
    """W8A16 + Engram INT8 (requisito para el preset C: GroupedLoRA)."""
    from q4forge.engram_cpu import convert_engram_to_cpu_int8
    from q4forge.moe_w8a16 import quantize_moe_experts_w8a16

    quantize_moe_experts_w8a16(model)
    convert_engram_to_cpu_int8(model, async_prefetch=False)
    return model


def _train_two_steps(model, lr=1e-2):
    """2 pasos de entrenamiento real para dejar deltas no nulos en el adaptador."""
    cfg = model.config
    img_id = cfg.vocab_size - 2
    vis_s, vis_e = cfg.vocab_size - 4, cfg.vocab_size - 5
    batches = []
    for seed in range(2):
        img = VLMImage(grid_thw=(1, 6, 6),
                       pixel_values=synthetic_pixel_values(
                           (1, 6, 6), generator=torch.Generator().manual_seed(seed)))
        ids = torch.randint(10, cfg.vocab_size - 10, (1, 20),
                            generator=torch.Generator().manual_seed(seed + 1))
        doc = VLMDocument(input_ids=[vis_s] + [img_id] * 9 + [vis_e] + ids[0].tolist(),
                          images=[img])
        batches.append(pack_documents([doc], image_token_id=img_id).to(DEV))
    optimizer, _ = build_optimizer(model, lr=lr, full_lr=lr, warmup_steps=0, total_steps=10)
    model.train()
    for batch in batches:
        out = model(batch, loss_reduction="sum")
        out.loss.backward()
        normalize_grads(model, out.num_valid_tokens)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return model


def _eval_batch(cfg):
    tcfg = cfg.text_config
    img_id = tcfg.vocab_size - 2
    vis_s, vis_e = tcfg.vocab_size - 4, tcfg.vocab_size - 5
    img = VLMImage(grid_thw=(1, 6, 6),
                   pixel_values=synthetic_pixel_values(
                       (1, 6, 6), generator=torch.Generator().manual_seed(42)))
    ids = torch.arange(10, 30)
    doc = VLMDocument(input_ids=[vis_s] + [img_id] * 9 + [vis_e] + ids.tolist(),
                      images=[img])
    return pack_documents([doc], image_token_id=img_id).to(DEV)


@pytest.mark.parametrize("preset_name,adapter_cfg", [("B", _PRESET_B), ("C", _PRESET_C)])
def test_merge_sharded(mini_vlm, base_checkpoint, tmp_path, preset_name, adapter_cfg):
    model, cfg = mini_vlm

    # entrenar 2 pasos con el preset (sobre copia W8A16 + Engram INT8)
    trained = _build_bf16(cfg)
    trained.load_state_dict(model.state_dict())
    trained = _prepare_quantized(trained)
    trained = apply_adapters(trained, adapter_cfg)
    _train_two_steps(trained, lr=1e-2)
    lora_b = [p for n, p in trained.named_parameters() if n.endswith("lora_B")]
    assert any(p.abs().sum() > 0 for p in lora_b), "LoRA sin deltas tras 2 pasos"

    # guardar adaptador y mergear shard-by-shard sobre el checkpoint BF16 base
    adapter_dir = tmp_path / f"adapter_{preset_name}"
    save_adapter(trained, adapter_dir, cfg=adapter_cfg)
    out_dir = tmp_path / f"merged_{preset_name}"
    merge_sharded_checkpoint(adapter_dir, base_checkpoint, out_dir, verbose=False)

    # checkpoint HF estándar
    assert (out_dir / "config.json").exists()
    assert (out_dir / "model.safetensors.index.json").exists()
    for i in range(N_SHARDS):
        assert (out_dir / f"model-0000{i + 1}-of-0000{N_SHARDS}.safetensors").exists()

    # --- 1. igualdad tensor bit-exacta vs merge in-memory de Spec #3 ---------
    base_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    expected = merge_adapter_into_state_dict(adapter_dir, base_sd)
    expected_ckpt = {model_key_to_checkpoint_key(k): v for k, v in expected.items()}
    index = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]
    for shard_idx in range(N_SHARDS):
        shard_name = f"model-0000{shard_idx + 1}-of-0000{N_SHARDS}.safetensors"
        with safe_open(str(out_dir / shard_name), framework="pt", device="cpu") as f:
            assert set(f.keys()) == {k for k, v in index.items() if v == shard_name}
            for ckpt_key in f.keys():
                got = f.get_tensor(ckpt_key)
                exp = expected_ckpt[ckpt_key]
                assert torch.equal(got, exp.cpu()), f"merge shard difiere en {ckpt_key}"

    # --- 2. paridad forward por módulo (> 0.99995) ---------------------------
    reference = _build_bf16(cfg)
    reference.load_state_dict(model.state_dict())
    reference = apply_adapters(reference, _PRESET_B)
    # para el preset C la referencia BF16 pura no puede montar GroupedLoRA
    # (vive en la ruta W8A16): cargamos los tensores B del adaptador y los
    # GroupedLoRA quedan verificados por la igualdad bit-exacta (check 1).
    from safetensors.torch import load_file as _load_file
    adapter_tensors = _load_file(str(adapter_dir / "adapter.safetensors"))
    ref_params = dict(reference.named_parameters())
    for key, value in adapter_tensors.items():
        if key not in ref_params:
            assert ".experts." in key, f"tensor inesperado fuera de GroupedLoRA: {key}"
            continue
        with torch.no_grad():
            ref_params[key].copy_(value.to(device=ref_params[key].device,
                                           dtype=ref_params[key].dtype))
    from q4forge.lora import LoRALinear

    # comparación en FP32: aísla el redondeo del merge del ruido aritmético
    # bf16 de dos ordenes de cómputo distintos (base+lora vs merged).
    gen = torch.Generator(device=DEV).manual_seed(7)
    checked = 0
    for name, module in reference.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        x = torch.randn(64, module.base_layer.in_features, generator=gen, device=DEV)
        with torch.no_grad():
            w_base = module.base_layer.weight.float()
            h = torch.nn.functional.linear(x, module.lora_A.float())
            y_unmerged = (torch.nn.functional.linear(x, w_base)
                          + module.scaling * torch.nn.functional.linear(h, module.lora_B.float()))
            w_merged = expected[name + ".weight"].to(DEV).float()
            y_merged = torch.nn.functional.linear(x, w_merged)
        cos = _cos(y_unmerged, y_merged)
        assert cos > 0.99995, f"modulo {name}: cos {cos}"
        checked += 1
    assert checked >= 20, "se esperaban suficientes módulos LoRA"

    # --- 3. forward a nivel de modelo (> 0.999, ver docstring) ---------------
    merged = _build_bf16(cfg)
    merged_sd = {}
    for i in range(N_SHARDS):
        with safe_open(str(out_dir / f"model-0000{i + 1}-of-0000{N_SHARDS}.safetensors"),
                       framework="pt", device="cpu") as f:
            for key in f.keys():
                mk = key
                if mk.startswith("model.language_model."):
                    mk = mk[len("model.language_model."):]
                elif mk.startswith("model.visual."):
                    mk = "visual." + mk[len("model.visual."):]
                merged_sd[mk] = f.get_tensor(key)
    missing, unexpected = merged.load_state_dict(merged_sd, strict=False)
    assert not missing and not unexpected

    eval_batch = _eval_batch(cfg)
    merged.eval()
    reference.eval()
    with torch.no_grad():
        out_m = merged(eval_batch, use_liger=False, return_logits=True, qsa_backend="eager")
        out_r = reference(eval_batch, use_liger=False, return_logits=True, qsa_backend="eager")
    assert not torch.isnan(out_m.logits).any()
    assert not torch.isinf(out_m.logits).any()
    cos = _cos(out_m.logits, out_r.logits)
    # el redondeo BF16 irreducible amplificado por la puerta sqrt del PLE deja
    # cos ~0,9998 a nivel de modelo (Spec #3 5.7, documentado); por módulo ya
    # verificamos > 0.99995 arriba.
    assert cos > 0.999, f"merge parity modelo preset {preset_name}: {cos}"
    del trained, reference, merged
    torch.cuda.empty_cache()
