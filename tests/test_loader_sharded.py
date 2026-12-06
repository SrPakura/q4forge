"""Test Spec #4 (Parte 6.2): Cargador Shard-by-Shard.

Crea un mini-VLM BF16, lo exporta como checkpoint shardeado sintético de
3 shards (con múltiples sub-shards de ``ngram_embedding``, expertos 3D
apilados y un tensor ``mtp.dummy`` que debe ser descartado), carga con
``load_qwen4_sharded(..., delete_shards_after_load=True)`` y verifica:

- Los archivos de shard fueron borrados tras cargar.
- 0 tensores en ``meta`` ni sin inicializar.
- Paridad forward+backward contra el modelo cuantizado directamente
  (cosine > 0.9999), confirmando que los sub-shards del Engram quedaron en
  el orden exacto de filas.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from q4forge.config import make_mini_vlm_config
from q4forge.engram_cpu import EngramBackedEmbedding, Int8CpuEngramTable, quantize_rows_int8_gpu
from q4forge.loader import load_qwen4_sharded, model_key_to_checkpoint_key
from q4forge.model import NGramEmbedding, Qwen4TrainModel
from q4forge.moe_w8a16 import quantize_moe_experts_w8a16
from q4forge.packing import VLMImage, VLMDocument, pack_documents, synthetic_pixel_values

DEV = "cuda"
N_SUBSHARDS = 4


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().flatten()
    b = b.float().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


def _build_mini_vlm() -> tuple[Qwen4TrainModel, object]:
    torch.manual_seed(0)
    cfg = make_mini_vlm_config(vocab_size=4096, num_experts=16, vision_depth=4,
                               ngram_vocab_size_base=1024, num_hidden_layers=4)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen4TrainModel(cfg).to(DEV)
    model.reset_parameters()
    torch.set_default_dtype(prev)
    return model, cfg


def _export_sharded_checkpoint(model: Qwen4TrainModel, cfg, out_dir: Path) -> dict:
    """state_dict del mini-VLM -> checkpoint HF de 3 shards + index + config."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    export = {}

    # Engram: cortes por filas en orden numérico (como el checkpoint real)
    ngram_key = next(k for k in sd if "ngram_embedding.weight" in k)
    ngram_w = sd.pop(ngram_key)
    rows = ngram_w.shape[0] // N_SUBSHARDS
    base = model_key_to_checkpoint_key(ngram_key)
    for i in range(N_SUBSHARDS):
        export[base.replace("ngram_embedding.weight",
                            f"ngram_embedding.shard_{i}.weight")] = ngram_w[i * rows:(i + 1) * rows]

    for k, v in sd.items():
        export[model_key_to_checkpoint_key(k)] = v
    # MTP dummy que el cargador DEBE descartar
    export["mtp.dummy.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)

    shards = [{"name": f"model-0000{i + 1}-of-00003.safetensors", "tensors": {}}
              for i in range(3)]
    items = sorted(export.items())
    for idx, (k, v) in enumerate(items):
        shards[idx % 3]["tensors"][k] = v.contiguous()
    weight_map = {}
    for s in shards:
        for k in s["tensors"]:
            weight_map[k] = s["name"]
        save_file(s["tensors"], str(out_dir / s["name"]))
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    cfg.save_pretrained(str(out_dir))  # config VLM compuesto (text + vision)
    return weight_map


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    """Checkpoint sintético + carga con el loader (una vez por módulo)."""
    out_dir = tmp_path_factory.mktemp("mini_ckpt")
    model, cfg = _build_mini_vlm()
    _export_sharded_checkpoint(model, cfg, out_dir)

    loaded_model = load_qwen4_sharded(out_dir, device=DEV, delete_shards_after_load=True)
    yield out_dir, model, loaded_model
    # libera la GPU para los tests siguientes de la sesión (12 GB compartidos)
    del model, loaded_model
    torch.cuda.empty_cache()


def test_shards_deleted_after_load(loaded):
    out_dir, _model, _loaded = loaded
    remaining = list(out_dir.glob("*.safetensors"))
    assert not remaining, f"los shards no se borraron: {remaining}"


def test_no_meta_or_unfilled_tensors(loaded):
    _out_dir, _model, loaded_model = loaded
    for name, tensor in loaded_model.state_dict(keep_vars=True).items():
        assert not tensor.is_meta, f"{name} quedó en meta"
        assert torch.isfinite(tensor.float()).all() or tensor.dtype == torch.int8, name
    # el mtp.dummy no vive en el modelo
    assert not any("mtp" in n for n, _ in loaded_model.state_dict().items())


def test_forward_backward_parity(loaded):
    """Cargado vs cuantización directa: cosine > 0.9999 (orden exacto del Engram)."""
    _out_dir, model, loaded_model = loaded

    # referencia: el MISMO modelo original cuantizado directamente (experts
    # con el mismo cuantizador; Engram con el cuantizador GPU del loader)
    ref = quantize_moe_experts_w8a16(model)
    ple = ref.layers[1].ple
    emb = ple.ple_embedding
    assert isinstance(emb, NGramEmbedding)
    q, s = quantize_rows_int8_gpu(emb.ngram_embedding.weight.detach().cpu())
    meta = {
        "ngram_size": emb.ngram_size,
        "heads_per_ngram": emb.heads_per_ngram,
        "eos_token_id": emb.eos_token_id,
        "layer_multipliers": emb.layer_multipliers.detach().cpu().to(torch.long),
        "head_vocab_sizes": emb.ngram_heads_vocab_sizes.detach().cpu().to(torch.long),
        "head_offsets": emb.ngram_heads_offsets.detach().cpu().to(torch.long),
    }
    table = Int8CpuEngramTable([q], [s], torch.tensor([0, q.shape[0]]), meta)
    ple.ple_embedding = EngramBackedEmbedding(table)
    ref.engram_prefetcher = None

    # tablas bit-idénticas (orden exacto de filas de los sub-shards)
    assert torch.equal(loaded_model.layers[1].ple.ple_embedding.table.qtables[0], q)
    assert torch.equal(loaded_model.layers[1].ple.ple_embedding.table.scales[0], s)

    cfg = ref.config
    img_id = cfg.vocab_size - 2  # make_mini_vlm_config remapea los ids de visión
    vis_s, vis_e = cfg.vocab_size - 4, cfg.vocab_size - 5
    img = VLMImage(grid_thw=(1, 8, 8), pixel_values=synthetic_pixel_values((1, 8, 8)))
    doc = VLMDocument(input_ids=[vis_s] + [img_id] * 16 + [vis_e] + [200, 25, 26, 999, 300, 12, 13],
                      images=[img])
    doc2 = VLMDocument(input_ids=list(range(50, 90)))
    batch = pack_documents([doc, doc2], image_token_id=img_id).to(DEV)

    loaded_model.qsa_backend = "eager"
    ref.qsa_backend = "eager"
    with torch.no_grad():
        out_l = loaded_model(batch, use_liger=False, return_logits=True)
        out_r = ref(batch, use_liger=False, return_logits=True)
    cos = _cos(out_l.logits, out_r.logits)
    assert cos > 0.9999, f"forward parity: {cos}"
    assert not torch.isnan(out_l.logits).any()

    out_l = loaded_model(batch, use_liger=False, loss_reduction="sum")
    out_l.loss.backward()
    out_r2 = ref(batch, use_liger=False, loss_reduction="sum")
    out_r2.loss.backward()
    g_l = loaded_model.layers[0].mlp.shared_expert.gate_proj.weight.grad
    g_r = ref.layers[0].mlp.shared_expert.gate_proj.weight.grad
    assert g_l is not None and g_r is not None
    gcos = _cos(g_l, g_r)
    assert gcos > 0.9999, f"backward parity: {gcos}"


def test_engram_prefetcher_connected(loaded):
    _out_dir, _model, loaded_model = loaded
    from q4forge.engram_cpu import EngramPrefetcher

    assert isinstance(loaded_model.engram_prefetcher, EngramPrefetcher)
    emb = loaded_model.layers[1].ple.ple_embedding
    assert isinstance(emb, EngramBackedEmbedding)
    assert emb.prefetcher is loaded_model.engram_prefetcher


def test_drop_vision(tmp_path):
    """drop_vision=True: checkpoint sin visual cargado como modelo de texto."""
    out_dir = tmp_path / "mini_ckpt_novis"
    out_dir.mkdir()
    model, cfg = _build_mini_vlm()
    _export_sharded_checkpoint(model, cfg, out_dir)
    loaded_model = load_qwen4_sharded(out_dir, device=DEV, drop_vision=True,
                                      delete_shards_after_load=False)
    assert loaded_model.visual is None
    for name, tensor in loaded_model.state_dict(keep_vars=True).items():
        assert not tensor.is_meta, name
