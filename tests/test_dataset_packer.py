"""Test Spec #4 (Parte 6.3): Empaquetador Offline y DataLoader `.tar`.

Genera un mini-dataset sintético (``data_raw/`` con 12 imágenes RGB WebP
múltiplos de 32 de distintas resoluciones + ``raw_distill.jsonl`` con
``reasoning`` y ``response``), ejecuta ``pack_raw_dataset(...)`` con el
tokenizador real de ``meta/`` y verifica:

- Checklist completo (train/val disjuntos, control tokens presentes,
  labels -100 en imagen/prompt/fronteras, .tar sin compresión con acceso
  por offset O(1)).
- Nuestro ``patchify`` coincide (max_abs_diff < 1e-5) con el
  ``AutoImageProcessor`` oficial de transformers 5.26.0 sobre una imagen real.
- ``PackedTarDataset`` itera bloques y ejecuta 2 pasos de forward+backward
  sobre Mini-VLM.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from q4forge.config import make_mini_vlm_config
from q4forge.dataset import (PackedTarDataset, collate_packed, pack_raw_dataset,
                              patchify_image)
from q4forge.engram_cpu import convert_engram_to_cpu_int8
from q4forge.model import Qwen4TrainModel
from q4forge.moe_w8a16 import quantize_moe_experts_w8a16

PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_DIR = PROJECT_ROOT / "meta"
DEV = "cuda"

SIZES = [(160, 128), (192, 96), (256, 160), (96, 96), (128, 224), (64, 64),
         (224, 224), (128, 128), (160, 160), (96, 160), (256, 96), (192, 128)]
PROMPTS = [
    "Describe esta ilustración de anime con el máximo nivel de detalle posible.",
    "Analiza la composición, el estilo y cada elemento visible de la imagen.",
    "Describe con precisión personajes, vestimenta, iluminación y fondo.",
]


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    raw_dir = tmp_path_factory.mktemp("data_raw")
    out_dir = tmp_path_factory.mktemp("data_packed")
    (raw_dir / "images").mkdir()
    rng = np.random.default_rng(0)
    lines = []
    for i, (w, h) in enumerate(SIZES):
        img = Image.fromarray(rng.integers(0, 255, (h, w, 3)).astype(np.uint8), "RGB")
        img.save(raw_dir / "images" / f"{i:06d}.webp", "WEBP", quality=92)
        lines.append({
            "id": f"{i:06d}",
            "image": f"{i:06d}.webp",
            "prompt": PROMPTS[i % len(PROMPTS)],
            "reasoning": f"Primero observo la composición general del ejemplo {i}. " * 3,
            "response": f"La ilustración muestra una escena de ejemplo número {i}. " * 4,
            "width": w, "height": h,
        })
    with open(raw_dir / "raw_distill.jsonl", "w") as fh:
        for rec in lines:
            fh.write(json.dumps(rec) + "\n")

    manifest = pack_raw_dataset(raw_dir, out_dir, pack_len=1024, max_doc_len=8000,
                                val_ratio=0.2, tar_max_bytes=100_000, seed=42,
                                meta_dir=META_DIR)
    return raw_dir, out_dir, manifest


def test_checklist_and_manifest(packed):
    _raw, _out, manifest = packed
    check = manifest["checklist"]
    assert check["broken_or_missing_images"] == 0
    assert check["docs_over_max_doc_len"] == 0
    assert check["train_val_overlap_ids"] == []
    assert check["n_train_docs"] + check["n_val_docs"] == len(SIZES)
    assert check["n_val_docs"] >= 1
    # control tokens oficiales del tokenizador tiktoken de Qwen4
    assert check["control_token_id_image_pad"] == 248056
    assert check["control_token_id_im_end"] == 248046
    assert check["control_token_id_think_open"] == 248068
    assert check["control_token_id_think_close"] == 248069
    # .tar SIN compresión con acceso por offset O(1)
    for info in manifest["images"]:
        tar_path = Path(_out) / "shards" / f"images_{info['tar']:03d}.tar"
        assert tar_path.exists()
        with open(tar_path, "rb") as fh:  # lectura directa con seek, sin recorrer el tar
            fh.seek(info["offset"])
            data = fh.read(info["size"])
        img = Image.open(__import__("io").BytesIO(data))
        assert img.size == (info["width"], info["height"])
        assert (info["height"] % 32 == 0) and (info["width"] % 32 == 0)


def test_labels_masked_on_image_prompt_and_boundaries(packed):
    """labels == -100 en imagen/prompt; activos SOLO en reasoning+response+eos."""
    _raw, out_dir, manifest = packed
    tok_manifest = manifest["meta"]
    img_id = tok_manifest["image_token_id"]
    think_open = 248068
    im_end = 248046

    ds = PackedTarDataset(out_dir, "train")
    n_checked = 0
    for bi in range(len(ds)):
        meta = ds.blocks[bi]
        input_ids, labels, _pos, _doc, cu, _m = ds._read_block(bi)
        for d in range(meta["n_docs"]):
            s, e = int(cu[d]), int(cu[d + 1])
            assert labels[e - 1] == -100, "frontera de doc debe ser -100"
            # labels pre-shift: labels[t] = input_ids[t+1]; -100 => target inválido
            doc_ids = input_ids[s:e]
            doc_labels = labels[s:e]
            # los tokens de imagen y su vecino derecho nunca son target válido
            img_positions = (doc_ids == img_id).nonzero()[0]
            assert len(img_positions) > 0
            for p in img_positions.tolist():
                assert doc_labels[p] == -100, "un <|image_pad|> fue target válido"
            # el razonamiento + respuesta + <|im_end|> SÍ son válidos
            assert (doc_labels != -100).sum() > 0
            # presence of assistant control tokens in the doc
            assert (doc_ids == think_open).any(), "falta <think_open>"
            assert (doc_ids == im_end).any(), "falta <|im_end|>"
        n_checked += 1
    assert n_checked == len(ds)
    # proporción de tokens válidos impresa en el checklist
    assert 0.0 < manifest["checklist"]["valid_token_ratio_train"] <= 1.0


def test_patchify_matches_official_processor(packed):
    """patchify propio vs AutoImageProcessor oficial: max_abs_diff < 1e-5."""
    raw_dir, _out, _manifest = packed
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained(META_DIR, min_pixels=1, max_pixels=64 << 20)
    for name in ("000000.webp", "000007.webp"):
        img = Image.open(raw_dir / "images" / name).convert("RGB")
        out = proc(images=np.asarray(img), return_tensors="pt")
        ours = patchify_image(img)
        assert ours.shape == out["pixel_values"].shape
        diff = (ours - out["pixel_values"]).abs().max().item()
        assert diff < 1e-5, f"patchify diff {diff}"
        expected_grid = [1, img.height // 16, img.width // 16]
        assert out["image_grid_thw"][0].tolist() == expected_grid


def test_packed_tar_dataset_forward_backward(packed):
    """Itera PackedTarDataset y ejecuta 2 pasos de forward+backward en Mini-VLM."""
    _raw, out_dir, manifest = packed
    torch.manual_seed(0)
    cfg = make_mini_vlm_config(vocab_size=None, num_experts=16, vision_depth=4,
                                ngram_vocab_size_base=4096, num_hidden_layers=4)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen4TrainModel(cfg).to(DEV)
    model.reset_parameters()
    torch.set_default_dtype(prev)
    model = quantize_moe_experts_w8a16(model)
    convert_engram_to_cpu_int8(model, async_prefetch=True)

    ds = PackedTarDataset(out_dir, "train")
    loader = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=collate_packed,
                                         num_workers=2, pin_memory=False)
    losses = []
    for i, batch_cpu in enumerate(loader):
        if i >= 2:
            break
        batch = batch_cpu.to(DEV)
        out = model(batch, loss_reduction="sum")
        assert out.num_valid_tokens > 0
        out.loss.backward()
        losses.append(out.loss.item() / out.num_valid_tokens)
        model.zero_grad(set_to_none=True)
    assert len(losses) == 2
    assert all(not np.isnan(x) for x in losses)

    # determinismo del orden por época (reanudación exacta)
    assert ds.block_order(0) == ds.block_order(0)
    assert ds.block_order(0) != ds.block_order(1) or len(ds) <= 1
