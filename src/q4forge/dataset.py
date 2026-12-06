"""Empaquetador Offline y DataLoader `.tar` (Spec #4, Parte 2).

Implementa exactamente ``dataset_arqui.md``:

- :func:`pack_raw_dataset`: lee ``data_raw/raw_distill.jsonl`` + ``data_raw/images/``,
  tokeniza con el tokenizador oficial ``tiktoken`` de Qwen4
  (``trust_remote_code=True``) vía el protocolo ``Qwen4ChatEncoder``
  (control tokens nativos exactos, sin inyección manual), expande
  ``(H//32)*(W//32)`` tokens ``<|image_pad|>``, construye ``labels`` con -100
  en system/user/imagen/fronteras (activos SOLO en reasoning + response +
  cierre del assistant), calcula los ``position_ids`` 3D de MRoPE con la
  lógica verificada de ``packing.py``, divide train/val (98/2 determinista),
  empaqueta con Best-Fit Decreasing a bloques de ``pack_len`` y escribe
  ``train_packed.bin``/``val_packed.bin`` + ``.tar`` SIN compresión con
  acceso por offset O(1) + ``manifest.json``.
- :class:`PackedTarDataset` + :func:`collate_packed`: lectura de bloques vía
  seek directo, imágenes decodificadas desde el ``.tar`` por
  ``(tar_file, byte_offset, byte_size)`` en workers paralelos y ``patchify``
  bit-exacto con ``Qwen2VLImageProcessor`` (múltiplos de 32 -> cero
  reescalado).
"""

from __future__ import annotations

import importlib.util
import io
import json
import random
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .packing import PackedBatch, _doc_mrope_position_ids

DEFAULT_META_DIR = Path(__file__).resolve().parents[2] / "meta"

# Layout del patchify oficial (verificado bit-exacto contra
# transformers 5.26.0 Qwen2VLImageProcessor; max_abs_diff 0.0).
PATCH_SIZE = 16
MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
PATCH_DIM = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE  # 1536
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5

_INT32 = np.int32


# ---------------------------------------------------------------------------
# Tokenizador oficial (tiktoken) + protocolo de chat Qwen4
# ---------------------------------------------------------------------------
def load_qwen4_tokenizer(meta_dir: str | Path = DEFAULT_META_DIR):
    """``Qwen4Tokenizer`` oficial (tiktoken, trust_remote_code=True)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)


def load_chat_encoder(tok, meta_dir: str | Path = DEFAULT_META_DIR):
    """``Qwen4ChatEncoder`` del protocolo Qwen4 (segmentos con flags trainable)."""
    import sys

    encoding_path = Path(meta_dir) / "encoding_qwen4.py"
    spec = importlib.util.spec_from_file_location("q4forge_encoding_qwen4", encoding_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Qwen4ChatEncoder(tok)


def render_training_example(enc, tok, prompt: str, reasoning: str, response: str,
                            image_tokens: int):
    """Un ejemplo -> (input_ids, labels del protocolo, n_control_tokens).

    Turno system con la instrucción oficial "Reasoning effort is set to
    high." (la inyecta el protocolo en cuanto el thinking está activo; es
    EXACTAMENTE lo que el modelo verá en inferencia, NO trainable) + turno
    user (imagen + prompt, NO trainable) + turno assistant con ``reasoning``
    + ``response`` (TRAINABLE). ``image_tokens`` expande el ``<|image_pad|>``
    a ``(H//32)*(W//32)`` tokens.
    """
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": response}],
            "reasoning": reasoning,
        },
    ]
    segments = enc.encode(messages)  # defaults del protocolo: thinking on, effort high

    input_ids: list[int] = []
    labels: list[int] = []
    for seg in segments:
        toks = tok.tokenize_segment(seg.text, allow_special=seg.allow_special)
        if seg.tag.endswith("/image"):
            # <|vision_start|><|image_pad|><|vision_end|> -> expandir el pad
            assert len(toks) == 3 and image_tokens >= 1, f"segmento imagen inesperado: {toks}"
            expanded = [toks[0]] + [toks[1]] * image_tokens + [toks[2]]
            input_ids.extend(expanded)
            labels.extend([-100] * len(expanded))
        else:
            input_ids.extend(toks)
            labels.extend(toks if seg.trainable else [-100] * len(toks))
    return input_ids, labels


# ---------------------------------------------------------------------------
# Patchify bit-exacto con Qwen2VLImageProcessor
# ---------------------------------------------------------------------------
def patchify_image(img: "Image.Image") -> torch.Tensor:
    """PIL RGB -> ``[gh*gw, 1536]`` float32 (layout block-major del procesador).

    Réplica exacta de ``Qwen2VLImageProcessor.patchify`` (mismo
    reshape/permute/expand) con normalización ``(x/255 - mean)/std``.
    """
    arr = torch.from_numpy(np.asarray(img, dtype=np.uint8)).float()  # [H, W, 3]
    if arr.shape[0] % 32 != 0 or arr.shape[1] % 32 != 0:
        raise ValueError(f"patchify_image: {arr.shape} no es múltiplo de 32")
    x = (arr / 255.0 - IMAGE_MEAN) / IMAGE_STD  # [H, W, C]
    x = x.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
    _, c, height, width = x.shape
    gh, gw = height // PATCH_SIZE, width // PATCH_SIZE
    patches = x.reshape(
        1, c, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE,
        gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE,
    )
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, TEMPORAL_PATCH_SIZE, -1, -1)
        .reshape(gh * gw, c * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE)
    )
    return flat.contiguous()


# ---------------------------------------------------------------------------
# Empaquetador offline
# ---------------------------------------------------------------------------
def _best_fit_decreasing(lengths: list[int], pack_len: int) -> list[list[int]]:
    """Best-Fit Decreasing: índices de docs por bloque (bloques <= pack_len)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    bins: list[list[int]] = []
    remaining: list[int] = []
    for i in order:
        length = lengths[i]
        best = -1
        best_rem = pack_len + 1
        for b, rem in enumerate(remaining):
            if rem >= length and rem - length < best_rem:
                best, best_rem = b, rem - length
        if best < 0:
            bins.append([i])
            remaining.append(pack_len - length)
        else:
            bins[best].append(i)
            remaining[best] -= length
    return bins


class _TarWriter:
    """Escritor de `.tar` SIN compresión con registro de offsets O(1)."""

    def __init__(self, out_dir: Path, prefix: str, max_bytes: int):
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_bytes = max_bytes
        self.tar_index = -1
        self.tar = None
        self.bytes_written = 0
        self.entries: list[dict] = []

    def _roll(self):
        if self.tar is not None:
            self.tar.close()
        self.tar_index += 1
        path = self.out_dir / "shards" / f"{self.prefix}_{self.tar_index:03d}.tar"
        self.tar = tarfile.open(name=str(path), mode="w")
        self.bytes_written = 0

    def add(self, name: str, data: bytes) -> dict:
        if self.tar is None or self.bytes_written + len(data) > self.max_bytes:
            self._roll()
        header_offset = self.tar.offset  # addfile no fija offset_data al escribir
        info = tarfile.TarInfo(name)
        info.size = len(data)
        self.tar.addfile(info, io.BytesIO(data))
        offset_data = header_offset + tarfile.BLOCKSIZE  # tras la cabecera de 512 B
        self.bytes_written = offset_data + info.size
        return {"tar": self.tar_index, "offset": offset_data, "size": info.size}

    def close(self):
        if self.tar is not None:
            self.tar.close()
            self.tar = None


def pack_raw_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    pack_len: int = 16384,
    max_doc_len: int = 8000,
    val_ratio: float = 0.02,
    tar_max_bytes: int = 1_500_000_000,
    seed: int = 42,
    meta_dir: str | Path = DEFAULT_META_DIR,
    min_pixels: int = 0,
    max_pixels: int = 4_090_000 * 4,
    verbose: bool = True,
) -> dict:
    """Empaqueta ``data_raw/`` -> ``data_packed/`` (ver ``dataset_arqui.md``).

    Devuelve el checklist de verificación (también impreso).
    """
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)

    tok = load_qwen4_tokenizer(meta_dir)
    enc = load_chat_encoder(tok, meta_dir)
    image_token_id = tok.convert_tokens_to_ids("<|image_pad|>")

    # --- lectura de raw_distill.jsonl -----------------------------------
    records = []
    with open(raw_dir / "raw_distill.jsonl") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    images_meta: list[dict] = []
    image_index: dict[str, int] = {}
    docs: list[dict] = []
    discarded_too_long: list[str] = []
    discarded_image: list[str] = []
    converted_rgb = 0

    writer = _TarWriter(out_dir, "images", tar_max_bytes)

    def process_record(rec):
        rec_id = str(rec["id"])
        img_path = raw_dir / "images" / rec["image"]
        if not img_path.exists():
            discarded_image.append(rec_id)
            return
        raw_bytes = img_path.read_bytes()
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            width, height = img.size
            mode = img.mode
            img.verify()
        except Exception:
            discarded_image.append(rec_id)
            return
        if mode != "RGB":
            converted_rgb += 1
        if width % 32 != 0 or height % 32 != 0:
            discarded_image.append(rec_id)
            return
        if min_pixels and width * height < min_pixels:
            discarded_image.append(rec_id)
            return
        if width * height > max_pixels:
            discarded_image.append(rec_id)
            return

        grid_tokens = (height // 32) * (width // 32)
        input_ids, enc_labels = render_training_example(
            enc, tok, rec["prompt"], rec.get("reasoning", ""), rec["response"], grid_tokens
        )
        if len(input_ids) > max_doc_len:
            discarded_too_long.append(rec_id)
            return
        if rec_id not in image_index:
            entry = writer.add(rec["image"], raw_bytes)
            entry.update({"id": rec_id, "width": width, "height": height,
                          "grid_thw": [1, height // 16, width // 16]})
            image_index[rec_id] = len(images_meta)
            images_meta.append(entry)
        grid = (1, height // 16, width // 16)
        pos = _doc_mrope_position_ids(
            torch.tensor(input_ids, dtype=torch.long), image_token_id, [grid]
        )
        docs.append({
            "id": rec_id,
            "image_idx": image_index[rec_id],
            "grid": grid,
            "input_ids": input_ids,
            "enc_labels": enc_labels,
            "position_ids": pos.numpy().astype(_INT32),
            "length": len(input_ids),
        })

    for rec in records:
        process_record(rec)
    writer.close()

    # --- split train/val determinista ------------------------------------
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    n_val = int(round(len(docs) * val_ratio))
    if len(docs) >= 2:
        n_val = max(1, n_val)
    val_set = set(order[:n_val])
    train_idx = [i for i in range(len(docs)) if i not in val_set]
    val_idx = sorted(val_set)
    train_ids = [docs[i]["id"] for i in train_idx]
    val_ids = [docs[i]["id"] for i in val_idx]

    # --- empaquetado Best-Fit Decreasing por split ------------------------
    manifest_blocks: dict[str, list] = {}
    bin_paths = {}
    for split, indices in (("train", train_idx), ("val", val_idx)):
        if not indices:
            manifest_blocks[split] = []
            continue
        lengths = [docs[i]["length"] for i in indices]
        bins = _best_fit_decreasing(lengths, pack_len)
        bin_path = out_dir / f"{split}_packed.bin"
        bin_paths[split] = bin_path
        blocks_meta = []
        with open(bin_path, "wb") as out:
            for bin_docs in bins:
                block_docs = [indices[i] for i in bin_docs]
                meta = _write_block(out, docs, block_docs)
                blocks_meta.append(meta)
        manifest_blocks[split] = blocks_meta

    # --- checklist ---------------------------------------------------------
    checklist = _build_checklist(docs, manifest_blocks, discarded_too_long,
                                 discarded_image, tok, image_token_id,
                                 train_ids, val_ids)
    total_tokens = sum(b["T"] for b in manifest_blocks.get("train", [])) + \
        sum(b["T"] for b in manifest_blocks.get("val", []))
    valid_tokens = sum(b["valid_tokens"] for b in manifest_blocks.get("train", [])) + \
        sum(b["valid_tokens"] for b in manifest_blocks.get("val", []))
    manifest = {
        "meta": {
            "pack_len": pack_len,
            "max_doc_len": max_doc_len,
            "val_ratio": val_ratio,
            "seed": seed,
            "image_token_id": int(image_token_id),
            "eos_token_id": int(tok.eos_token_id),
            "n_docs": len(docs),
            "total_tokens": total_tokens,
            "valid_tokens": valid_tokens,
            "image_mean": IMAGE_MEAN,
            "image_std": IMAGE_STD,
            "patch_size": PATCH_SIZE,
            "merge_size": MERGE_SIZE,
            "temporal_patch_size": TEMPORAL_PATCH_SIZE,
        },
        "images": images_meta,
        "blocks": manifest_blocks,
        "checklist": checklist,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    if verbose:
        print(f"[pack] docs: {len(docs)} (descartados: {len(discarded_too_long)} > max_doc_len, "
              f"{len(discarded_image)} con imagen inválida) | imágenes: {len(images_meta)} en "
              f"{writer.tar_index + 1} tar")
        print(f"[pack] train blocks: {len(manifest_blocks.get('train', []))} | "
              f"val blocks: {len(manifest_blocks.get('val', []))}")
        print(f"[pack] tokens: {total_tokens} | válidos: {valid_tokens} "
              f"({100.0 * valid_tokens / max(total_tokens, 1):.1f}%)")
        for key, value in checklist.items():
            print(f"[checklist] {key}: {value}")
    return manifest


def _shift_labels(input_ids: list[int], enc_labels: list[int], doc_len: int) -> np.ndarray:
    """labels del protocolo (alineados a posición) -> labels con shift YA aplicado.

    ``labels[t] = input_ids[t+1]`` si el token ``t+1`` es entrenable; -100 en
    el último token del doc (aislamiento causal tras shift).
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    enc = np.asarray(enc_labels, dtype=np.int64)
    targets = np.where(enc[1:] != -100, ids[1:], np.int64(-100))
    return np.concatenate([targets, np.asarray([-100], dtype=np.int64)])


def _write_block(out_fh, docs: list[dict], block_docs: list[int]):
    """Escribe un bloque empaquetado al .bin y devuelve sus metadatos."""
    input_ids_parts, labels_parts, pos_parts = [], [], []
    doc_ids, cu_seqlens, image_ids = [], [0], []
    start = 0
    for local_idx, doc_i in enumerate(block_docs):
        d = docs[doc_i]
        length = d["length"]
        input_ids_parts.append(np.asarray(d["input_ids"], dtype=_INT32))
        labels_parts.append(_shift_labels(d["input_ids"], d["enc_labels"], length))
        pos_parts.append(d["position_ids"])
        doc_ids.append(np.full(length, local_idx, dtype=_INT32))
        cu_seqlens.append(start + length)
        image_ids.append(d["image_idx"])
        start += length
    input_ids = np.concatenate(input_ids_parts)
    labels = np.concatenate(labels_parts)
    position_ids = np.concatenate(pos_parts, axis=1)  # [3, T]
    doc_ids_arr = np.concatenate(doc_ids)
    n_docs = len(block_docs)
    t = int(input_ids.shape[0])

    offset = out_fh.tell()
    out_fh.write(np.asarray([t, n_docs, len(image_ids)], dtype=_INT32).tobytes())
    out_fh.write(input_ids.tobytes())
    out_fh.write(labels.astype(_INT32).tobytes())
    out_fh.write(position_ids.tobytes())
    out_fh.write(doc_ids_arr.tobytes())
    out_fh.write(np.asarray(cu_seqlens, dtype=_INT32).tobytes())
    valid_tokens = int((labels != -100).sum())
    meta = {
        "offset": offset,
        "T": t,
        "n_docs": n_docs,
        "n_images": len(image_ids),
        "valid_tokens": valid_tokens,
        "image_ids": image_ids,
    }
    return meta


def _build_checklist(docs, manifest_blocks, discarded_too_long, discarded_image,
                    tok, image_token_id, train_ids, val_ids) -> dict:
    overlap = sorted(set(train_ids) & set(val_ids))
    valid = sum(b["valid_tokens"] for b in manifest_blocks.get("train", []))
    total = sum(b["T"] for b in manifest_blocks.get("train", []))
    return {
        "broken_or_missing_images": len(discarded_image),
        "docs_over_max_doc_len": len(discarded_too_long),
        "train_val_overlap_ids": overlap,
        "n_train_docs": len(train_ids),
        "n_val_docs": len(val_ids),
        "valid_token_ratio_train": round(valid / max(total, 1), 4),
        "control_token_id_image_pad": int(image_token_id),
        "control_token_id_im_end": int(tok.convert_tokens_to_ids("<|im_end|>")),
        "control_token_id_think_open": int(tok.convert_tokens_to_ids("\x3cthink\x3e")),
        "control_token_id_think_close": int(tok.convert_tokens_to_ids("\x3c/think\x3e")),
    }


# ---------------------------------------------------------------------------
# DataLoader: PackedTarDataset
# ---------------------------------------------------------------------------
class PackedTarDataset(torch.utils.data.Dataset):
    """Bloques empaquetados con imágenes leídas del `.tar` por offset O(1).

    Determinista por ``(epoch, step_idx)``: :func:`block_order` devuelve la
    permutación fija de bloques de cada época (reanudación exacta).
    """

    def __init__(self, data_dir: str | Path, split: str = "train"):
        self.data_dir = Path(data_dir)
        self.split = split
        manifest = json.loads((self.data_dir / "manifest.json").read_text())
        self.manifest = manifest
        self.blocks = manifest["blocks"][split]
        self.images = manifest["images"]
        self.bin_path = self.data_dir / f"{split}_packed.bin"
        self.image_token_id = manifest["meta"]["image_token_id"]

    def __len__(self) -> int:
        return len(self.blocks)

    def block_order(self, epoch: int) -> list[int]:
        """Permutación determinista de bloques para la época dada."""
        rng = random.Random(self.manifest["meta"]["seed"] + 10_000 * epoch)
        order = list(range(len(self.blocks)))
        rng.shuffle(order)
        return order

    def _read_block(self, block_idx: int):
        meta = self.blocks[block_idx]
        with open(self.bin_path, "rb") as fh:
            fh.seek(meta["offset"])
            header = np.frombuffer(fh.read(12), dtype=_INT32)
            t, n_docs, n_images = [int(x) for x in header]
            input_ids = np.frombuffer(fh.read(4 * t), dtype=_INT32).astype(np.int64)
            labels = np.frombuffer(fh.read(4 * t), dtype=_INT32).astype(np.int64)
            position_ids = np.frombuffer(fh.read(12 * t), dtype=_INT32).reshape(3, t)
            doc_ids = np.frombuffer(fh.read(4 * t), dtype=_INT32)
            cu_seqlens = np.frombuffer(fh.read(4 * (n_docs + 1)), dtype=_INT32)
        return input_ids, labels, position_ids, doc_ids, cu_seqlens, meta

    def _load_images(self, meta):
        pixels = []
        grids = []
        for image_idx in meta["image_ids"]:
            info = self.images[image_idx]
            tar_path = self.data_dir / "shards" / f"images_{info['tar']:03d}.tar"
            with open(tar_path, "rb") as fh:
                fh.seek(info["offset"])
                data = fh.read(info["size"])
            img = Image.open(io.BytesIO(data)).convert("RGB")
            if img.size != (info["width"], info["height"]):
                img = img.resize((info["width"], info["height"]))
            pixels.append(patchify_image(img))
            grids.append(info["grid_thw"])
        pixel_values = torch.cat(pixels, dim=0) if pixels else None
        image_grid_thw = torch.tensor(grids, dtype=torch.long) if grids else None
        return pixel_values, image_grid_thw

    def __getitem__(self, block_idx: int) -> PackedBatch:
        input_ids, labels, position_ids, doc_ids, cu_seqlens, meta = self._read_block(block_idx)
        pixel_values, image_grid_thw = self._load_images(meta)
        return PackedBatch(
            input_ids=torch.from_numpy(input_ids).unsqueeze(0),
            labels=torch.from_numpy(labels).unsqueeze(0),
            position_ids=torch.from_numpy(position_ids.copy()).unsqueeze(1),
            doc_ids=torch.from_numpy(doc_ids.copy()),
            cu_seqlens=torch.from_numpy(cu_seqlens.copy()),
            seq_idx=torch.from_numpy(doc_ids.copy()).unsqueeze(0),
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )


def collate_packed(batch: list[PackedBatch]) -> PackedBatch:
    """Los bloques ya son batches B=1 completos: pasa el primero tal cual."""
    assert len(batch) == 1, "collate_packed espera batch_size=1"
    return batch[0]


# ---------------------------------------------------------------------------
# CLI: q4forge-pack
# ---------------------------------------------------------------------------
def pack_cli(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="q4forge-pack",
                                 description="Empaqueta data_raw/ -> data_packed/ (dataset_arqui.md)")
    p.add_argument("--raw-dir", required=True, help="data_raw/ con raw_distill.jsonl + images/")
    p.add_argument("--out-dir", required=True, help="data_packed/ de salida")
    p.add_argument("--pack-len", type=int, default=16384, choices=[12288, 16384])
    p.add_argument("--max-doc-len", type=int, default=8000)
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--tar-max-bytes", type=int, default=1_500_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--meta-dir", default=str(DEFAULT_META_DIR),
                   help="directorio con el tokenizador oficial (tiktoken.model)")
    args = p.parse_args(argv)
    pack_raw_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        pack_len=args.pack_len,
        max_doc_len=args.max_doc_len,
        val_ratio=args.val_ratio,
        tar_max_bytes=args.tar_max_bytes,
        seed=args.seed,
        meta_dir=args.meta_dir,
    )


if __name__ == "__main__":
    pack_cli()
