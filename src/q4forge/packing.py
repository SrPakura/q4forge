"""Sequence Packing libre de contaminación entre documentos.

Un ``PackedBatch`` empaqueta N documentos en UNA secuencia 1D (B=1) y lleva
todas las marcas de frontera que los 4 puntos de aislamiento del modelo
necesitan:

- ``cu_seqlens`` (int32)  -> Gated DeltaNet (``fla``) reinicia el estado
  recurrente en cada frontera.
- ``seq_idx`` (int32)     -> conv1d causal (``causal_conv1d_fn``) y n-gramas
  del Engram/PLE tratan cada frontera como inicio de secuencia (relleno EOS).
- ``position_ids``        -> RoPE reinicia en 0,1,2,... en cada documento.
  Con imágenes es ``[3, 1, T]`` (MRoPE 3D): la fila T, H, W se calculan con la
  lógica EXACTA de ``Qwen4MoeModel.get_rope_index`` del oráculo, por documento
  independiente (empezando en 0 en cada documento). Para packs de solo texto se
  mantiene ``[1, T]`` (idéntico a Spec #1).
- ``labels``              -> el último token de cada documento es -100: jamás
  se predice el primer token de doc_{k+1} desde el final de doc_k.

Multimodal (Spec #2): los documentos pueden llevar imágenes
(``VLMDocument``); ``pixel_values`` concatena los parches de todas las
imágenes del pack (orden de aparición) y ``image_grid_thw`` es ``[n, 3]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

IMAGE_TOKEN_ID = 248_056  # <|image_pad|> del checkpoint real


@dataclass
class VLMImage:
    """Una imagen de un documento: grid_thw [t, h, w] y sus parches aplanados.

    ``pixel_values``: ``[t*h*w, in_channels*temporal_patch_size*patch*patch]``
    en el layout del procesador (orden block-major del spatial merge 2x2).
    Si es None se genera sintético con :func:`synthetic_pixel_values`.
    """

    grid_thw: tuple[int, int, int] | torch.Tensor
    pixel_values: torch.Tensor | None = None


@dataclass
class VLMDocument:
    """Documento con imágenes: ``input_ids`` contiene runs de ``image_token_id``.

    Las runs de ``image_token_id`` se consumen en orden, una imagen por run,
    con exactamente ``prod(grid_thw) // merge**2`` tokens por run.
    """

    input_ids: torch.Tensor | list[int]
    images: list[VLMImage] = field(default_factory=list)


def synthetic_pixel_values(
    grid_thw: tuple[int, int, int] | torch.Tensor,
    image_token_id: int = IMAGE_TOKEN_ID,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Parches sintéticos con el layout EXACTO de ``Qwen2VLImageProcessor.patchify``.

    Produces ``[t*h*w, C*temporal*patch*patch]`` en orden block-major del
    spatial merge (la permutación del procesador), para que los parches
    sintéticos de los tests respeten el orden que asumen pos_embed, RoPE axial
    y merger del oráculo.
    """
    t, h, w = [int(x) for x in (grid_thw.tolist() if torch.is_tensor(grid_thw) else grid_thw)]
    patch, merge, temporal, channels = 16, 2, 2, 3
    # Imagen "cruda" [1, C, H*patch, W*patch] -> patchify del procesador
    image = torch.randn(1, channels, h * patch, w * patch, generator=generator, dtype=torch.float32)
    patches = image.reshape(
        1, channels, h // merge, merge, patch, w // merge, merge, patch
    ).permute(0, 2, 5, 3, 6, 1, 4, 7)  # [B, H/2, W/2, mh, mw, C, ph, pw]
    flat = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
        .reshape(t * h * w, channels * temporal * patch * patch)
    )
    return flat.to(dtype)


@dataclass
class PackedBatch:
    """Batch 1D empaquetado: B=1, T = sum(len(doc_i))."""

    input_ids: torch.Tensor  # LongTensor[1, T]
    labels: torch.Tensor  # LongTensor[1, T], -100 en fronteras
    position_ids: torch.Tensor  # LongTensor[1, T] o [3, 1, T] (MRoPE con imágenes)
    doc_ids: torch.Tensor  # IntTensor[T]
    cu_seqlens: torch.Tensor  # IntTensor[num_docs + 1], int32
    seq_idx: torch.Tensor  # IntTensor[1, T], int32
    pixel_values: torch.Tensor | None = None  # [total_patches, C*temp*patch*patch]
    image_grid_thw: torch.Tensor | None = None  # [n_images, 3]

    @property
    def num_docs(self) -> int:
        return int(self.cu_seqlens.numel() - 1)

    @property
    def total_len(self) -> int:
        return int(self.input_ids.shape[1])

    def doc_slice(self, i: int) -> tuple[int, int]:
        """Rango [start, end) del documento i dentro de la secuencia empaquetada."""
        return int(self.cu_seqlens[i]), int(self.cu_seqlens[i + 1])

    def to(self, device: torch.device) -> "PackedBatch":
        return PackedBatch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            position_ids=self.position_ids.to(device),
            doc_ids=self.doc_ids.to(device),
            cu_seqlens=self.cu_seqlens.to(device),
            seq_idx=self.seq_idx.to(device),
            pixel_values=None if self.pixel_values is None else self.pixel_values.to(device),
            image_grid_thw=None if self.image_grid_thw is None else self.image_grid_thw.to(device),
        )


def _doc_mrope_position_ids(
    input_ids_1d: torch.Tensor,
    image_token_id: int,
    grids: list[tuple[int, int, int]],
    spatial_merge_size: int = 2,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Posiciones 3D [3, L] de UN documento, lógica exacta de ``get_rope_index``.

    Runs contiguos de ``image_token_id`` consumen un grid en orden; las runs de
    texto añaden ``arange(len) + current_pos`` en las 3 filas; una run de imagen
    añade ``get_vision_position_ids(current_pos, grid, 1, merge)`` y avanza
    ``current_pos`` en ``max(h, w) // merge``.
    """
    is_image = input_ids_1d == image_token_id
    rows: list[torch.Tensor] = []
    grid_iter = iter(grids)
    current_pos = 0
    n = input_ids_1d.numel()
    t = 0
    while t < n:
        end = t + 1
        while end < n and bool(is_image[end]) == bool(is_image[t]):
            end += 1
        if bool(is_image[t]):
            grid_thw = next(grid_iter)
            gt, gh, gw = grid_thw
            llm_t = gt // 1
            llm_h = gh // spatial_merge_size
            llm_w = gw // spatial_merge_size
            position_temporal = (torch.arange(llm_t, device=device, dtype=torch.long) * 1.0).long()
            position_height = torch.arange(llm_h, device=device) + current_pos
            position_width = torch.arange(llm_w, device=device) + current_pos
            t_grid, h_grid, w_grid = torch.meshgrid(
                position_temporal, position_height, position_width, indexing="ij"
            )
            vision_pos = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
            vision_pos[0] += current_pos  # después del time_interval (1.0)
            rows.append(vision_pos)
            current_pos += max(gh, gw) // spatial_merge_size
        else:
            text_len = end - t
            rows.append(
                torch.arange(text_len, device=device).view(1, -1).expand(3, -1) + current_pos
            )
            current_pos += text_len
        t = end
    return torch.cat(rows, dim=1)


def pack_documents(
    docs: list[torch.Tensor] | list[list[int]] | list[VLMDocument],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.long,
    image_token_id: int = IMAGE_TOKEN_ID,
    spatial_merge_size: int = 2,
) -> PackedBatch:
    """Empaqueta documentos (texto o VLM) en un ``PackedBatch``.

    ``docs`` admite tensores [1, L_i] (o listas de ids) para documentos de solo
    texto y ``VLMDocument`` para documentos con imágenes. Los labels se
    construyen con el shift YA aplicado: ``labels[t] = input_ids[t+1]`` si el
    token t+1 pertenece al mismo documento, y -100 en el último token de cada
    documento.
    """
    tensor_docs: list[torch.Tensor] = []
    doc_grids: list[list[tuple[int, int, int]]] = []
    doc_pixels: list[list[torch.Tensor]] = []
    has_images = False

    for d in docs:
        if isinstance(d, VLMDocument):
            t = d.input_ids if isinstance(d.input_ids, torch.Tensor) else torch.tensor([d.input_ids], dtype=dtype)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            assert t.shape[0] == 1
            tensor_docs.append(t.to(dtype=dtype))
            grids = [tuple(int(x) for x in img.grid_thw) for img in d.images]
            _validate_image_runs(t[0], image_token_id, grids, spatial_merge_size)
            pixels = []
            for img in d.images:
                if img.pixel_values is None:
                    img.pixel_values = synthetic_pixel_values(img.grid_thw)
                pixels.append(img.pixel_values)
            doc_grids.append(grids)
            doc_pixels.append(pixels)
            has_images = has_images or bool(len(grids) > 0)
        else:
            t = d if isinstance(d, torch.Tensor) else torch.tensor([d], dtype=dtype)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            assert t.shape[0] == 1, "pack_documents espera documentos de batch 1"
            tensor_docs.append(t.to(dtype=dtype))
            doc_grids.append([])
            doc_pixels.append([])

    lengths = [int(d.shape[1]) for d in tensor_docs]
    total = sum(lengths)
    num_docs = len(tensor_docs)

    input_ids = torch.cat(tensor_docs, dim=1).to(device)

    doc_ids = torch.empty(total, dtype=torch.int32, device=device)
    labels = torch.full((1, total), -100, dtype=torch.long, device=device)
    cu_seqlens = torch.zeros(num_docs + 1, dtype=torch.int32, device=device)

    if has_images:
        position_ids = torch.empty((3, 1, total), dtype=torch.long, device=device)
    else:
        position_ids = torch.empty((1, total), dtype=torch.long, device=device)

    start = 0
    for i, d in enumerate(tensor_docs):
        length = lengths[i]
        doc_ids[start : start + length] = i
        # label[t] = token t+1 del MISMO documento; -100 en el último token del doc
        labels[0, start : start + length - 1] = input_ids[0, start + 1 : start + length]
        cu_seqlens[i + 1] = start + length

        if has_images:
            mrope = _doc_mrope_position_ids(
                input_ids[0, start : start + length].cpu(),
                image_token_id,
                doc_grids[i],
                spatial_merge_size=spatial_merge_size,
                device=device,
            ).to(device)
            assert mrope.shape == (3, length), f"MRoPE {mrope.shape} != (3, {length})"
            position_ids[:, 0, start : start + length] = mrope
        else:
            position_ids[0, start : start + length] = torch.arange(length, device=device)
        start += length

    seq_idx = doc_ids.unsqueeze(0)

    pixel_values = None
    image_grid_thw = None
    if has_images:
        pixel_values = torch.cat([p for pixels in doc_pixels for p in pixels], dim=0).to(device)
        image_grid_thw = torch.tensor(
            [g for grids in doc_grids for g in grids], dtype=torch.long, device=device
        )

    return PackedBatch(
        input_ids=input_ids,
        labels=labels,
        position_ids=position_ids,
        doc_ids=doc_ids,
        cu_seqlens=cu_seqlens,
        seq_idx=seq_idx,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )


def _validate_image_runs(
    input_ids_1d: torch.Tensor,
    image_token_id: int,
    grids: list[tuple[int, int, int]],
    spatial_merge_size: int,
) -> None:
    """Verifica que cada run de image tokens consume un grid con el tamaño exacto."""
    is_image = input_ids_1d == image_token_id
    runs: list[tuple[int, int]] = []
    t, n = 0, input_ids_1d.numel()
    while t < n:
        if bool(is_image[t]):
            end = t + 1
            while end < n and bool(is_image[end]):
                end += 1
            runs.append((t, end))
            t = end
        else:
            t += 1
    assert len(runs) == len(grids), (
        f"número de runs de image_token ({len(runs)}) != número de imágenes ({len(grids)})"
    )
    for (s, e), (gt, gh, gw) in zip(runs, grids):
        expected = (gt * gh * gw) // (spatial_merge_size**2)
        assert e - s == expected, (
            f"run de image tokens de tamaño {e - s} != {(gt, gh, gw)} -> {expected}"
        )
