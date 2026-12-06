"""Engram INT8 en RAM CPU con Prefetch Asíncrono (Spec #3, Parte 2).

``layers.1.ple.ple_embedding.ngram_embedding`` cuantizada a INT8 simétrico
per-row en RAM del host (0 bytes de VRAM), con:

- :class:`Int8CpuEngramTable`: tabla ``[rows, head_dim]`` en int8 + escalas
  per-row en fp16, en RAM CPU. Soporta 1 tabla unificada (Mini-Qwen4) o
  varios sub-shards lógicos (los 128 del modelo real: 160.003.584 filas de
  dim 128 -> 19,07 GiB int8 + ~305 MiB de escalas fp16).
- :class:`EngramPrefetcher`: hash n-grama en CPU (respetando el aislamiento
  EXACTO por ``doc_ids`` de Spec #1) + lookup vectorizado sobre la tabla
  int8 + dequantización + copia H2D NO bloqueante en un stream CUDA
  dedicado, con búferes *pinned* reutilizables y un anillo de 3 búferes GPU
  (solapa el lookup del micro-batch ``t+1`` con la GPU del paso ``t`` vía
  ``ThreadPoolExecutor(max_workers=1)``).
- :func:`convert_engram_to_cpu_int8`: convierte el Engram de un
  ``Qwen4TrainModel`` in-situ y registra el prefetcher en el modelo; el
  forward lanza el prefetch antes de la capa 0 y ``layers.1.ple`` consume
  el tensor ya en GPU (sin gradiente hacia la tabla congelada).
"""

from __future__ import annotations

import torch
from torch import nn


# ---------------------------------------------------------------------------

# Cuantización INT8 per-row por chunks en GPU (Spec #4: la usa el cargador
# shard-by-shard para los 128 sub-shards del Engram real, ~segundos para 20B
# params; y la usan los tests como referencia bit-identica).
def quantize_rows_int8_gpu(weight: torch.Tensor, chunk_rows: int = 262_144):
    """``[R, D]`` bf16/fp32 (CPU o GPU) -> ``(int8 [R, D], fp16 [R])`` per-row.

    Cuantiza por chunks en GPU (si hay CUDA) con la MISMA matemática que
    ``Int8CpuEngramTable._quantize_rows``: escala = amax(|W|, dim=-1)/127,
    redondeo y clamp a [-127, 127].
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, dim = weight.shape
    q = torch.empty(rows, dim, dtype=torch.int8)
    s = torch.empty(rows, dtype=torch.float16)
    for a in range(0, rows, chunk_rows):
        b = min(a + chunk_rows, rows)
        w = weight[a:b].to(device=device).float()
        scale = w.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
        q[a:b] = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).cpu()
        s[a:b] = scale.to(torch.float16).cpu()
        del w, scale
    return q, s


# ---------------------------------------------------------------------------
# Tabla INT8 en RAM del host
# ---------------------------------------------------------------------------
class Int8CpuEngramTable:
    """Tabla n-grama INT8 per-row en RAM CPU (+ escalas fp16).

    - ``qtables``: lista de tensores int8 ``[rows_i, head_dim]`` en CPU
      (1 entrada = tabla unificada; N entradas = sub-shards del modelo real).
    - ``scales``: lista de tensores fp16 ``[rows_i]``.
    - Metadatos del hash n-grama copiados del ``NGramEmbedding`` original
      (multiplicadores deterministas del oráculo + vocab/offset por cabeza).
    """

    def __init__(self, qtables: list[torch.Tensor], scales: list[torch.Tensor],
                 shard_row_offsets: torch.Tensor, metadata: dict):
        assert len(qtables) == len(scales) == shard_row_offsets.numel() - 1
        # La tabla vive en RAM paginable (NO pinned: en el modelo real son
        # 19 GiB no intercambiables). Solo el búfer de salida del prefetcher
        # es pinned.
        self.qtables = [q.to("cpu") for q in qtables]
        self.scales = [s.to("cpu") for s in scales]
        self.shard_row_offsets = shard_row_offsets.to(torch.long)
        self.metadata = metadata
        self.head_dim = qtables[0].shape[1]
        self.total_rows = int(shard_row_offsets[-1].item())

    # -- construcción -------------------------------------------------------
    @classmethod
    def from_bf16_module(cls, ngram_embedding: nn.Module) -> "Int8CpuEngramTable":
        """Convierte un ``NGramEmbedding`` (bf16, GPU o CPU) a tabla INT8 CPU."""
        weight = ngram_embedding.ngram_embedding.weight.detach()
        qtable, scales = cls._quantize_rows(weight.to("cpu"))
        meta = {
            "ngram_size": ngram_embedding.ngram_size,
            "heads_per_ngram": ngram_embedding.heads_per_ngram,
            "eos_token_id": ngram_embedding.eos_token_id,
            "layer_multipliers": ngram_embedding.layer_multipliers.detach().to("cpu").to(torch.long),
            "head_vocab_sizes": ngram_embedding.ngram_heads_vocab_sizes.detach().to("cpu").to(torch.long),
            "head_offsets": ngram_embedding.ngram_heads_offsets.detach().to("cpu").to(torch.long),
        }
        offsets = torch.tensor([0, weight.shape[0]], dtype=torch.long)
        table = cls([qtable], [scales], offsets, meta)
        # liberar la tabla original (GPU y RAM)
        ngram_embedding.ngram_embedding.weight.data = torch.empty(0)
        return table

    @staticmethod
    def _quantize_rows(weight: torch.Tensor, chunk: int = 1 << 16):
        """``[R, D]`` bf16/fp32 -> ``(int8 [R, D], fp16 [R])`` per-row simétrico."""
        rows = weight.shape[0]
        q = torch.empty(rows, weight.shape[1], dtype=torch.int8)
        s = torch.empty(rows, dtype=torch.float16)
        for a in range(0, rows, chunk):
            b = min(a + chunk, rows)
            w = weight[a:b].float()
            scale = w.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
            q[a:b] = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            s[a:b] = scale.to(torch.float16)
        return q, s

    # -- hash n-grama (CPU; aislamiento EXACTO por doc_ids, Spec #1) ---------
    def compute_ngram_ids(self, input_ids: torch.Tensor, doc_starts: torch.Tensor) -> torch.Tensor:
        """``input_ids [1, T]``, ``doc_starts [1, T]`` (CPU) -> ids ``[T, H]``."""
        assert input_ids.device.type == "cpu" and doc_starts.device.type == "cpu"
        meta = self.metadata
        ngram_size = meta["ngram_size"]
        heads_per_ngram = meta["heads_per_ngram"]
        eos = meta["eos_token_id"]

        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len)
        token_ids = input_ids[0].long()

        # Réplica exacta de _shift_ignore_crossing del NGramEmbedding (Spec #1).
        eos_positions = torch.where(token_ids == eos, positions, -1)
        prev_eos_incl = torch.cummax(eos_positions, dim=0).values
        prev_eos = torch.cat([eos_positions.new_full((1,), -1), prev_eos_incl[:-1]])
        seg_start = torch.maximum(prev_eos + 1, doc_starts[0].long())

        shifted = []
        for shift in range(ngram_size):
            src = positions - shift
            gather = src.clamp_min(0)
            tok = token_ids[gather]
            valid = ((positions - seg_start) >= shift) & (src >= 0)
            shifted.append(torch.where(valid, tok, torch.full_like(tok, eos)))

        blocks = []
        for ngram in range(2, ngram_size + 1):
            a = (ngram - 2) * heads_per_ngram
            b = a + heads_per_ngram
            mixed = shifted[0] * meta["layer_multipliers"][0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * meta["layer_multipliers"][pos])
            sizes = meta["head_vocab_sizes"][a:b]
            offsets = meta["head_offsets"][a:b]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes.view(1, -1))
            blocks.append(ids + offsets.view(1, -1))
        return torch.cat(blocks, dim=-1)  # [T, H]

    # -- lookup vectorizado --------------------------------------------------
    def lookup(self, ngram_ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """``ids [T, H]`` (CPU) -> embeddings bf16 ``[1, T, H*D]`` en ``out`` (CPU).

        ``out`` debe ser un tensor CPU (idealmente pinned) de forma
        ``[1, T, H*head_dim]`` en bfloat16; se reutiliza sin re-allocs.
        """
        assert ngram_ids.device.type == "cpu"
        t_len, heads = ngram_ids.shape
        flat = ngram_ids.reshape(-1).long()  # [T*H]
        emb_parts = []
        if len(self.qtables) == 1:
            q = self.qtables[0].index_select(0, flat).to(torch.float32)  # [T*H, D]
            q *= self.scales[0].index_select(0, flat).unsqueeze(-1).float()
            emb_parts.append(q)
        else:
            # Varios sub-shards: mapear id -> shard por rangos de filas.
            shard_idx = torch.searchsorted(self.shard_row_offsets, flat, right=True) - 1
            for i, (qt, st) in enumerate(zip(self.qtables, self.scales)):
                mask = shard_idx == i
                if not bool(mask.any()):
                    continue
                local = flat[mask] - int(self.shard_row_offsets[i].item())
                q = qt.index_select(0, local).to(torch.float32)
                q *= st.index_select(0, local).unsqueeze(-1).float()
                emb_parts.append((mask, q))
        if len(self.qtables) == 1:
            emb = emb_parts[0]
        else:
            emb = torch.empty(flat.shape[0], self.head_dim, dtype=torch.float32)
            for mask, q in emb_parts:
                emb[mask] = q
        out_ = out.view(t_len * heads, -1)
        out_.copy_(emb.to(torch.bfloat16).view_as(out_))
        return out


# ---------------------------------------------------------------------------
# Prefetcher asíncrono
# ---------------------------------------------------------------------------
class EngramPrefetcher:
    """Lookup CPU + H2D asíncrono en stream dedicado para el Engram INT8.

    Flujo por paso:
      1. ``stage_and_launch(input_ids_gpu, cu_seqlens_gpu)`` (o ``launch`` con
         tensores ya en CPU): copia D2H no bloqueante a búferes pinned + evento,
         y (modo asíncrono) encola en un ``ThreadPoolExecutor(1)`` el hash +
         lookup CPU del paso, que termina lanzando la copia H2D no bloqueante
         en ``self.copy_stream`` sobre un anillo de 3 búferes GPU.
      2. ``consume()`` al entrar en ``layers.1.ple``:
         ``current_stream().wait_stream(copy_stream)`` y devuelve el tensor
         GPU ``[1, T, H*D]`` bf16 (sin gradiente: tabla congelada).

    Solape 1-paso-por-delante (Spec #4): las entregas forman una COLA FIFO
    (``launch``/``prefetch_async_thread`` encolan, ``consume`` despacha en
    orden). El bucle de entrenamiento lanza el prefetch del micro-batch
    ``k+1`` ANTES del forward del ``k`` (con ``suppress_auto_launch()``
    para que el forward no duplique el lanzamiento del ``k``) y la CPU
    trabaja mientras la GPU corre. Máximo 2 pasos en vuelo (el ring de 3
    búferes pinned/GPU lo permite).
    """

    def __init__(self, table: Int8CpuEngramTable, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 async_prefetch: bool = True, num_buffers: int = 3):
        from collections import deque

        self.table = table
        self.device = device
        self.dtype = dtype
        self.copy_stream = torch.cuda.Stream(device=device)
        self.async_prefetch = async_prefetch
        self._executor = None
        if async_prefetch:
            from concurrent.futures import ThreadPoolExecutor

            self._executor = ThreadPoolExecutor(max_workers=1)
        self._num_buffers = num_buffers
        self._pinned: dict[int, list[torch.Tensor]] = {}
        self._gpu: dict[int, list[torch.Tensor]] = {}
        self._ring = 0
        self._submitted = deque()  # futures en orden de lanzamiento (máx. 2)
        self._ready = deque()  # búferes GPU completados, en el mismo orden
        self._current = None  # compat con tests de Spec #3 (asignación directa)
        self._suppress_auto = False
        # puerta "un consume por forward": el re-run del PLE durante el
        # backward de torch.utils.checkpoint NO debe robar la entrega del
        # paso siguiente (modo solapado) -> fallback síncrono.
        self._allow_consume = False

    # -- búferes reutilizables ----------------------------------------------
    def _pinned_out(self, t_len: int, ring_slot: int | None = None) -> torch.Tensor:
        if ring_slot is None:
            ring_slot = self._ring % self._num_buffers
        heads = self._heads()
        bufs = self._pinned.setdefault(t_len, [])
        while len(bufs) < self._num_buffers:
            bufs.append(torch.empty(1, t_len, heads * self.table.head_dim, dtype=self.dtype).pin_memory())
        return bufs[ring_slot]

    def _gpu_out(self, t_len: int, ring_slot: int | None = None) -> torch.Tensor:
        if ring_slot is None:
            ring_slot = self._ring % self._num_buffers
        heads = self._heads()
        bufs = self._gpu.setdefault(t_len, [])
        while len(bufs) < self._num_buffers:
            bufs.append(torch.empty(1, t_len, heads * self.table.head_dim, dtype=self.dtype, device=self.device))
        return bufs[ring_slot]

    def _heads(self) -> int:
        return self.table.metadata["head_vocab_sizes"].numel()

    # -- API principal --------------------------------------------------------
    def stage_cpu(self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor | None):
        """Copia D2H no bloqueante (búferes pinned) + evento de sincronización."""
        assert input_ids.device.type == "cuda"
        cu_mismatch = cu_seqlens is not None and (
            not hasattr(self, "_cu_staged") or self._cu_staged is None or self._cu_staged.shape != cu_seqlens.shape
        )
        if not hasattr(self, "_ids_staged") or self._ids_staged.shape[1] != input_ids.shape[1] or cu_mismatch:
            self._ids_staged = torch.empty_like(input_ids, device="cpu", memory_format=torch.preserve_format).pin_memory()
            self._cu_staged = (
                torch.empty(cu_seqlens.shape, dtype=torch.int32).pin_memory()
                if cu_seqlens is not None else None
            )
        self._ids_staged.copy_(input_ids, non_blocking=True)
        if cu_seqlens is not None:
            self._cu_staged.copy_(cu_seqlens.to(torch.int32), non_blocking=True)
        self._stage_event = torch.cuda.Event()
        self._stage_event.record()
        return self._ids_staged, self._cu_staged

    def stage_and_launch(self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor | None) -> None:
        """Lanza el prefetch del paso desde el forward del modelo (GPU->CPU->GPU).

        Con ``suppress_auto_launch()`` activo (bucle de entrenamiento con
        prefetch 1-paso-por-delante) se omite: el lanzamiento del paso actual
        ya lo hizo el bucle con los tensores CPU del dataloader.
        """
        self._allow_consume = True  # el PLE de ESTE forward puede consumir 1 vez
        if self._suppress_auto:
            self._suppress_auto = False
            return
        ids_cpu, cu_cpu = self.stage_cpu(input_ids, cu_seqlens)
        self.launch(ids_cpu, cu_cpu, event=self._stage_event, seq_len=input_ids.shape[1])

    def suppress_auto_launch(self) -> None:
        """Marca el próximo ``stage_and_launch`` (del forward) para que sea no-op."""
        self._suppress_auto = True

    def launch(self, input_ids_cpu: torch.Tensor, cu_seqlens_cpu: torch.Tensor | None,
               event: torch.cuda.Event | None = None, seq_len: int | None = None) -> None:
        """Computa hash + lookup CPU y lanza H2D (async si se configuró).

        Encola la entrega en la cola FIFO (``consume`` despacha en orden).
        """
        if len(self._submitted) >= 2:
            # máximo 2 pasos en vuelo: esperamos a que el worker más antiguo
            # haya leído sus tensores de entrada (búferes pinned) antes de
            # pisarlos. Nunca un bucle: una espera única por lanzamiento.
            self._submitted[0].result()
        t_len = seq_len or input_ids_cpu.shape[1]
        self._ring += 1
        ring_slot = self._ring % self._num_buffers
        if self._executor is not None:
            self._submitted.append(self._executor.submit(
                self._worker, input_ids_cpu, cu_seqlens_cpu, event, t_len, ring_slot))
        else:
            self._submitted.append(_CompletedFuture(self._worker(
                input_ids_cpu, cu_seqlens_cpu, event, t_len, ring_slot)))

    def _worker(self, ids_cpu, cu_cpu, event, t_len: int, ring_slot: int):
        if event is not None:
            event.synchronize()  # espera CPU-side: no bloquea la GPU
        doc_starts = self._doc_starts_cpu(ids_cpu, cu_cpu, t_len)
        ngram_ids = self.table.compute_ngram_ids(ids_cpu, doc_starts)  # [T, H]
        pinned = self._pinned_out(t_len, ring_slot)
        self.table.lookup(ngram_ids, pinned)
        # Asignar y copiar DENTRO de copy_stream para evitar reutilizar bloques
        # del caching allocator aún en vuelo en stream 0.
        with torch.cuda.stream(self.copy_stream):
            gpu_buf = self._gpu_out(t_len, ring_slot)
            gpu_buf.copy_(pinned, non_blocking=True)
        self._ready.append(gpu_buf)

    def _doc_starts_cpu(self, ids_cpu: torch.Tensor, cu_cpu: torch.Tensor | None, t_len: int) -> torch.Tensor:
        """doc_starts [1, T] en CPU (idéntico al cálculo GPU de model.py)."""
        if cu_cpu is None or cu_cpu.numel() <= 2:
            return torch.zeros(1, t_len, dtype=torch.long)
        boundaries = cu_cpu[1:-1].long()
        seg = torch.searchsorted(boundaries, torch.arange(t_len), right=True)
        starts = torch.cat([torch.zeros(1, dtype=torch.long), boundaries])
        return starts[seg].unsqueeze(0)

    def consume(self) -> torch.Tensor:
        """Tensor GPU [1, T, H*D] bf16 del paso más antiguo en la cola (FIFO)."""
        if self._submitted:
            future = self._submitted.popleft()
            future.result()  # garantiza que el H2D está encolado
            gpu_buf = self._ready.popleft()
            cur = torch.cuda.current_stream()
            cur.wait_stream(self.copy_stream)
            gpu_buf.record_stream(cur)
            return gpu_buf
        # compat: tensor asignado directamente en ``_current`` (tests Spec #3)
        assert self._current is not None, "consume() sin launch() previo"
        torch.cuda.current_stream().wait_stream(self.copy_stream)
        return self._current

    def has_current(self) -> bool:
        return len(self._submitted) > 0

    def drain(self) -> None:
        """Descarta cualquier prefetch pendiente en la cola FIFO (p. ej. antes de eval)."""
        while self._submitted:
            self._submitted.popleft().result()
        self._ready.clear()
        self._suppress_auto = False
        self._allow_consume = False

    # -- modo explícito de un paso por delante -------------------------------
    def prefetch_async_thread(self, next_input_ids: torch.Tensor, next_cu_seqlens: torch.Tensor | None) -> None:
        """Prefetch del micro-batch t+1 mientras la GPU corre el paso t.

        Acepta tensores CPU (recomendado: los del dataloader) o GPU (hace
        la copia D2H con ``stage_cpu``). Encola FIFO: el ``consume`` del
        forward del paso t despacha el tensor de t, no el de t+1.
        """
        assert self._executor is not None, "async_prefetch=False"
        if next_input_ids.device.type == "cuda":
            ids_cpu, cu_cpu = self.stage_cpu(next_input_ids, next_cu_seqlens)
            event = self._stage_event
            self.launch(ids_cpu, cu_cpu, event=event, seq_len=next_input_ids.shape[1])
        else:
            self.launch(next_input_ids, next_cu_seqlens, event=None,
                        seq_len=next_input_ids.shape[1])


class _CompletedFuture:
    """Future ya resuelto (modo síncrono, sin executor)."""

    def __init__(self, result):
        self._result = result

    def result(self, *args, **kwargs):
        return self._result


# ---------------------------------------------------------------------------
# Integración en Qwen4TrainModel
# ---------------------------------------------------------------------------
class EngramBackedEmbedding(nn.Module):
    """Sustituye a ``NGramEmbedding``: consume el prefetch o hace lookup síncrono.

    Mantiene la misma firma ``forward(input_ids, doc_starts)`` para que
    ``PLELayer`` no cambie. Sin gradiente hacia la tabla (congelada).
    """

    def __init__(self, table: Int8CpuEngramTable):
        super().__init__()
        self.table = table
        self.prefetcher: EngramPrefetcher | None = None

    @property
    def embedding_dim_out(self) -> int:
        return self._heads * self.table.head_dim

    def _heads(self) -> int:
        return self.table.metadata["head_vocab_sizes"].numel()

    def forward(self, input_ids: torch.Tensor, doc_starts: torch.Tensor) -> torch.Tensor:
        if (
            self.prefetcher is not None
            and self.prefetcher.has_current()
            and getattr(self.prefetcher, "_allow_consume", False)
        ):
            self.prefetcher._allow_consume = False  # un solo consume por forward
            return self.prefetcher.consume()
        # Fallback síncrono (sin prefetch lanzado este paso): CPU -> GPU.
        ids_cpu = input_ids.detach().to("cpu")
        starts_cpu = doc_starts.detach().to("cpu")
        ngram_ids = self.table.compute_ngram_ids(ids_cpu, starts_cpu)
        out = torch.empty(1, ids_cpu.shape[1], self._heads() * self.table.head_dim,
                          dtype=torch.bfloat16)
        self.table.lookup(ngram_ids, out)
        return out.to(device=input_ids.device, non_blocking=False)


def convert_engram_to_cpu_int8(model: nn.Module, async_prefetch: bool = True) -> EngramPrefetcher:
    """Convierte el Engram de todas las capas PLE a CPU INT8 e instala el prefetcher.

    Registra ``model.engram_prefetcher`` (el forward del modelo lo lanza
    antes de la capa 0; ver ``Qwen4TrainModel.forward``).
    """
    from .model import NGramEmbedding

    prefetcher = None
    for layer in model.layers:
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        emb = getattr(ple, "ple_embedding", None)
        if emb is None or not isinstance(emb, NGramEmbedding):
            continue
        table = Int8CpuEngramTable.from_bf16_module(emb)
        wrapper = EngramBackedEmbedding(table)
        ple.ple_embedding = wrapper
        if prefetcher is None:
            device = next(model.parameters()).device
            prefetcher = EngramPrefetcher(table, device=device, async_prefetch=async_prefetch)
        wrapper.prefetcher = prefetcher
    if prefetcher is None:
        raise RuntimeError("convert_engram_to_cpu_int8: no se encontró ningún NGramEmbedding")
    model.engram_prefetcher = prefetcher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return prefetcher
