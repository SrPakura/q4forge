"""Motor de Entrenamiento y Benchmark A100 (Spec #4, Parte 3) + CLI ``q4forge-train``.

- Presets de adaptador ``A`` (189M), ``B`` (196,7M, recomendado) y ``C`` (658M)
  con overrides por CLI.
- Modo ``--benchmark``: smoke SM80 de ``flex_attention`` (con fallback seguro a
  los tiles SM89 de Spec #2), Test A (texto puro T=1024, comparable con el
  blog de Unsloth) y Test B (carga multimodal empaquetada T=8192/16384 con
  imágenes de 1,09-4,09 MP, ``tok/s``, VRAM/RAM, proyección 30M tokens,
  comparativa ``--ckpt-mode selective`` y Top 20 ops CUDA de
  ``torch.profiler`` ordenadas por ``self_cuda_time_total``).
  ``--benchmark --mini`` replica toda la lógica sobre Mini-VLM en la RTX 4070.
- Bucle de entrenamiento real: normalización EXACTA de la loss a nivel de
  token sobre el global batch (``loss_reduction="sum"`` + división de
  gradientes por ``total_valid_tokens``), ``AdamW(fused=True)`` con LRs
  diferenciados, cosine decay con warmup lineal, prefetch Engram solapado
  1-paso-por-delante, eval periódica sobre ``val_packed.bin`` y
  checkpointing asíncrono cada N minutos con ``--resume`` determinista.

Restricciones respetadas (Spec #3 §5): jamás backward desde un escalar
expandido hacia ``torch._grouped_mm`` (los gradientes de Liger FLCE son
densos); ``TRITON_CACHE_DIR`` configurable para amortizar el autotune.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .fla_compat import patch_fla_for_sm80
from .lora import (
    AdapterConfig,
    _lora_base_map,
    apply_adapters,
    count_trainable_params,
    load_adapter,
    save_adapter,
)

patch_fla_for_sm80()

# Los blogs de Unsloth reportan 6,9-8,2 s/step en Qwen4-35B-A3B (A100, texto
# puro T=1024): base de comparación del Test A.
UNSLOTH_S_PER_STEP = (6.9, 8.2)

STATE_FILENAME = "trainer_state.json"
OPT_FILENAME = "optimizer.pt"
SCHED_FILENAME = "scheduler.pt"


def _ram_rss_bytes() -> int:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _gpu_mem() -> tuple[float, float]:
    if torch.cuda.is_available():
        return (
            torch.cuda.memory_allocated() / 2**30,
            torch.cuda.max_memory_allocated() / 2**30,
        )
    return 0.0, 0.0


# ---------------------------------------------------------------------------
# Presets de adaptador
# ---------------------------------------------------------------------------
def preset_adapter_config(preset: str, args=None) -> AdapterConfig:
    """``A`` (rápido) / ``B`` (máximo detalle anime, recomendado) / ``C`` (capacidad máx)."""
    args = args or {}
    attn_r = getattr(args, "attn_r", None) or 32
    vit_r = getattr(args, "vit_r", None) or 16
    expert_r = getattr(args, "expert_r", None) or 8
    presets: dict[str, AdapterConfig] = {
        "A": AdapterConfig(
            train_vision_merger=True, train_vision_lora=False,
            train_attn_lora=True, attn_lora_r=attn_r, attn_lora_alpha=attn_r,
            train_shared_expert="full",
        ),
        "B": AdapterConfig(
            train_vision_merger=True, train_vision_lora=True,
            vision_lora_r=vit_r, vision_lora_alpha=vit_r,
            train_attn_lora=True, attn_lora_r=attn_r, attn_lora_alpha=attn_r,
            train_shared_expert="full",
        ),
        "C": AdapterConfig(
            train_vision_merger=True, train_vision_lora=True,
            vision_lora_r=vit_r, vision_lora_alpha=vit_r,
            train_attn_lora=True, attn_lora_r=attn_r, attn_lora_alpha=attn_r,
            train_shared_expert="full",
            train_expert_lora=True, expert_lora_r=expert_r, expert_lora_alpha=expert_r,
        ),
    }
    if preset not in presets:
        raise ValueError(f"preset desconocido: {preset} (A|B|C)")
    return presets[preset]


def preset_description(preset: str, cfg: AdapterConfig) -> str:
    extra = {
        "A": "merger Full + Attn LoRA + shared_expert Full",
        "B": "A + ViT LoRA (vision_mode=trainable_vit)",
        "C": "B + Grouped LoRA en los 256 expertos",
    }[preset]
    return f"preset {preset}: {extra}"


# ---------------------------------------------------------------------------
# Construcción del modelo (mini local / repo completo shardeado)
# ---------------------------------------------------------------------------
def build_mini_model(num_experts: int = 16, num_hidden_layers: int = 4,
                     vision_depth: int = 4, ngram_vocab_size_base: int = 4096,
                     vocab_size: int | None = None, seed: int = 0):
    """Mini-VLM con vocabulario REAL (lm_head de 248K) para ``--benchmark --mini``."""
    from .config import make_mini_vlm_config
    from .model import Qwen4TrainModel
    from .moe_w8a16 import quantize_moe_experts_w8a16
    from .engram_cpu import convert_engram_to_cpu_int8

    torch.manual_seed(seed)
    cfg = make_mini_vlm_config(
        vocab_size=vocab_size, num_experts=num_experts, vision_depth=vision_depth,
        ngram_vocab_size_base=ngram_vocab_size_base, num_hidden_layers=num_hidden_layers,
    )
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen4TrainModel(cfg).to("cuda")
    model.reset_parameters()
    torch.set_default_dtype(prev)
    model = quantize_moe_experts_w8a16(model)
    convert_engram_to_cpu_int8(model, async_prefetch=True)
    return model


def _apply_ckpt_config(model: nn.Module, args) -> None:
    if not getattr(args, "grad_ckpt", True):
        model.ckpt_mode = "off"
    else:
        model.ckpt_mode = getattr(args, "ckpt_mode", "full")


def build_model_for_training(args) -> tuple[nn.Module, AdapterConfig]:
    cfg = preset_adapter_config(args.preset, args)
    if getattr(args, "mini", False):
        model = build_mini_model()
    else:
        from .loader import load_qwen4_sharded

        model = load_qwen4_sharded(
            args.repo, device="cuda",
            delete_shards_after_load=getattr(args, "delete_shards", False),
            cache_dir=getattr(args, "cache_dir", None),
        )
    model = apply_adapters(model, cfg)
    _apply_ckpt_config(model, args)
    return model, cfg


# ---------------------------------------------------------------------------
# Batches sintéticos para el benchmark
# ---------------------------------------------------------------------------
def _make_text_batch(t_len: int, vocab: int, device: str = "cuda", seed: int = 0):
    """Texto puro T tokens (1-3 docs aleatorios) con labels válidos de serie."""
    from .packing import pack_documents

    gen = torch.Generator().manual_seed(seed)
    docs = []
    remaining = t_len
    for _ in range(3):
        if remaining <= 8:
            break
        length = min(remaining, max(8, t_len // 3))
        docs.append(torch.randint(10, vocab - 10, (1, length), generator=gen))
        remaining -= length
    return pack_documents(docs).to(device)


def _make_multimodal_block(t_len: int, vocab: int, image_token_id: int,
                           vision_start: int, vision_end: int,
                           image_tokens: int, valid_frac: float = 0.30,
                           device: str = "cuda", seed: int = 0):
    """Bloque empaquetado realista: ~70% tokens visuales + ~30% assistant válidos.

    Cada doc = run de imagen (``image_tokens`` tokens de imagen) + ~45% de
    texto asistente; el tramo final ``valid_frac`` de cada doc lleva labels
    activos (razonamiento + respuesta), el resto -100.
    """
    from .packing import VLMImage, VLMDocument, pack_documents, synthetic_pixel_values

    gen = torch.Generator().manual_seed(seed)
    side_patches = max(2, int(math.isqrt(image_tokens)))  # aprox cuadrado
    grid = (1, side_patches * 2, side_patches * 2)  # tokens = (2s)^2/4 = s^2
    grid_tokens = (grid[1] * grid[2]) // 4
    docs: list = []
    remaining = t_len
    while remaining > grid_tokens + 32:
        text_len = min(remaining - grid_tokens - 4, max(16, int(grid_tokens * 0.45)))
        pixels = synthetic_pixel_values(grid, generator=gen)
        ids = torch.randint(10, vocab - 10, (1, text_len), generator=gen)
        docs.append(VLMDocument(
            input_ids=[vision_start] + [image_token_id] * grid_tokens
            + [vision_end] + ids[0].tolist(),
            images=[VLMImage(grid_thw=grid, pixel_values=pixels)],
        ))
        remaining -= grid_tokens + text_len
    if not docs:
        docs = [torch.randint(10, vocab - 10, (1, min(t_len, 64)), generator=gen)]
    batch = pack_documents(docs, image_token_id=image_token_id).to(device)
    # máscara de assistant: último tramo ``valid_frac`` de cada doc entrenable
    labels = batch.labels.clone()
    for i in range(batch.num_docs):
        s, e = batch.doc_slice(i)
        cutoff = s + int((e - s) * (1.0 - valid_frac))
        labels[0, s:cutoff] = -100
        labels[0, e - 1] = -100
    batch.labels = labels
    return batch


# ---------------------------------------------------------------------------
# Smoke SM80 de flex_attention (con fallback seguro)
# ---------------------------------------------------------------------------
def smoke_flex_attention(model, vocab: int, t_len: int = 512, verbose: bool = True):
    """1 forward+backward corto verificando tiles SM80 (o el fallback SM89).

    Devuelve el backend efectivo ("flex" | "eager") y True si no hay NaN.
    """
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(7)
    docs = [torch.randint(10, vocab - 10, (1, t_len // 2), generator=gen) for _ in range(2)]
    from .packing import pack_documents

    batch = pack_documents(docs).to(device)
    backend = "flex"
    try:
        out = model(batch, use_liger=False, loss_reduction="sum", qsa_backend="flex")
        out.loss.backward()
        if torch.isnan(out.loss):
            raise RuntimeError("NaN en la loss del smoke flex")
        model.zero_grad(set_to_none=True)
    except Exception as exc:
        backend = "eager"
        if verbose:
            print(f"[smoke] flex_attention falló ({type(exc).__name__}: {exc}); "
                  "fallback a QSA eager (se ejecutará el fallback SM89->SM89).")
        model.zero_grad(set_to_none=True)
        out = model(batch, use_liger=False, loss_reduction="sum", qsa_backend="eager")
        out.loss.backward()
        if torch.isnan(out.loss):
            raise RuntimeError("NaN también en la rama eager del smoke")
        model.zero_grad(set_to_none=True)
    if verbose:
        print(f"[smoke] OK: backend QSA efectivo = {backend} (loss={out.loss.item():.2f}, "
              f"valid={out.num_valid_tokens})")
    return backend


# ---------------------------------------------------------------------------
# Optimizador y schedule
# ---------------------------------------------------------------------------
def build_optimizer(model: nn.Module, lr: float, full_lr: float,
                    weight_decay: float = 0.01, warmup_steps: int = 20,
                    total_steps: int = 1000):
    """AdamW(fused=True) con grupos diferenciados (lora vs full-FT) + cosine/warmup."""
    lora_params, full_decay, full_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_lora = ".lora_A" in name or ".lora_B" in name
        no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if is_lora:
            lora_params.append(p)
        elif no_decay:
            full_no_decay.append(p)
        else:
            full_decay.append(p)
    groups = [
        {"params": lora_params, "lr": lr, "weight_decay": 0.0, "group_name": "lora"},
        {"params": full_decay, "lr": full_lr, "weight_decay": weight_decay, "group_name": "full"},
        {"params": full_no_decay, "lr": full_lr, "weight_decay": 0.0, "group_name": "full_nd"},
    ]
    try:
        optimizer = torch.optim.AdamW(groups, lr=lr, fused=True)
    except (TypeError, ValueError, RuntimeError):
        optimizer = torch.optim.AdamW(groups, lr=lr)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def normalize_grads(model: nn.Module, total_valid_tokens: int, max_norm: float = 1.0) -> float:
    """Divide TODOS los .grad por ``total_valid_tokens`` y aplica clip por norma."""
    params = [p for p in model.parameters() if p.grad is not None]
    if total_valid_tokens > 0:
        inv = 1.0 / total_valid_tokens
        for p in params:
            p.grad.mul_(inv)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
    return float(grad_norm)


# ---------------------------------------------------------------------------
# Checkpointing asíncrono + resume
# ---------------------------------------------------------------------------
def _tensor_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _tensor_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tensor_to_cpu(v) for v in obj)
    return obj


def snapshot_training_state(model, optimizer, scheduler, global_step, epoch,
                            dataset_idx, tokens_seen, best_val_loss) -> dict:
    """Clona a CPU (GPU no bloqueada por disco) todo el estado a guardar."""
    trainable = {
        n: p.detach().to("cpu", copy=True).contiguous()
        for n, p in model.named_parameters() if p.requires_grad
    }
    base_map, scaling_map = _lora_base_map(model)
    return {
        "trainable": trainable,
        "lora_base_map": base_map,
        "lora_scaling": scaling_map,
        "optimizer": _tensor_to_cpu(optimizer.state_dict()),
        "scheduler": scheduler.state_dict(),
        "trainer_state": {
            "global_step": global_step,
            "epoch": epoch,
            "dataset_idx": dataset_idx,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
        },
    }


class AsyncCheckpointSaver:
    """Escribe checkpoints en un hilo en segundo plano (la GPU no espera).

    Las excepciones del hilo se propagan en el próximo ``wait()`` (un
    checkpoint mal escrito NUNCA pasa en silencio).
    """

    def __init__(self, out_dir: str | Path, adapter_cfg: AdapterConfig):
        self.out_dir = Path(out_dir)
        self.adapter_cfg = adapter_cfg
        self._thread: threading.Thread | None = None
        self._thread_error: BaseException | None = None

    def _write_guarded(self, snapshot: dict, ckpt_dir: Path):
        try:
            self._write(snapshot, ckpt_dir)
        except BaseException as exc:  # se propaga en wait()
            self._thread_error = exc

    def _write(self, snapshot: dict, ckpt_dir: Path):
        from safetensors.torch import save_file

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        save_file(snapshot["trainable"], str(ckpt_dir / "adapter.safetensors"))
        payload = {
            "adapter_config": asdict(self.adapter_cfg),
            "lora_base_map": snapshot.get("lora_base_map", {}),
            "lora_scaling": snapshot.get("lora_scaling", {}),
        }
        (ckpt_dir / "adapter_config.json").write_text(json.dumps(payload, indent=1))
        torch.save(snapshot["optimizer"], str(ckpt_dir / OPT_FILENAME))
        torch.save(snapshot["scheduler"], str(ckpt_dir / SCHED_FILENAME))
        (ckpt_dir / STATE_FILENAME).write_text(json.dumps(snapshot["trainer_state"], indent=1))
        # el symlink "latest" se actualiza SOLO con el checkpoint ya escrito
        # (un --resume nunca ve archivos a medias)
        latest = ckpt_dir.parent / "latest"
        tmp_link = latest.with_name("latest.tmp")
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(ckpt_dir.name)
        os.replace(tmp_link, latest)

    def save(self, snapshot: dict, ckpt_dir: str | Path):
        self.wait()
        ckpt_dir = Path(ckpt_dir)
        self._thread = threading.Thread(target=self._write_guarded, args=(snapshot, ckpt_dir), daemon=True)
        self._thread.start()

    def wait(self):
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._thread_error is not None:
            error, self._thread_error = self._thread_error, None
            raise RuntimeError(f"AsyncCheckpointSaver: fallo escribiendo el checkpoint: {error}") from error


def resume_from_checkpoint(model, optimizer, scheduler, ckpt_dir: str | Path) -> dict:
    """Restaura adaptador + optimizador + scheduler + posición del dataloader."""
    from safetensors.torch import load_file

    ckpt_dir = Path(ckpt_dir)
    tensors = load_file(str(ckpt_dir / "adapter.safetensors"))
    params = dict(model.named_parameters())
    for key, value in tensors.items():
        assert key in params and params[key].shape == value.shape, f"resume: {key} no encaja"
        with torch.no_grad():
            params[key].copy_(value.to(device=params[key].device, dtype=params[key].dtype))
    opt_state = torch.load(str(ckpt_dir / OPT_FILENAME), map_location="cpu", weights_only=False)
    optimizer.load_state_dict(_to_device(opt_state, next(model.parameters()).device))
    sched_state = torch.load(str(ckpt_dir / SCHED_FILENAME), map_location="cpu", weights_only=False)
    scheduler.load_state_dict(sched_state)
    return json.loads((ckpt_dir / STATE_FILENAME).read_text())


def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# Bucle de entrenamiento
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, model, cfg: AdapterConfig, args, train_dataset, val_dataset=None):
        self.model = model
        self.cfg = cfg
        self.args = args
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = next(model.parameters()).device
        self.grad_accum = args.grad_accum
        # el horizonte del schedule es el TOTAL de la ejecución completa:
        # un segmento corto (p. ej. un pre-checkpoint de 2 pasos) debe usar la
        # MISMA trayectoria de LR que la corrida larga que se reanudará.
        schedule_steps = getattr(args, "schedule_steps", 0) or args.max_steps or 1000
        self.optimizer, self.scheduler = build_optimizer(
            model, lr=args.lr, full_lr=args.full_lr,
            warmup_steps=args.warmup_steps, total_steps=schedule_steps,
        )
        self.saver = AsyncCheckpointSaver(args.out_dir, cfg)
        self.prefetcher = getattr(model, "engram_prefetcher", None)
        self.global_step = 0
        self.epoch = 0
        self.dataset_idx = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.log_history: list[dict] = []

    # -- batches con prefetch Engram 1-paso-por-delante ----------------------
    def _epoch_iterator(self, epoch: int, start_idx: int = 0):
        """Itera los bloques de la época en orden determinista (salta start_idx)."""
        order = self.train_dataset.block_order(epoch)
        from torch.utils.data import DataLoader

        loader = DataLoader(
            self.train_dataset, sampler=[i for i in order[start_idx:]],
            batch_size=1, collate_fn=_identity_collate,
            num_workers=self.args.num_workers, pin_memory=False,
        )
        return iter(loader)

    def _run_steps(self, it, batches, max_steps: int | None, eval_fn=None):
        """Ejecuta pasos de optimizador con grad accumulation y prefetch solapado."""
        model = self.model
        pf = self.prefetcher
        optimizer = self.optimizer
        micro_k = 0
        total_valid = 0
        total_loss_sum = 0.0
        t_step = time.perf_counter()
        stop = False
        while not stop:
            if batches[0] is None:
                try:
                    batches[0] = next(it)
                except StopIteration:
                    break
                if pf is not None:
                    # primer fetch del micro-batch actual: entra en la cola FIFO
                    pf.prefetch_async_thread(batches[0].input_ids, batches[0].cu_seqlens)
            if batches[1] is None:
                try:
                    batches[1] = next(it)
                except StopIteration:
                    batches[1] = None
            batch_cpu = batches[0]

            if pf is not None and batches[1] is not None:
                # prefetch del micro-batch t+1 mientras la GPU corre el paso t
                pf.prefetch_async_thread(batches[1].input_ids, batches[1].cu_seqlens)
            if pf is not None:
                pf.suppress_auto_launch()

            batch = batch_cpu.to(self.device)
            out = model(batch, loss_reduction="sum")
            if out.num_valid_tokens > 0:
                # §5.1: backward desde la loss sum (gradientes densos de FLCE)
                out.loss.backward()
                total_valid += out.num_valid_tokens
                total_loss_sum += float(out.loss.item())
            self.tokens_seen += batch.total_len
            micro_k += 1
            self.dataset_idx += 1
            batches[0] = batches[1]
            batches[1] = None

            if micro_k == self.grad_accum:
                self._optimizer_step(total_valid)
                self.log_history.append({
                    "step": self.global_step, "epoch": self.epoch,
                    "dataset_idx": self.dataset_idx, "tokens": self.tokens_seen,
                    "s": time.perf_counter() - t_step,
                    "loss": total_loss_sum / max(total_valid, 1),
                })
                total_valid = 0
                total_loss_sum = 0.0
                micro_k = 0
                if max_steps is not None and self.global_step >= max_steps:
                    stop = True
                if eval_fn is not None and self._should_eval():
                    if pf is not None and pf.has_current():
                        pf.drain()
                    eval_fn()
                    if pf is not None and not stop and batches[0] is not None:
                        pf.prefetch_async_thread(batches[0].input_ids, batches[0].cu_seqlens)
                if self._should_checkpoint():
                    self.save_checkpoint()
                t_step = time.perf_counter()
        return stop

    def _optimizer_step(self, total_valid: int):
        grad_norm = normalize_grads(self.model, total_valid, max_norm=self.args.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self._last_grad_norm = grad_norm
        self._last_total_valid = total_valid

    def _should_eval(self) -> bool:
        every = getattr(self.args, "eval_every_steps", 0)
        return every > 0 and self.global_step % every == 0

    def _should_checkpoint(self) -> bool:
        every_steps = getattr(self.args, "save_every_steps", 0)
        if every_steps > 0 and self.global_step % every_steps == 0:
            return True
        every_min = getattr(self.args, "save_every_minutes", 0)
        if every_min > 0:
            now = time.perf_counter()
            if (now - getattr(self, "_last_save_wall", now)) / 60 >= every_min:
                self._last_save_wall = now
                return True
        return False

    # -- checkpoint ----------------------------------------------------------
    def save_checkpoint(self):
        """Snapshot a CPU (rápido) + escritura en hilo (GPU no espera disco).

        Cada checkpoint vive en ``checkpoints/step_NNNNNNN`` y ``latest`` es
        un symlink atómico al más reciente (para ``--resume``).
        """
        snapshot = snapshot_training_state(
            self.model, self.optimizer, self.scheduler,
            self.global_step, self.epoch, self.dataset_idx,
            self.tokens_seen, self.best_val_loss,
        )
        ckpt_dir = Path(self.args.out_dir) / "checkpoints" / f"step_{self.global_step:07d}"
        self.saver.save(snapshot, ckpt_dir)
        return Path(self.args.out_dir) / "checkpoints" / "latest"

    # -- eval ----------------------------------------------------------------
    def evaluate(self, max_blocks: int | None = None) -> float:
        model = self.model
        was_training = model.training
        model.eval()
        loss_sum, valid_total = 0.0, 0
        n = len(self.val_dataset) if self.val_dataset is not None else 0
        if max_blocks is not None:
            n = min(n, max_blocks)
        for i in range(n):
            batch = self.val_dataset[i].to(self.device)
            with torch.no_grad():
                out = model(batch, loss_reduction="sum")
            loss_sum += float(out.loss.item())
            valid_total += out.num_valid_tokens
        if was_training:
            model.train()
        val_loss = loss_sum / max(valid_total, 1)
        self.best_val_loss = min(self.best_val_loss, val_loss)
        print(f"[eval] step {self.global_step}: val_loss/token = {val_loss:.4f} "
              f"(tokens válidos: {valid_total})")
        return val_loss

    # -- bucle principal -----------------------------------------------------
    def train(self):
        args = self.args
        batches = [None, None]
        assert len(self.train_dataset) > 0, "dataset de entrenamiento vacío"
        self._last_save_wall = time.perf_counter()
        while self.global_step < args.max_steps:
            it = self._epoch_iterator(self.epoch, start_idx=self.dataset_idx)
            stop = self._run_steps(
                it, batches, max_steps=args.max_steps,
                eval_fn=(self.evaluate if self.val_dataset is not None else None),
            )
            # fin de época
            if self.global_step >= args.max_steps:
                break
            self.epoch += 1
            self.dataset_idx = 0
            batches = [None, None]
        if self.val_dataset is not None:
            self.evaluate()
        self.saver.wait()
        final_ckpt = self.save_checkpoint()
        self.saver.wait()
        print(f"[train] completo: {self.global_step} pasos, {self.tokens_seen} tokens, "
              f"mejor val_loss {self.best_val_loss:.4f}, checkpoint final: {final_ckpt}")


def _identity_collate(batch):
    assert len(batch) == 1
    return batch[0]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def _timed_steps(model, batch, warmup: int, timed: int, optimizer=None):
    """``warmup`` + ``timed`` pasos completos (fwd+bwd+step) cronometrados."""
    results = []
    for i in range(warmup + timed):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(batch, loss_reduction="sum")
        if out.num_valid_tokens > 0:
            out.loss.backward()
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= warmup:
            results.append((dt, out.num_valid_tokens, batch.total_len))
    return results


def _profile_top_ops(model, batch, top: int = 20) -> str:
    from torch.profiler import ProfilerActivity, profile

    model.zero_grad(set_to_none=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = model(batch, loss_reduction="sum")
        if out.num_valid_tokens > 0:
            out.loss.backward()
        model.zero_grad(set_to_none=True)
    table = prof.key_averages(group_by_stack_n=0).table(
        sort_by="self_cuda_time_total", row_limit=top
    )
    return table


def _run_test_b_step(model, batch_b, optimizer, t_len: int, pf=None):
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    results = []
    for i in range(3 + 5):
        if pf is not None and i > 0:
            pf.prefetch_async_thread(batch_b.input_ids, batch_b.cu_seqlens)
            pf.suppress_auto_launch()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(batch_b, loss_reduction="sum")
        if out.num_valid_tokens > 0:
            out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i >= 3:
            results.append((time.perf_counter() - t0, out.num_valid_tokens, t_len))
    s_step = sum(r[0] for r in results) / len(results)
    tok_s = t_len / s_step
    valid_per_s = sum(r[1] for r in results) / len(results) / s_step
    _, peak = _gpu_mem()
    hours_30m = 30_000_000 / tok_s / 3600
    print(f"s/step: {s_step:.3f} | tok/s totales: {tok_s:,.0f} | "
          f"tok/s assistant (válidos): {valid_per_s:,.0f}")
    print(f"pico VRAM alloc {peak:.2f} GiB / reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB | "
          f"RAM RSS {_ram_rss_bytes()/2**30:.2f} GiB")
    print(f"proyección para 30M tokens: {hours_30m:.2f} h "
          f"({30_000_000 / tok_s / 60:.0f} min)")
    if pf is not None:
        print("EngramPrefetcher: solapado (prefetch 1-paso-por-delante ACTIVO)")
    return s_step


def run_benchmark(args, model: nn.Module | None = None) -> nn.Module:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if args.triton_cache:
        os.environ["TRITON_CACHE_DIR"] = str(args.triton_cache)
    torch.cuda.reset_peak_memory_stats()

    if model is None:
        model, cfg = build_model_for_training(args)
    else:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        cfg = preset_adapter_config(args.preset, args)
        model = apply_adapters(model, cfg)
        _apply_ckpt_config(model, args)
    groups = count_trainable_params(model)
    trainable = groups["total"]
    print(f"\n[bench] {preset_description(args.preset, cfg)} | "
          f"ckpt_mode={model.ckpt_mode} | "
          f"entrenables: {trainable / 1e6:.1f}M | "
          f"VRAM pesos: {_gpu_mem()[0]:.2f} GiB")

    # 3. smoke SM80 flex
    smoke_flex_attention(model, vocab=model.config.vocab_size)

    # 4. Test A: texto puro T=1024 (comparable con Unsloth)
    vocab = model.config.vocab_size
    print("\n=== Test A: texto puro (T=1024, batch=1) ===")
    batch_a = _make_text_batch(1024, vocab, seed=1)
    optimizer, _ = build_optimizer(model, lr=args.lr, full_lr=args.full_lr, total_steps=10**6)
    steps_a = _timed_steps(model, batch_a, warmup=3, timed=5, optimizer=optimizer)
    s_step = sum(d for d, _, _ in steps_a) / len(steps_a)
    tok_s = sum(t for _, _, t in steps_a) / sum(d for d, _, _ in steps_a)
    valid_s = sum(v for _, v, _ in steps_a) / sum(d for d, _, _ in steps_a)
    alloc, peak = _gpu_mem()
    print(f"s/step: {s_step:.3f} | tok/s (T): {tok_s:,.0f} | tok/s válidos: {valid_s:,.0f}")
    print(f"VRAM alloc {alloc:.2f} GiB | pico {peak:.2f} GiB | RAM RSS {_ram_rss_bytes()/2**30:.2f} GiB")
    ratio_lo, ratio_hi = UNSLOTH_S_PER_STEP[0] / s_step, UNSLOTH_S_PER_STEP[1] / s_step
    print(f"ratio vs Unsloth ({UNSLOTH_S_PER_STEP[0]}-{UNSLOTH_S_PER_STEP[1]} s/step): "
          f"{ratio_lo:.1f}x-{ratio_hi:.1f}x más rápido por GPU")

    # 5. Test B: multimodal empaquetado realista
    image_token_id = model.image_token_id or 248_056
    vs = 248_053 if image_token_id == 248_056 else image_token_id - 3
    ve = 248_054 if image_token_id == 248_056 else image_token_id - 2
    t_list = (1024, 2048) if getattr(args, "mini", False) else (8192, 16384)
    img_tokens = 256 if getattr(args, "mini", False) else 2048  # 2,09 MP en modo real
    pf = getattr(model, "engram_prefetcher", None)

    last_s_step = None
    last_batch_b = None
    for t_len in t_list:
        print(f"\n=== Test B: multimodal empaquetado (T={t_len}, imágenes ~{img_tokens} tokens, ckpt={model.ckpt_mode}) ===")
        batch_b = _make_multimodal_block(t_len, vocab, image_token_id, vs, ve,
                                         image_tokens=img_tokens, seed=2)
        last_s_step = _run_test_b_step(model, batch_b, optimizer, t_len, pf=pf)
        last_batch_b = batch_b

    # Probar ckpt_mode="selective" en T máximo (aprovecha VRAM libre en A100)
    if model.ckpt_mode == "full" and getattr(args, "grad_ckpt", True):
        print(f"\n=== Test B (selective ckpt): multimodal (T={t_list[-1]}, imágenes ~{img_tokens} tokens) ===")
        try:
            model.ckpt_mode = "selective"
            s_sel = _run_test_b_step(model, last_batch_b, optimizer, t_list[-1], pf=pf)
            print(f"speedup selective vs full: {last_s_step / s_sel:.2f}x")
        except torch.OutOfMemoryError as exc:
            print(f"[bench] selective ckpt OOM ({exc}); se mantiene ckpt=full.")
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        finally:
            model.ckpt_mode = "full"

    # 6. Top 20 ops CUDA ordenadas por self_cuda_time_total (1 paso con profiler)
    print(f"\n=== Top 20 operaciones CUDA por self_cuda_time_total (torch.profiler, 1 paso T={t_list[-1]}) ===")
    prof_batch = _make_multimodal_block(t_list[-1], vocab, image_token_id, vs, ve,
                                        image_tokens=img_tokens, seed=3)
    if pf is not None:
        pf.prefetch_async_thread(prof_batch.input_ids, prof_batch.cu_seqlens)
        pf.suppress_auto_launch()
    print(_profile_top_ops(model, prof_batch, top=20))

    del optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    print("[bench] benchmark completo.")
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="q4forge-train",
                                 description="Entrenamiento SFT y benchmark de q4forge")
    p.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--preset", default="B", choices=["A", "B", "C"])
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--mini", action="store_true",
                   help="usa Mini-VLM (RTX 4070) en vez del modelo completo")
    p.add_argument("--also-preset-b", action="store_true")
    p.add_argument("--delete-shards", action="store_true")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--triton-cache", default=None)
    p.add_argument("--data-dir", default=None, help="data_packed (manifest.json + .bin)")
    p.add_argument("--out-dir", default="runs/q4forge")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--schedule-steps", type=int, default=0,
                   help="horizonte del cosine schedule (0 = max-steps; en "
                        "ejecuciones segmentadas/reanudadas debe ser el total)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--full-lr", type=float, default=5e-5)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every-minutes", type=float, default=15)
    p.add_argument("--save-every-steps", type=int, default=0)
    p.add_argument("--eval-every-steps", type=int, default=0)
    p.add_argument("--resume", default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--ckpt-mode", default="full", choices=["full", "selective", "off"],
                   help="full: checkpoint en todas las capas; selective: no recomputa QSA ni 1/3 GDN (solo MoE); off: sin checkpoint")
    p.add_argument("--attn-r", type=int, default=None)
    p.add_argument("--vit-r", type=int, default=None)
    p.add_argument("--expert-r", type=int, default=None)
    return p


def run_training(args) -> None:
    if args.triton_cache:
        os.environ["TRITON_CACHE_DIR"] = str(args.triton_cache)
    assert args.data_dir, "--data-dir (data_packed) es obligatorio para entrenar"
    from .dataset import PackedTarDataset

    model, cfg = build_model_for_training(args)
    train_ds = PackedTarDataset(args.data_dir, "train")
    val_ds = PackedTarDataset(args.data_dir, "val")
    if len(val_ds) == 0:
        val_ds = None
    print(f"[train] {preset_description(args.preset, cfg)} | "
          f"bloques train: {len(train_ds)} | val: {len(val_ds) if val_ds else 0}")

    trainer = Trainer(model, cfg, args, train_ds, val_ds)
    if args.resume:
        state = resume_from_checkpoint(model, trainer.optimizer, trainer.scheduler, args.resume)
        trainer.global_step = state["global_step"]
        trainer.epoch = state["epoch"]
        trainer.dataset_idx = state["dataset_idx"]
        trainer.tokens_seen = state["tokens_seen"]
        trainer.best_val_loss = state["best_val_loss"]
        print(f"[resume] step {trainer.global_step}, época {trainer.epoch}, "
              f"dataset_idx {trainer.dataset_idx}, tokens {trainer.tokens_seen}")
    trainer.train()


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.triton_cache:
        os.environ["TRITON_CACHE_DIR"] = str(args.triton_cache)
    if args.benchmark:
        model = run_benchmark(args)
        if args.also_preset_b and args.preset != "B":
            args_b = argparse.Namespace(**vars(args))
            args_b.preset = "B"
            run_benchmark(args_b, model=model)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
