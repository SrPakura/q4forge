# Spec #5 — Resultados: Optimización Guiada por el Profiler Real de A100

Estado: **COMPLETADA**. `pytest -v` → **56 passed** (51 existentes + 5 nuevos de Spec #5, 0 failed) en **368,31 s** en RTX 4070 12 GB.

---

## 1. Fix del Gradient Checkpointing en `visual` (Parte 1)

### Causa raíz del OOM de Preset B en A100 (`a100_benchmark.txt`)
En `train.py`, `apply_adapters(model, cfg)` llamaba a `model.visual.set_vision_mode("trainable_vit")` **antes** de activar `model.visual.gradient_checkpointing = True`. Como en ese instante `model.visual.gradient_checkpointing` era `False`, `blk.gradient_checkpointing` quedaba en `False` en los 27 bloques de `VisionTower`, y asignar `model.visual.gradient_checkpointing = True` después no se propagaba a los bloques.

### Corrección implementada
- `src/q4forge/model.py`: propiedades `gradient_checkpointing` / `ckpt_mode` y método `set_gradient_checkpointing(bool)` en `Qwen4TrainModel` que propagan automáticamente el flag a `self.visual`.
- `src/q4forge/vision.py`: propiedades `gradient_checkpointing` y `vision_mode` (y setters `set_gradient_checkpointing`, `set_vision_mode`) en `VisionTower` que sincronizan `blk.gradient_checkpointing = (self._gradient_checkpointing and self._vision_mode == "trainable_vit")` en cada bloque de `self.blocks`; `VisionBlock.forward` invoca `torch.utils.checkpoint.checkpoint(self._forward, ..., use_reentrant=False)` cuando `self.gradient_checkpointing and self.training and torch.is_grad_enabled()`.

### Verificación en RTX 4070 (`tests/test_vlm_parity.py::test_vit_27layer_preset_b_checkpointing_vram_and_calls`)
- ViT real de **27 capas** (`vision_mode="trainable_vit"`, `LoRALinear r=16`, `model.gradient_checkpointing = True` activado tras `apply_adapters`).
- Entrada: 2 imágenes seguidas de `2.048` tokens visuales cada una (`8.192` parches c/u, `grid=[1, 64, 128]`), forward + backward:
  - Llamadas reales a `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`: **54 / 54** (27 bloques × 2 imágenes).
  - VRAM base: **1,67 GiB** → pico: **3,31 GiB** → **extra ViT VRAM = 1,64 GiB** (en lugar de `+26 GiB` / OOM).

---

## 2. Aceleración de QSA (`src/q4forge/flex_qsa.py` v2, Parte 2)

### Diseño v2 documento por documento
- **Ruta 2.1 (`T_d <= top_k_blocks * compress_ratio`, p. ej. `T_d <= 2.048`)**:
  `QSAttention.forward` omite el indexador y `flex_qsa_attention` llama directamente a `F.scaled_dot_product_attention(q_d, k_d, v_d, is_causal=True, enable_gqa=True)` (FlashAttention-2 / cuDNN nativo).
- **Ruta 2.2 (`T_d > top_k_blocks * compress_ratio`)**:
  - `QSAIndexer.forward_doc_blocks` entrega directamente los índices de bloque seleccionados `[1, T_d, group_budget]` (sin expandir 4× a índices de token).
  - Bitmask `int32` compacta por documento de forma `[T_pad, n_kblk]` (512 KiB para `T_d=4.096`, frente a los 64 MiB anteriores; cabe decenas de veces en L2).
  - `mask_mod` sin accesos HBM a `doc_ids` ni `kv_blk`: `comp_blk = kv_idx >> 2` en registros y 1 único load `int32` en caché L2 (`((bitmask[q_idx, comp_blk >> 5] >> (comp_blk & 31)) & 1) != 0`).
  - `BlockMask.from_kv_blocks` construido directamente desde la bitmask sin sincronizaciones CPU-GPU (`1` palabra `int32` = `1` bloque KV de 128 tokens).
  - Bucketing a múltiplos de `1024` (`dynamic=False`): en pruebas comparativas de 10 longitudes (`2.100..7.500`), `dynamic=True` compiló 1 grafo en `1,64 s` pero fue ~18% más lento en *steady state* (`104,23 ms` vs `86,02 ms` en `T=8.192`), mientras que `dynamic=False` con bucketing a 1024 (máximo 6 buckets en `2.049..8.192`) dio **0 grafos nuevos** tras calentar los 6 buckets y menor latencia por paso.
  - Además, en `_KERNEL_OPTIONS_SM80` (A100) se sustituyó `BLOCK_M=128, BLOCK_N=64, num_stages=2, bwd 64×64` (que excedía 255 registros/hilo con `head_dim=256`, provocando *register spilling* en backward: `369 ms`/llamada en `a100_benchmark.txt`) por `BLOCK_M=64, BLOCK_N=64, num_stages=1, bwd 32×32`.

### Benchmark comparativo en RTX 4070 (1 capa `QSAttention`, `bfloat16`, `fwd+bwd`)

| Caso | QSA v1 (ms) | QSA v2 (ms) | Speedup (RTX 4070) |
| :--- | ---: | ---: | ---: |
| `T = 1024` (1×1024, ruta SDPA) | 8,96 | **5,83** | **1,54×** |
| `T = 8192` (2×4096, ruta bitmask L2) | 114,48 | **100,85** | **1,14×** |
| `T = 8192` (1×8192, ruta bitmask L2) | 168,52 | **148,09** | **1,14×** |

*(Nota: en RTX 4070 a T=8192 la tabla v1 de 16 MiB aún cabía en los 36 MiB de L2; la ganancia principal de L2 y de eliminar el register spill SM80 en `head_dim=256` se manifiesta en A100 a T=16.384).*

### Paridad y estabilidad (`tests/test_qsa_flex.py`: 6/6 passed)
- `T_d = 1024`: `cos_fwd = 0,999986`, `cos_bwd = 0,999983`.
- `T_d = 2048` (límite exacto ruta SDPA): `cos_fwd = 0,999988`, `cos_bwd = 0,999984`.
- `T_d = 2049` (borde ruta bitmask dispersa): `cos_fwd = 0,999988`, `cos_bwd = 0,999985`.
- `T_d = 3072` (dispersión activa): `cos_fwd = 0,999987`, `cos_bwd = 0,999985`.
- `test_qsa_flex_packing_gold`: `abs_diff = 4,55e-04`, `cosine GLOBAL = 0,999467`.
- `test_qsa_flex_v2_10_lengths_no_recompile_explosion`: `unique_graphs = 0` sobre 10 longitudes nuevas en los 6 buckets.

---

## 3. Diagnóstico de `MulBackward0` + Selective Checkpointing + Limpieza de `train.py` (Parte 3)

### Qué causaba `MulBackward0` (`3,558 s` / 970 llamadas en `a100_benchmark.txt`)
Al perfilar Mini-VLM (`T=2048`, `group_by_stack_n=0`, `sort_by="self_cuda_time_total"` y desglose de eventos autograd con `record_shapes=True`):
1. Los 4 eventos `MulBackward0` de mayor `CUDA total` (`22,19 ms`, `14,94 ms`, `14,26 ms`, `13,62 ms` — uno por capa, con `Self CUDA = 0,00 ms`) correspondían al último nodo autograd de cada `DecoderLayer` (`injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)`, shape `[1, T, 4, 2048]`), que **disparaba el recompute completo de `torch.utils.checkpoint`** de esa capa. Es decir, los `3,558 s` de `a100_benchmark.txt` eran el tiempo inclusivo de recomputar las 40 capas bajo `MulBackward0`.
2. El coste real de `aten::mul` (`self_cuda_time_total`) en Mini-VLM fue `66,662 ms` sobre `620,068 ms` (`10,75%`), dominado por:
   - `W8A16MoEBlock` (`out_sorted.float() * weights_sorted[:, None]`, `[14920, 2048]`),
   - `GatedResidual` (`[1, 1865, 4, 2048]`),
   - `RMSNorm` (`[1, 1865, 8192]`).
   `SwiGLU` (`silu(gate) * up`, `[14920, 512]`) no apareció en el Top-15 (<2%), por lo que no se introdujo fusión Triton para `SwiGLU` (<10% neto) y se atacó la causa real del tiempo bajo `MulBackward0`: eliminar recomputaciones con `--ckpt-mode selective`.

### `--ckpt-mode full|selective|off` y mejoras operativas
- `selective`: no recomputa atención en ninguna de las 10 capas QSA ni en 1/3 de las capas GDN sin PLE (`layer_idx % 3 == 0 and ple is None`), manteniendo checkpoint únicamente en su bloque MoE (`_forward_mlp`) para proteger VRAM.
- Test `test_ckpt_mode_selective_parity_and_speedup`: gradientes idénticos a `full` (`cos > 0,9999` en todos los parámetros entrenables) y `full = 594,0 ms` → `selective = 578,1 ms` (`1,03×` en 4 capas Mini-VLM; ganancia mucho mayor en 40 capas / 10 QSA a 16K).
- `src/q4forge/train.py`:
  - Profiler Top-20 ordenado por `self_cuda_time_total` con `group_by_stack_n=0`.
  - `--also-preset-b` reutiliza en memoria el modelo ya cargado del Preset A (evita descargar/cargar dos veces los 33 shards; `_wrap_linear` en `lora.py` hecho idempotente).
  - `--benchmark` mide también `ckpt_mode="selective"` en `T` máximo.
  - `Trainer.train()` espera con `self.saver.wait()` tras el checkpoint final.
- `HF_XET_HIGH_PERFORMANCE=1` en `train.py`, `loader.py`, `merge.py` y `colab/setup_and_bench.sh`.
- Fix adicional detectado durante `pytest`: `EngramPrefetcher` en `src/q4forge/engram_cpu.py` ahora asigna `gpu_buf` dentro de `copy_stream`, usa `record_stream(cur)` en `consume()`, y captura `ring_slot` en `launch()`, eliminando una carrera intermitente entre `stream 0` y `copy_stream` que causaba `NaN` esporádico en `evaluate()`.

---

## 4. Paquete listo para RunPod A100

Archivo limpio generado en `/tmp/q4forge.tgz` (sin `.venv`, `scratch`, `.pytest_cache`, `.git`, ni `__pycache__`).
