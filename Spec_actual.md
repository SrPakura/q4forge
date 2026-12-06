# SPEC #4 — Cargador Shard-by-Shard, Empaquetador Offline, `train.py` (+ `--benchmark` A100) y Merge Limpio a BF16 (`q4forge`)

## Objetivo
Cerrar el ciclo completo de producción de `q4forge` dejando todo listo para ejecutar hoy mismo un benchmark real y el entrenamiento completo en **Google Colab A100 80GB** (sin llenar disco ni RAM y sobreviviendo a desconexiones), manteniendo el 100% verificado con tests locales en la RTX 4070 12 GB:

1. **Cargador *Shard-by-Shard* en streaming (`src/q4forge/loader.py`):**
   - Descarga/abre `Qwen/Qwen4-35B-A3B` un shard cada vez (`hf_transfer` + `safe_open`), descarta `mtp.*`, carga Visión + capas sensibles en BF16 a VRAM, cuantiza al vuelo los 256 expertos a **INT8 per-channel** en VRAM (`30,1 GiB`) y los 128 sub-shards del **Engram** a **INT8 per-row** en RAM CPU (`19,07 GiB` + `305 MiB` escalas fp16), y borra cada shard del disco al terminar (**pico disco < 10 GB**).
2. **Empaquetador Offline y DataLoader `.tar` (`src/q4forge/dataset.py`):**
   - Implementa exactamente `dataset_arqui.md`: lee `data_raw/raw_distill.jsonl` + `data_raw/images/`, tokeniza con `tiktoken` oficial (`trust_remote_code=True`), separa `train`/`val` (98/2), empaqueta con *Best-Fit Decreasing* a `12.288` o `16.384` tokens, escribe `.tar` sin compresión + `.bin` + `manifest.json` con acceso por offset `O(1)` y `patchify` exacto al `Qwen2VLImageProcessor` oficial.
3. **Motor de Entrenamiento + Benchmark A100 (`src/q4forge/train.py`):**
   - Modo **`--benchmark`**: smoke de `flex_attention` SM80 (validando la rama de 164 KiB de Spec #3 §5.6 con fallback seguro), **Test A** (texto puro `T=1024, batch=1` comparable directo al blog de Unsloth) y **Test B** (carga multimodal anime empaquetada `T=8192` y `T=16384` con imágenes 1,09–4,09 MP, `tok/s`, VRAM/RAM, proyección de horas para 30M tokens y **Top 12 ops de `torch.profiler`**).
   - Modo entrenamiento real: normalización exacta de loss a nivel de token sobre todo el *global batch* (`loss_reduction="sum"` / `total_valid_tokens`), `AdamW(fused=True)` con LRs diferenciados, solape del `EngramPrefetcher`, eval periódica sobre `val_packed.bin`, y **checkpointing asíncrono cada 15 min** con `--resume` determinista.
4. **Merge limpio a BF16 *shard-by-shard* (`src/q4forge/merge.py`):**
   - Fusiona el adaptador entrenado sobre el checkpoint BF16 original leyendo y escribiendo shard por shard (sin requerir 114 GB de RAM).
5. **Arrancador de 1 paso para Colab A100 (`colab/setup_and_bench.sh`):**
   - Script limpio listo para ejecutar en Colab A100 80GB con el stack exacto validado (`torch 2.11+cu128`, `causal-conv1d 1.7.0` Astral, `fla 0.6.1`, `liger-kernel 0.8.6`, `transformers 5.26.0`, `hf_transfer`, `TRITON_CACHE_DIR`).

---

## Restricciones obligatorias (NO negociables)
- **Compatibilidad SM80 (A100) + SM89 (RTX 4070):** mantener 0 uso de FP8 hardware / TMA / wgmma.
- **No descargar los 114 GB en local:** todos los tests de esta Spec se verifican en la RTX 4070 usando un mini-checkpoint shardeado sintético (3 shards en `tmp_path`) y un mini-dataset sintético de imágenes múltiplos de 32.
- **Retrocompatibilidad total:** los **35 tests** de Spec #1, #2 y #3 deben seguir pasando en verde.
- **Respetar los hallazgos §5.1–§5.10 de Spec #3:**
  - Nunca lanzar backward desde un escalar expandido hacia `torch._grouped_mm` (§5.1).
  - Fijar `TRITON_CACHE_DIR` configurable para amortizar el autotune de Triton (§5.5).
  - Proteger la rama SM80 de `flex_qsa.py` con verificación en runtime y fallback automático a los tiles SM89 si el kernel SM80 fallara al compilar por shared memory (§5.6).

---

## Parte 1: Cargador *Shard-by-Shard* (`src/q4forge/loader.py`)

### 1.1 Auditoría previa de `meta/model.safetensors.index.json`
Inspeccionar el mapa real de tensores y documentar en `spec4_resultados.md`:
- Prefijos exactos de: `visual.*`, `model.language_model.*`, `lm_head.weight`, `mtp.*`, expertos 3D (`gate_up_proj`, `down_proj`), y los **128 sub-shards exactos** de `ngram_embedding` (nombres, orden numérico de 0 a 127 y en qué shards físicos `00001..00011` viven).
- Confirmar si `lm_head.weight` está *tied* con `embed_tokens` o es tensor independiente en el checkpoint real.

### 1.2 `load_qwen4_sharded(...)`
Firma limpia:
`load_qwen4_sharded(repo_or_dir, device="cuda", delete_shards_after_load=False, drop_vision=False, cache_dir=None, local_index_path=None) -> Qwen4TrainModel`

Comportamiento exacto:
1. Instancia `Qwen4TrainModel` en meta device (`with torch.device("meta"):`) o con estructuras vacías para **no reservar 70 GB de BF16 innecesarios** antes de cargar!
2. Reemplaza los bloques MoE por `W8A16MoEBlock` vacíos (reservando solo los buffers `int8` + `scale` en GPU: `30,1 GiB` para 40 capas) y pre-asigna en RAM CPU la tabla contigua `Int8CpuEngramTable` (`qtable` `int8` + `scales` `fp16`, paginable, NO pinned).
3. Agrupa las claves de `weight_map` por archivo de shard y procesa **1 shard a la vez**:
   - Si `repo_or_dir` es un repo de Hugging Face, descarga ese único shard con `hf_hub_download` (activando `HF_HUB_ENABLE_HF_TRANSFER=1`); si es un directorio local, lo abre directo.
   - Abre con `safe_open(shard_path, framework="pt", device="cpu")` y lee tensor a tensor:
     - **Ignora** `mtp.*` (y `visual.*` si `drop_vision=True`).
     - **Expertos (`*.mlp.experts.gate_up_proj` / `down_proj`):** sube el tensor BF16 temporal a GPU (o cuantiza por chunks si hiciera falta), llama a `quantize_expert_weights_int8`, copia a los buffers del `W8A16MoEBlock` correspondiente y libera el temporal BF16 inmediatamente (`del` + `empty_cache` periódico).
     - **Sub-shards de Engram (`*ngram_embedding*`):** cuantiza cada sub-shard a INT8 per-row (por chunks en GPU para máxima velocidad, ~segundos para 20B params) y lo escribe en el slice exacto de filas `[offset : offset + rows]` de `qtable`/`scales` en RAM CPU.
     - **Resto de tensores (Visión, GDN, QSA, Router, HyperConnections, Shared Expert, Embeddings, LM Head, PLE proyecciones):** copia en **BF16** a su parámetro/buffer correspondiente en GPU.
   - Si `delete_shards_after_load=True` (modo Colab): borra el archivo descargado del shard de `cache_dir` antes de pasar al siguiente shard!
4. **Verificación estricta al finalizar:**
   - Comprobar que **ningún** parámetro/buffer del modelo quedó en `meta` ni sin cargar (lanzar `RuntimeError` detallando claves faltantes si falta algo, excepto buffers derivados como `inv_freq` o estados runtime).
   - Conectar `EngramPrefetcher` sobre la tabla CPU cargada.
   - Imprimir resumen: nº shards leídos, tiempo total de carga, VRAM alloc/reserved, RAM RSS y pico de disco usado.

---

## Parte 2: Empaquetador Offline y DataLoader `.tar` (`src/q4forge/dataset.py`)

Implementar siguiendo exactamente `dataset_arqui.md`:

### 2.1 Auditoría del tokenizador oficial en `meta/`
- Verificar en `meta/tokenizer_config.json` / `meta/tokenization_qwen4.py` cómo se formatea un turno de conversación multimodal con `image` + `reasoning` (thinking) + `response` usando `AutoTokenizer.from_pretrained("meta", trust_remote_code=True)` y `apply_chat_template`.
- Verificar exactamente los IDs de tokens de control generados (`<|image_pad|>`, inicio/fin de pensamiento, inicio/fin de turno `assistant`, EOS) y documentarlo en `spec4_resultados.md`.
- Verificar los parámetros exactos de normalización (`image_mean`, `image_std`, `patch_size=16`, `merge_size=2`, `temporal_patch_size=2`) y el orden `patchify` block-major contra `AutoImageProcessor` (o el procesador oficial de `transformers 5.26.0`).

### 2.2 Empaquetador (`pack_raw_dataset(...)` + CLI `q4forge-pack`)
- Entrada: `raw_dir` (`raw_distill.jsonl` + `images/`), `out_dir`, `pack_len=16384`, `max_doc_len=8000`, `val_ratio=0.02`, `tar_max_bytes=1_500_000_000`, `seed=42`.
- Proceso:
  1. Valida imágenes (RGB, sin rotas, `width % 32 == 0` y `height % 32 == 0`, dentro del presupuesto) y descarta/reporta ejemplos > `max_doc_len`.
  2. Tokeniza cada ejemplo con `tiktoken` oficial, expandiendo exactamente `(H // 32) * (W // 32)` tokens `<|image_pad|>`.
  3. Construye `labels` con `-100` en todo `system` + `user` + `<|image_pad|>` + **primer token del documento** (para aislamiento causal tras shift), dejando activos **únicamente** los tokens de `reasoning + response + fin de turno/eos` del `assistant`.
  4. Calcula `position_ids` 3D de MRoPE (`[3, len_doc]`) usando nuestra función verificada de `packing.py`.
  5. Divide `train` / `val` (determinista por `seed`, garantizando 0 solapamiento de `id`).
  6. Empaqueta `train` y `val` por separado con **Best-Fit Decreasing** en bloques de hasta `pack_len` tokens (guardando `input_ids`, `labels`, `position_ids`, `doc_ids`, `cu_seqlens`, `seq_idx` en `train_packed.bin` / `val_packed.bin` y metadatos en `manifest.json`).
  7. Escribe `shards/images_000.tar`, `images_001.tar`... **sin compresión** (`mode="w"`), guardando en `manifest.json` para cada imagen su `(tar_file, byte_offset, byte_size, grid_thw)` para lectura directa `O(1)` con `seek()` sin recorrer el `.tar`!
  8. Ejecuta e imprime el **Checklist de verificación** de `dataset_arqui.md` (0 rotas, 0 > max_doc_len, decodificación de control tokens en muestras, % tokens válidos, 0 solapamiento train/val).

### 2.3 `PackedTarDataset` + `collate_packed`
- Lee cada bloque empaquetado de `train_packed.bin` / `val_packed.bin` vía `mmap`/offsets, abre las imágenes del bloque directamente por `(tar_file, byte_offset, byte_size)` en workers paralelos (`DataLoader(..., num_workers=4, pin_memory=False)`), aplica el `patchify` exacto de Qwen4-VL (múltiplo de 32 → cero reescalado) y entrega un `PackedBatch` listo para `Qwen4TrainModel` + `EngramPrefetcher`.
- Determinista por `(epoch, step_idx)` para reanudación exacta con `--resume`.

---

## Parte 3: Motor de Entrenamiento y `--benchmark` A100 (`src/q4forge/train.py` + CLI `q4forge-train`)

### 3.1 Presets de Adaptador (`--preset A|B|C`)
- **`A` (rápido / 189M / 378 MB):** `visual.merger` Full + Attn LoRA `r=32` + `shared_expert` Full (`train_vision_lora=False`, `train_expert_lora=False`).
- **`B` (máximo detalle anime / 196,7M / 393 MB — RECOMENDADO):** igual que `A` + `train_vision_lora=True` (`r=16`, `vision_mode="trainable_vit"`).
- **`C` (capacidad máxima / 658M / 1,29 GiB):** igual que `B` + `train_expert_lora=True` (`r=8`).
- Permitir sobrescribir flags individuales desde CLI (`--attn-r`, `--vit-r`, `--expert-r`, `--lr`, `--grad-accum`, `--pack-len`, etc.).

### 3.2 Modo `--benchmark` (la prueba de 5 minutos en Colab A100)
`q4forge-train --benchmark --repo Qwen/Qwen4-35B-A3B --preset A [--also-preset-b] [--delete-shards]`
1. Configura `TRITON_CACHE_DIR` (configurable por `--triton-cache`).
2. Carga el modelo completo con `load_qwen4_sharded(..., delete_shards_after_load=...)` y aplica los adaptadores del preset.
3. **Smoke SM80 de `flex_attention`:** ejecuta 1 forward+backward corto (`T=512`) verificando que los tiles elegidos para `shared_memory_per_block_optin` compilan y no dan NaN; si los tiles grandes de SM80 fallaran por shared memory, hace fallback automático y avisa por consola.
4. **Test A — Comparativa directa vs Unsloth:**
   - Texto puro, `T = 1.024`, `batch = 1`, 3 pasos warmup + 5 pasos cronometrados (`torch.cuda.synchronize()`).
   - Imprime: `s/step`, `tok/s`, VRAM alloc/reserved, RAM RSS y ratio de aceleración frente a los 6,9–8,2 s/step del blog de Unsloth.
5. **Test B — Carga REAL multimodal de anime (`T = 8.192` y `T = 16.384`):**
   - Genera bloques sintéticos empaquetados realistas (imágenes de 1,09 a 4,09 MP = ~70% tokens visuales + ~30% tokens `assistant` válidos).
   - Warmup (3 pasos) + 5 pasos cronometrados (con `EngramPrefetcher` asíncrono solapado!).
   - Imprime tabla limpia: `s/step`, **`tok/s` totales**, `tok/s` assistant, pico VRAM (alloc/reserved), RAM RSS, **proyección de horas para 30M tokens**, y **Top 12 operaciones CUDA de `torch.profiler`** capturadas sobre 1 paso completo.
   - *(También permitir `--benchmark --mini` para probar toda la lógica de `--benchmark` en <30 s sobre Mini-VLM en la RTX 4070!).*

### 3.3 Bucle de Entrenamiento Real
- **Normalización global exacta de loss por token:**
  - En cada micro-step `k` de `grad_accum`: forward con `loss_reduction="sum"`, obtener `(loss_sum, num_valid_tokens)`.
  - Si `num_valid_tokens > 0`: `loss_sum.backward()` (acumulando gradientes no normalizados; los gradientes que salen de Liger FLCE son densos, cumpliendo §5.1).
  - Al completar los `grad_accum` micro-steps: dividir todos los `.grad` por `total_valid_tokens_in_step` (si `> 0`), aplicar `clip_grad_norm_(params, max_norm=1.0)`, `optimizer.step()`, `scheduler.step()`, `optimizer.zero_grad(set_to_none=True)`.
- **Optimizador y schedule:** `torch.optim.AdamW(..., fused=True)` con grupos de parámetros diferenciados (`lora`, `merger`, `shared_expert`, sin weight decay en biases/norms) y cosine decay con warmup lineal.
- **Prefetch Engram solapado:** lanzar `engram_prefetcher.prefetch_async_thread(next_batch)` antes del forward del micro-step actual.
- **Checkpointing asíncrono + `--resume`:**
  - Cada `--save-every-minutes` (default 15) o `--save-every-steps`: clona a CPU los pesos entrenables (`save_adapter`) + `optimizer.state_dict()` + `scheduler.state_dict()` + `trainer_state.json` (`global_step`, `epoch`, `dataset_idx`, `tokens_seen`, `best_val_loss`) y los escribe en un hilo en segundo plano (sin pausar la GPU; en Colab apunta a Google Drive).
  - `--resume <ckpt_dir>` restaura adaptador + optimizador + scheduler + posición exacta del dataloader.
- **Evaluación periódica:** cada `--eval-every-steps` evalúa `val_packed.bin` en `torch.no_grad()` calculando la loss media exacta por token válido.

---

## Parte 4: Merge Limpio a BF16 *Shard-by-Shard* (`src/q4forge/merge.py` + CLI `q4forge-merge`)

`q4forge-merge --adapter-dir <dir> --base-repo <repo_o_dir> --out-dir <dir> [--delete-base-shards]`
- Lee `adapter_config.json` y `adapter.safetensors` (~380 MB – 1,3 GiB) en CPU.
- Recorre los shards BF16 del modelo base **1 shard a la vez** (`safe_open`):
  - Para pesos Full FT (`visual.merger.*`, `shared_expert.*`): sustituye directamente por el peso entrenado en BF16.
  - Para pesos con `LoRALinear`: calcula `W_merged = (W_bf16.float() + (lora_B.float() @ lora_A.float()) * scaling).to(torch.bfloat16)`.
  - Para pesos apilados con `GroupedLoRA` (si preset `C`): calcula `W_merged[e] = (W_bf16[e].float() + (B[e].float() @ A[e].float()) * scaling).to(torch.bfloat16)` para los 256 expertos.
  - El resto de tensores (incluyendo Engram, MTP, router, etc.) se copian intactos al shard de salida.
- Guarda el shard mergeado con `save_file` y copia `config.json`, `model.safetensors.index.json` y archivos de tokenizador al `out_dir` para que quede un checkpoint Hugging Face 100% estándar listo para inferencia/recuantización.

---

## Parte 5: Script de Despliegue Rápido en Colab A100 (`colab/setup_and_bench.sh`)

Crear un script autocontenido y documentado para Colab A100 80GB:
- Instala `uv` (si no está) + el stack exacto validado en Spec #1 (`torch==2.11.0+cu128`, `causal-conv1d==1.7.0` desde Astral, `flash-linear-attention==0.6.1`, `liger-kernel==0.8.6`, `transformers==5.26.0`, `hf_transfer`, `safetensors`, `tiktoken`, `pillow`) y `q4forge` editable.
- Configura `HF_HUB_ENABLE_HF_TRANSFER=1` y `TRITON_CACHE_DIR`.
- Incluye los comandos listos para: (1) correr `--benchmark` en A100, (2) copiar `.tar` al SSD local `/content/data_packed` y lanzar el entrenamiento real con `--resume` y checkpoints en Drive.

---

## Parte 6: Criterios de aceptación (Tests obligatorios en RTX 4070)

Todos los tests deben pasar en verde con `pytest -v -s`:

1. **Los 35 tests de Spec #1, #2 y #3:** 100% en verde sin regresiones.
2. **`tests/test_loader_sharded.py`:**
   - Crea un mini-VLM BF16 con 4 capas, lo exporta como un checkpoint shardeado sintético de **3 shards** (incluyendo múltiples sub-shards de `ngram_embedding`, expertos 3D apilados y un tensor dummy `mtp.dummy` que debe ser descartado).
   - Carga con `load_qwen4_sharded(..., delete_shards_after_load=True)` y verifica:
     - Los archivos de shard fueron borrados tras cargar.
     - 0 tensores en `meta` ni sin inicializar.
     - Paridad forward+backward contra el modelo cuantizado directamente (`cosine > 0.9999`), confirmando que los sub-shards del Engram quedaron en el orden exacto de filas.
3. **`tests/test_dataset_packer.py`:**
   - Genera un mini-dataset sintético (`data_raw/` con 12 imágenes RGB WebP múltiplos de 32 de distintas resoluciones + `raw_distill.jsonl` con `reasoning` y `response`).
   - Ejecuta `pack_raw_dataset(...)` con el tokenizador real de `meta/`, verifica el checklist completo (`train`/`val` disjuntos, control tokens presentes, `labels == -100` en imagen/prompt/fronteras, `.tar` sin compresión con acceso por offset `O(1)`).
   - Verifica que nuestro `patchify` coincide (`max_abs_diff < 1e-5`) con el `AutoImageProcessor` oficial de `transformers 5.26.0` sobre una imagen real de test.
   - Itera `PackedTarDataset` y ejecuta 2 pasos de forward+backward sobre Mini-VLM.
4. **`tests/test_train_and_benchmark.py`:**
   - Verifica normalización exacta de loss con `grad_accum = 3` donde los 3 micro-batches tienen distinto nº de tokens válidos (comparando contra 1 batch equivalente: gradientes idénticos, `cosine > 0.9999`).
   - Ejecuta un mini-entrenamiento end-to-end (Preset `B`, 4 pasos, con eval sobre `val_packed.bin`, checkpoint asíncrono en paso 2, y `--resume` desde paso 2 hasta paso 4 verificando pérdida decreciente y continuidad exacta del estado).
   - Ejecuta el modo `--benchmark --mini` end-to-end verificando que imprime Test A, Test B, proyección 30M y Top-12 de `torch.profiler` sin errores.
5. **`tests/test_merge_sharded.py`:**
   - Aplica Preset `B` (y Preset `C`) sobre el mini-VLM, corre 2 pasos de entrenamiento para tener deltas no nulos en `visual.merger`, ViT LoRA, Atención LoRA, `shared_expert` y `GroupedLoRA`, guarda el adaptador y ejecuta `merge_sharded_checkpoint()` sobre el mini-checkpoint BF16 de 3 shards.
   - Recarga el checkpoint BF16 mergeado y verifica que su forward coincide (`cosine > 0.99995`, sin NaN/Inf) con el modelo BF16 base + adaptadores sin mergear.

---

## Entregable al finalizar Spec #4
Devuelve un resumen conciso (en `spec4_resultados.md` y en el mensaje final) con:
1. Hallazgos de la auditoría de `meta/model.safetensors.index.json` (estructura exacta de los 128 sub-shards de Engram y si `lm_head` está tied) y del tokenizador `tiktoken` + `apply_chat_template` para `reasoning` + `image`.
2. Resultado de `pytest -v -s` (todos los tests de Spec #1 + #2 + #3 + #4).
3. Salida real de `--benchmark --mini` en la RTX 4070.
4. Comandos exactos para subir el repo a Colab A100 80GB y ejecutar la prueba real de 5 minutos (`--benchmark`) hoy mismo.

---

PD: La a100 esta en la nube (google cloud), si la necesitas avisame.
