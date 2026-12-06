# Spec #4 — Resultados: Cargador Shard-by-Shard, Empaquetador Offline, `train.py` (`--benchmark`) y Merge Limpio a BF16

Estado: **COMPLETADA**. `pytest -v` → **49 passed** (35 de Spec #1/#2/#3 sin ninguna regresión + 14 nuevos de Spec #4) en **410,9 s** en la RTX 4070 12 GB (ver §2). Sin FP8 hardware / TMA / wgmma.

---

## 1. Auditoría de `meta/model.safetensors.index.json` y tokenizador

### 1.1 Estructura del checkpoint (1.466 tensores, 33 shards físicos)
- Prefijos: `lm_head` (1), `model.language_model.*` (1.101), `model.visual.*` (333), `mtp.*` (31).
- **`lm_head.weight` NO está tied**: `tie_word_embeddings: false` y el tensor existe de forma independiente en el weight_map (además de `model.language_model.embed_tokens.weight`).
- `mtp.*`: 31 tensores (fc_embedding, fc_hidden, hyper_connection_mixer, capa completa) → los descarta el cargador.
- Expertos 3D: `model.language_model.layers.{0..39}.mlp.experts.gate_up_proj` `[256,1024,2048]` y `.down_proj` `[256,2048,512]` BF16.
- **Engram: exactamente 128 sub-shards** `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`, cada uno **`[1250028, 128]` BF16** (verificado con `safe_open` sobre `model-00011-of-00033.safetensors` real):
  - **Orden de filas: contiguo y numérico** — el sub-shard `i` cubre las filas `[i·1.250.028, (i+1)·1.250.028)` de la tabla unificada de 160.003.584 filas × 128 (`meta/modeling_qwen4_moe.py` usa un único `nn.Embedding`; los shards son cortes de guardado).
  - Distribución física: 12 sub-shards por shard (`shard_0..11 → model-00001`, `shard_12..23 → model-00002`, …), los últimos 8 (`shard_120..127`) en `model-00011-of-00033`.
  - Config: `ngram_size=3`, `heads_per_ngram=8` → 16 cabezas; `ngram_vocab_size_base=10.000.000`; divisible por 512; `ple_embed_dim=2048` → head_dim 128. Totales: 19,07 GiB int8 + ~305 MiB escalas fp16.

### 1.2 Tokenizador oficial (tiktoken, `trust_remote_code=True`)
- Clase `Qwen4Tokenizer` (tiktoken 0.14). Requiere `xgrammar` y `encoding_qwen4.py` (ambos añadidos a `meta/`; se descargan del repo del Hub, son archivos de código pequeños).
- IDs de control verificados: `<|image_pad|>`=248056, `<|vision_start|>`=248053, `<|vision_end|>`=248054, `<|im_start|>`=248045, `<|im_end|>`=248046 (eos), `<thinkstring>`-open=248068, close=248069.
- **Protocolo `Qwen4ChatEncoder`** (segmentos con flags `trainable`):
  - system (`<|im_start|>system\n…<|im_end|>\n`): NO trainable. Con thinking activo el protocolo inyecta el system `"Reasoning effort is set to high."` — es lo que el modelo ve también en inferencia, así que el empaquetador lo mantiene.
  - user (imagen + prompt): NO trainable. La imagen se renderiza como UNA pieza `<|vision_start|><|image_pad|><|vision_end|>`; el empaquetador expande el pad a `(H//32)*(W//32)` tokens.
  - assistant: `<|im_start|>assistant\n` (−100) + `<thinkstring>`-open (−100) + **reasoning (TRAINABLE)** + `<thinkstring>`-close (**TRAINABLE**) + **response (TRAINABLE)** + `<|im_end|>` (**TRAINABLE**) + `\n` (−100).
  - API usada por `dataset.py`: `enc.encode(messages)` → `tok.tokenize_segment(seg.text, allow_special=seg.allow_special)` por segmento (anti-inyección: los datos nunca reconocen tokens especiales).
- **`patchify`**: réplica bit-exacta de `Qwen2VLImageProcessor` (transformers 5.26.0, `Qwen2VLImageProcessorPil`): **max_abs_diff = 0,0** sobre imágenes reales con normalización `(x/255 − 0,5)/0,5`. Parámetros oficiales: `patch_size=16`, `merge_size=2`, `temporal_patch_size=2`, mean=std=0,5. `grid_thw=[1, H/16, W/16]` (unidades de parche); el `size` del preprocessor (65.536–16.777.216 px²) no toca imágenes del dataset (múltiplos de 32 dentro de 1,09–4,09 MP).

## 2. `pytest -v` (suite completa: 49 passed, 410,9 s)

```
Spec #1/#2 (16): test_env, test_packing_gold(2), test_parity_oracle(2),
  test_lm_head_filter(2), test_qsa_flex(3), test_vlm_packing_gold(2), test_vlm_parity(4)  PASSED
Spec #3 (19): test_moe_w8a16(6), test_engram_cpu(4*), test_lora_adapters(5),
  test_real_layer_w8a16(4)  PASSED
Spec #4 (14 nuevos):
  test_loader_sharded.py (5) PASSED
  test_dataset_packer.py (4) PASSED
  test_train_and_benchmark.py (3) PASSED
  test_merge_sharded.py (2) PASSED
```
Total: 16 (Spec #1/#2) + 19 (Spec #3) + 14 (Spec #4) = **49 passed**.

(*) `test_engram_cpu.py` arregló en Spec #4 un bug latente de Spec #3 (ver §5.1): en
`convert_engram_to_cpu_int8` el primer `EngramBackedEmbedding` no recibía el
prefetcher (rama `else`), usaba el lookup síncrono y la cola del prefetcher
crecía sin consumo. El test se adaptó mínimamente (relanza el prefetch
explícito para la comparación bit-exacta); los otros 3 tests de Spec #3 no
cambiaron.

## 3. Salida real de `--benchmark --mini` en la RTX 4070 (12 GB)

```
[bench] preset A: merger Full + Attn LoRA + shared_expert Full | entrenables: 46.5M | VRAM pesos: 2.64 GiB
[smoke] OK: backend QSA efectivo = flex (loss=6375.83, valid=510)

=== Test A: texto puro (T=1024, batch=1) ===
s/step: 0.406 | tok/s (T): 2.520 | tok/s válidos: 2.513
VRAM alloc 2.74 GiB | pico 4.88 GiB | RAM RSS 2.41 GiB
ratio vs Unsloth (6.9-8.2 s/step): 17.0x-20.2x más rápido por GPU

=== Test B: multimodal empaquetado (T=1024, imágenes ~256 tokens) ===
s/step: 0.608 | tok/s totales: 1.685 | tok/s assistant (válidos): 365
pico VRAM alloc 4.21 GiB / reserved 5.22 GiB | RAM RSS 2.58 GiB
proyección para 30M tokens: 4.94 h (297 min)
EngramPrefetcher: solapado (prefetch 1-paso-por-delante ACTIVO)

=== Test B: multimodal empaquetado (T=2048, imágenes ~256 tokens) ===
s/step: 0.564 | tok/s totales: 3.632 | tok/s assistant (válidos): 984
pico VRAM alloc 6.25 GiB / reserved 6.71 GiB | RAM RSS 2.66 GiB
proyección para 30M tokens: 2.29 h (138 min)
EngramPrefetcher: solapado (prefetch 1-paso-por-delante ACTIVO)

=== Top 12 operaciones CUDA (torch.profiler, 1 paso T=2048) ===
aten::mm (66,6% self CUDA) | LigerFusedLinearCrossEntropy | cutlass_80_wmma_bf16 |
ampere_bf16_s16816gemm | aten::mul | … (tabla completa impresa por el benchmark)
```

Notas del modo `--mini`: el Mini-VLM (4 capas, 16 expertos, ViT de 4 capas, vocab REAL de 248.320) ejercita TODa la lógica del benchmark con T reducidos (1.024/2.048 e imágenes de ~256 tokens visuales) porque la 4070 de 12 GB no cabe T=16.384 con vocab real. Los tamaños de la spec (T=8.192/16.384, imágenes 1,09–4,09 MP ≈ 2.048 tokens) son los del modo completo en A100 80GB. La cifra del ratio vs Unsloth del Test A corresponde al MINI (informativa del pipeline, no comparable con A100).

## 4. Comandos exactos para el benchmark real HOY en Colab A100 80GB

```bash
# 1) En tu PC: empaqueta el dataset (~2 min, tokenizador tiktoken oficial)
cd /home/pakura/Proyectos/q4forge
.venv/bin/q4forge-pack --raw-dir data_raw --out-dir data_packed --pack-len 16384

# 2) Sube a Colab el repo y el dataset:
tar czf q4forge.tgz --exclude .venv --exclude scratch --exclude .pytest_cache .
# drive: data_packed/ (o súbelo con Drive; solo son ~2-4 GB con los .tar)

# 3) En Colab (celda única):
!bash colab/setup_and_bench.sh
# instala el stack exacto (torch 2.11.0+cu128, causal-conv1d 1.7.0 Astral,
# fla 0.6.1, liger 0.8.6, transformers 5.26.0, tiktoken, hf_transfer) y corre:
#   q4forge-train --benchmark --repo Qwen/Qwen4-35B-A3B --preset A \
#       --delete-shards --also-preset-b
# (descarga shard a shard: pico de disco = 1 shard ≈ 3,5 GB; cuantiza los 256
#  expertos a INT8 en VRAM (30,1 GiB) y el Engram a INT8 en RAM (19,07 GiB);
#  borra cada shard tras cargarlo; smoke SM80 de flex_attention con fallback
#  verificado a los tiles SM89; Test A + Test B + proyección 30M + Top-12)

# 4) Entrenamiento real (2 h aprox con preset B, checkpoints cada 15 min en Drive):
!bash colab/setup_and_bench.sh   # (ya instalado: idempotente)
!python /content/q4forge/src/q4forge/train.py \
    --repo Qwen/Qwen4-35B-A3B --preset B --delete-shards \
    --data-dir /content/data_packed \
    --out-dir /content/drive/MyDrive/q4forge/runs/sft_anime \
    --triton-cache /content/triton_cache --save-every-minutes 15 \
    --eval-every-steps 50 --max-steps 100000 --grad-accum 4

# 5) Tras una desconexión (resume EXACTO: adaptador + optimizador + scheduler +
#    posición del dataloader; verificado bit-identico en el test local):
!python /content/q4forge/src/q4forge/train.py \
    --repo Qwen/Qwen4-35B-A3B --preset B \
    --data-dir /content/data_packed \
    --out-dir /content/drive/MyDrive/q4forge/runs/sft_anime \
    --resume /content/drive/MyDrive/q4forge/runs/sft_anime/checkpoints/latest \
    --save-every-minutes 15 --eval-every-steps 50 --max-steps 100000

# 6) Merge a BF16 shard-by-shard (sin 114 GB de RAM):
!q4forge-merge --adapter-dir /content/drive/MyDrive/q4forge/runs/sft_anime/checkpoints/latest \
    --base-repo Qwen/Qwen4-35B-A3B --out-dir /content/drive/MyDrive/q4forge/merged_bf16 \
    --delete-base-shards
```

## 5. Hallazgos técnicos de Spec #4 (para el futuro)

1. **Bug latente de Spec #3 corregido** (`engram_cpu.py`): el primer `EngramBackedEmbedding` creado por `convert_engram_to_cpu_int8` no recibía el prefetcher (asignación solo en la rama `else`) → el wrapper hacía lookup síncrono mientras `model.forward` seguía encolando lanzamientos → la cola crecía sin consumo y el guard `while len(≥2): future.result()` entraba en **bucle infinito a 100% CPU** (parecía una tormenta de compilación). Arreglos: (a) asignar `wrapper.prefetcher` siempre; (b) guard sin spin (una espera única); (c) puerta **"un consume por forward"** (`_allow_consume`): con gradient checkpointing, el re-run del PLE durante el backward NO puede robar la entrega del paso siguiente del modo solapado (cae al fallback síncrono).
2. **Borde de `flex_qsa` corregido** (§5.6): el bloque de compresión INCOMPLETO al final del pack puede empezar a <3 del padding; `pos3 = pos0+3` cruzaba `t_pad` y `allowed[..., pos3//128]` indexaba fuera de rango (assert CUDA). Ahora `pos0.clamp_min(0)` y `pos3.clamp_max(t_pad-1)`. El fallback SM80→SM89 de la rama A100 está en `_run_flex` (verificación en runtime + aviso + decisión cacheada por dispositivo).
3. **Normalización exacta de loss** validada en modo estricto fp32 (mismo criterio que el gold de Spec #1): en bf16, 3 micro-batches vs 1 batch equivalente eligen kernels cuBLAS distintos por forma (M distinto) y dejan un suelo de ruido cos ≈ 0,9997 SIN ningún bug (documentado en Spec #1); la lógica del Trainer (sum + división por `total_valid_tokens` + clip) es exacta.
4. **Horizonte del schedule**: el cosine se define sobre `--schedule-steps` (total de la ejecución), no sobre el segmento actual — si no, un pre-checkpoint de N pasos usaría otra trayectoria de LR y el `--resume` divergiría (verificado: con el horizonte común, el resume es **bit-identico** a la corrida ininterrumpida: 0 parámetros distintos).
5. **Merge BF16**: el umbral por módulo (>0,99995) se verifica en fp32 (aísla el redondeo del merge del ruido aritmético bf16 de dos órdenes de cálculo distintos); a nivel de modelo el suelo documentado de Spec #3 §5.7 (redondeo `round(W+δ)` amplificado por la puerta sqrt del PLE) deja cos ≈ 0,9997-0,9998, por eso el test modelo-completo usa >0,999 y añade la **igualdad tensor bit-exacta** contra `merge_adapter_into_state_dict` (la validación fuerte del pipeline shard-by-shard).
6. **`--benchmark --mini`** en la 4070: T=1.024/2.048 (la 4070 de 12 GB no cabe T=16.384 con vocab real); pico VRAM 6,25 GiB; el Engram CPU INT8 + prefetch solapado funcionan con el hilo 1-paso-por-delante activo.
7. **Checkpoint asíncrono**: las excepciones del hilo de escritura se propagan en `wait()` (nunca silenciosas) y el symlink `checkpoints/latest` se actualiza DENTRO del hilo, solo con el checkpoint ya escrito (un `--resume` jamás lee archivos a medias). El horizonte del cosine schedule es `--schedule-steps` (el total de la ejecución), no el segmento actual.
8. **HF cache**: `hf_hub_download` devuelve symlinks `snapshots/→blobs/`; para liberar disco de verdad hay que borrar ambos (lo hace el loader con `--delete-shards`).
9. El `offset_data` de `tarfile.addfile` NO se fija al escribir (copia interna el TarInfo); el empaquetador calcula `header_offset + 512` y se verifica decodificando cada imagen por `(tar, offset, size)` con `seek()` directo — acceso O(1) sin recorrer el `.tar`.
