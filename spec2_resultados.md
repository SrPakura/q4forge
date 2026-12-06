# Spec #2 — Resultados: Multimodal VLM (4,09 MP), Filtrado del lm_head y QSA con flex_attention

Estado: **COMPLETADA**. `pytest -v -s` → **16 passed** (5 de Spec #1 + 11 de Spec #2) en la RTX 4070 12 GB, sin regresiones.

Entorno: torch 2.11.0+cu128, transformers 5.26.0, liger-kernel, RTX 4070 (SM89, 11,64 GiB), Python 3.12.

---

## 1. Hallazgos de la auditoría de `meta/modeling_qwen4_moe.py` (Parte 0)

### 1.1 Estructura real de `visual` (Qwen4MoeVisionModel, `vision_config`)

- `patch_embed`: Conv3d(3→1152, kernel=(temporal 2, patch 16, 16), stride=kernel, bias).
- `pos_embed`: Embedding(2304, 1152) — rejilla aprendida 48×48 re-muestreada por imagen
  (`get_vision_interpolation_indices_and_weights`, bilinear, `align_corners=True`).
- `rotary_emb`: RoPE axial (`rope_parameters` por defecto `{rope_theta: 10000, rope_type: "axial"}`,
  NO viene en config.json); inv_freq sobre 36 → 18 freqs; cos/sin = `cat(f, f)` → 72 dims por
  cabeza; rotación COMPLETA en fp32.
- `blocks`: 27 × (LayerNorm(1152, eps 1e-6) + attn + LayerNorm + MLP). Atención: qkv con bias,
  16 cabezas de 72, NO causal, aislada por imagen (cu_seqlens por frame). MLP: 1152→4304→1152
  con `gelu_pytorch_tanh`.
- `merger`: LayerNorm(1152) PRE-shuffle → view(-1, 4608) → fc1 4608→4608 → **`nn.GELU()` exacta
  (NO tanh)** → fc2 4608→2048.
- **DeepStack NO existe**: `deepstack_visual_indexes: []` y el código no lo usa. Inyección única:
  embeddings merged sustituyen los `image_token_id` (248056) vía `masked_scatter`.
- **Tamaño real de `visual` en BF16**: **446.509.040 params = 851,65 MiB (0,83 GiB)**
  (bloque: 15.237.200 params; merger ~30,7M; patch_embed 1,77M; pos_embed 2,65M).
- `pixel_values` llega en orden **block-major del spatial merge 2×2** (el `patchify` del
  Qwen2VLImageProcessor permuta los parches); pos_embed, RoPE axial y merger asumen ese orden.

### 1.2 MRoPE 3D (`get_rope_index` + recomposición)

- Por batch-item: runs contiguos por `mm_token_type_ids` (0 texto, 1 imagen, 2 video). Texto:
  `arange(len)+current_pos` en las 3 filas. Imagen: `get_vision_position_ids(current_pos, grid,
  1, merge=2)`: fila T = start, fila H = `arange(H//2)+start`, fila W = `arange(W//2)+start`;
  `current_pos += max(H, W)//2`. Nº tokens visuales por imagen = (H//2)·(W//2).
- `Qwen4MoeTextRotaryEmbedding`: freqs [3, B, T, 32] (rotación parcial 0.25 de head_dim 256);
  `recomposition_frequencies`: base = fila T; índices {1,4,...,31} (11) ← fila H, {2,5,...,29}
  (10) ← fila W (`mrope_section` [11,11,10]); `cat(f, f)` → 64 dims.
- `mrope_interleaved: true` está en config pero el oráculo **no lo usa** (solo en
  `ignore_keys_at_rope_validation`).
- Texto puro: 3 filas idénticas → se reduce EXACTAMENTE al RoPE de Spec #1 (verificado: Spec #1
  sigue bit-exacta). Nuestra replicación da `torch.equal` contra `get_rope_index` (test de oro).

### 1.3 `|<image_pad|>` (248056) vs el Engram (`layers.1.ple`)

- `Qwen4MoeModel.forward` pasa `ple_input_ids = input_ids` CRUDO (incluye los placeholders).
- El text model solo los reemplaza por EOS donde `conv_mask` (máscara de PADDING) está activa;
  sin padding `conv_mask is None`. **El oráculo deja pasar los tokens de imagen al hash n-grama
  como tokens ordinarios**: ni enmascara ni resetea. q4forge replica esto (pasa `input_ids`
  directamente al PLE). La paridad bit-exacta del VLM lo confirma.

### 1.4 Indexador QSA — ¿top-k compartido por cabezas?

- k por bloque: `k_layernorm(mean de las 4 keys del bloque)`; scores = `relu(q·k).sum(dim=-2)
  / sqrt(128)` sumando las **4 cabezas del indexador** → UN score por (query, bloque):
  **una única lista top-k POR TOKEN QUERY, compartida por las 16 cabezas Q y las 2 KV**.
- Bloque parcial actual (tail): ranks `complete_groups*4 + {0,1,2} < query_count`, añadido
  FUERA del presupuesto, incluye al propio token q. Si el grupo de q está completo (rank ≡ 3
  mod 4), entra como candidato y el tail va vacío. Candidatos: solo bloques completos.
- En packed, `_create_varlen_compression_mask` hace que cada doc empiece en bloque limpio
  (consistente con el enfoque por-doc de q4forge).
- La selección codifica la causalidad (no hay máscara causal aparte).

### 1.5 Peculiaridad degenerada del oráculo (relevante para flex)

La máscara eager es ADITIVA con `finfo.min` (no −inf). Un query al final de un bloque completo
cuyo propio bloque no entra en el top-k deja la fila TODA a `finfo.min` → el softmax degenera en
**uniforme sobre todo el documento** (en el oráculo con packing, sobre toda la fila, otros docs
incluidos). No NaN, pero flex (máscara dura) no puede replicarlo por sí solo: q4forge-flex
añade un fallback explícito (filas degeneradas → todo el doc, sin causalidad) que reproduce el
comportamiento del eager por-doc. Verificado: flex == eager a 6e-7 en fp32.

---

## 2. Implementación (resumen)

- `config.py`: `make_vision_config()` (desde el vision_config real) y `make_mini_vlm_config()`
  (Mini-Qwen4 de texto + ViT depth 4 para tests / 27 real para estrés; con vocab reducido los
  ids de tokens de visión se re-mapean dentro del vocab).
- `packing.py`: `VLMDocument`/`VLMImage`, `synthetic_pixel_values()` con el layout EXACTO del
  `patchify` del procesador (orden block-major), `position_ids` [3, 1, T] MRoPE por documento
  (lógica exacta de `get_rope_index`, empezando en 0 en cada doc), campos `pixel_values` /
  `image_grid_thw`. Texto puro → [1, T] (retrocompatible con Spec #1).
- `vision.py`: torre visual fiel (nombres de parámetros idénticos → state_dict compatible).
  Atención del ViT con `F.scaled_dot_product_attention` aislada POR IMAGEN (nunca eager O(N²)).
  Dos modos: `frozen_vit_trainable_merger` (bloques en `no_grad`, merger con gradientes) y
  `trainable_vit` (gradient checkpointing por bloque). Toda la torre corre IMAGEN A IMAGEN
  (determinismo respecto a la composición del pack; ver §5.2).
- `model.py`: `Qwen4TrainModel` acepta config multimodal (`self.visual`), inyección
  `masked_scatter` en los `image_token_id`, `TextRotaryEmbedding` con recomposición MRoPE
  [11,11,10] (texto puro bit-exacto), `load_from_vlm_oracle()`, filtrado del lm_head
  (`num_valid_tokens`, `loss_reduction="mean"/"sum"`, borde 0 válidos), `qsa_backend`.
- `flex_qsa.py`: QSA con `torch.compile(flex_attention)` + `BlockMask.from_kv_blocks`
  (BLOCK_SIZE 128) + `mask_mod` (mismo doc Y causal Y bloque seleccionado, con fallback
  degenerate). Indexador intacto (sin gradiente, por documento). `kernel_options` validados
  para head_dim=256 en SM89 (los del autotune exceden los 99 KiB de shared memory: 156 KB fwd,
  114 KB bwd) y `recompile_limit` 64 (con 8, agotado por los primeros 8 grafos, flex caía a la
  implementación no fusionada O(T²) y reventaba la memoria).

**Plan B (kernel Triton propio): NO necesario** — flex compila y entrena (fwd+bwd) con
head_dim=256 y `enable_gqa=True` en torch 2.11/SM89 con `kernel_options` reducidos.

## 3. Resultado de `pytest -v -s` (16/16 en verde, 114 s)

```
test_env.py::test_environment_and_report PASSED
test_lm_head_filter.py::test_lm_head_filter_equivalence PASSED
test_lm_head_filter.py::test_lm_head_filter_benchmark_8192 PASSED
test_packing_gold.py::test_packing_gold_bf16 PASSED
test_packing_gold.py::test_packing_gold_fp32_diagnostic PASSED
test_parity_oracle.py::test_parity_logits_loss_grads PASSED
test_parity_oracle.py::test_liger_vocab_248320_memory PASSED
test_qsa_flex.py::test_qsa_flex_parity_active_sparsity PASSED
test_qsa_flex.py::test_qsa_flex_packing_gold PASSED
test_qsa_flex.py::test_qsa_flex_long_context_8192 PASSED
test_vlm_packing_gold.py::test_vlm_packing_gold_bf16 PASSED
test_vlm_packing_gold.py::test_vlm_packing_gold_fp32_diagnostic PASSED
test_vlm_parity.py::test_vlm_parity_bf16_real_vocab PASSED
test_vlm_parity.py::test_vlm_parity_fp32_diagnostic PASSED
test_vlm_parity.py::test_vlm_stress_409mp_frozen PASSED
test_vlm_parity.py::test_vlm_stress_409mp_trainable PASSED
```

### Paridad VLM (test_vlm_parity, mini VLM: 4 ViT + 4 texto; 2 imágenes de distinta
### resolución + texto, T=51 no múltiplo de 4)

- MRoPE [3,1,51] == `get_rope_index`: `torch.equal` OK.
- Torre visual por imagen vs oráculo: **max_abs_diff = 0.0** (bit-idéntica).
- **BF16 (vocab real 248.320)**: logits max_abs_diff = **0.0**, cosine = **1.000000**;
  loss diff 9,5e-7; gradientes (visual, merger, embed, GDN, QSA, ple, hyper_connection,
  lm_head) cosine ≥ 0,99989 — sin NaN/Inf.
- **FP32 diagnóstico (vocab 8.192)**: logits max_abs 3,1e-4, cosine 1.000000; loss diff
  1,9e-6; TODOS los gradientes cosine = 1.000000.

### Test de Oro del Packing Multimodal (test_vlm_packing_gold; doc0: 1 imagen [1,8,10]+texto
### (33), doc1: texto (27), doc2: 2 imágenes [1,12,8]+[1,6,6]+texto (43); longitudes no
### múltiplos de 4)

- FP32 diagnóstico: logits cosine 1.000000 por doc (max_abs ≤ 1,1e-3); loss diff 9,7e-6;
  TODOS los gradientes (incluyendo visual y merger) cosine = 1.000000; ratio de error en
  fronteras 1,61x (< 3x).
- BF16: logits cosine ≥ 0.99979 por doc; loss diff 3,6e-4; cosine global de gradientes
  0.99984; peor |ga-gb|/gmax = 2,4e-2; fronteras 1,49x (< 3x).

### Filtrado del lm_head (test_lm_head_filter)

- Equivalencia exacta con 70% masked (T=512): abs(loss_full − loss_filtered) = **0.0**;
  gradientes hidden (filas válidas) y lm_head.weight cosine = **1.00000000**; filas -100 con
  gradiente exactamente 0; `reduction='sum'` == mean·n_valid; borde 0 válidos → loss 0 con grafo.
- Benchmark T=8192, vocab 248.320, 70% masked, BF16: **sin filtrar 712 ms / 3075 MiB;
  filtrado 762 ms / 3024 MiB → speedup 0,93x, ahorro 51 MiB (2%)**. Ver §5.3.

### QSA flex_attention (test_qsa_flex)

- Paridad con dispersión REAL activa (T=3072 > 512·4: 1021 filas con descarte; la última fila
  descarta 1024 de 3072 candidatos): salida cosine **0.999987**, gradientes (q,k,v vía hidden)
  cosine **0.999985**, sin NaN/Inf. (FP32: flex == eager a 6e-7.)
- Test de Oro del Packing con flex + dispersión activa (budget 256, docs 500/400/300):
  loss diff 4,3e-4; cosine global de gradientes 0.99946; peor |ga-gb|/gmax = 3,3e-2.
- Contexto largo real: ver §4.3.

### Spec #1 sin regresiones

- test_parity_oracle: logits max_abs 0.0 (bit-exacta), loss diff 0.0, Liger vs FCE 9,5e-7,
  gradientes cosine ≥ 0.99997. (Corre con `qsa_backend="eager"`, la ruta que la propia Spec #2
  reserva "para diagnósticos y tests de paridad"; flex es el default del modelo.)
- test_packing_gold fp32: gradientes cosine 1.000000, rel_err ≤ 7,6e-4; bf16: global 0.99951,
  |ga-gb|/gmax 3,2e-2. Ambos corren con el backend default (flex) y pasan.
- test_env y test_liger_vocab_248320_memory: OK (pico 7244 MiB con vocab real, T=4096, 4 docs).

## 4. Métricas reales en la RTX 4070 (12 GB)

### 4.1 ViT real de 27 capas a 4,06 MP (grid [1,128,124]: 15.872 parches → 3.968 tokens
### visuales; T=4099, vocab 248.320, checkpointing en texto)

| modo | tiempo fwd+bwd | pico VRAM (alloc) |
|---|---|---|
| frozen_vit_trainable_merger | 2804 ms | 8331 MiB |
| trainable_vit (ckpt por bloque) | 6466 ms | 9281 MiB |

Ambos sin OOM; loss finita; en frozen el ViT no deja gradiente (bloques en no_grad) y el merger
sí; en trainable todo el ViT recibe gradientes finitos.

### 4.2 Filtrado del lm_head (vocab 248K, T=8192, 70% masked, BF16)

Sin filtrar: 712 ms, 3075 MiB. Filtrado: 762 ms, 3024 MiB. **Speedup 0,93x; ahorro 51 MiB
(2%)** — ver §5.3 para la interpretación.

### 4.3 Un paso forward+backward completo, T=8.192 en UN único documento, QSA flex +
### Liger filtrado + vocab 248.320, gradient_checkpointing (test_qsa_flex_long_context_8192)

**2114-2201 ms/paso, pico VRAM alloc 10406 MiB (reserved 10640 MiB)** — sin OOM en 12 GB;
loss 12.5277 finita; 105 parámetros con gradientes finitos; `num_valid_tokens=8191` correcto.

## 5. Peculiaridades y decisiones que afectan a la Spec #3

### 5.1 Filas degeneradas del QSA
Ver §1.5. El eager del oráculo produce un softmax UNIFORME sobre el doc cuando la selección
queda vacía (q al final de un bloque completo no seleccionado; con T>2048+ ocurre con pesos
aleatorios). q4forge-flex lo replica con un fallback explícito. En Spec #3 (Engram INT8 async /
W8A16) esta degeneración existe igual y no hay que "arreglarla": es el comportamiento oficial.

### 5.2 Gate `sqrt` del PLE = amplificador de ruido
`gate.abs().clamp_min(1e-6).sqrt() * sign` (matemática EXACTA del oráculo) tiene derivada
~250x cerca de 0: el ruido de redondeo de cuBLAS por forma de batch (~1e-4 fp32 en la capa 0)
se amplifica a ~1e-2 en UNA posición con gate ~0, contaminando la comparación A/B del gold con
ruido que NO es contaminación de packing. Por eso: (a) la torre visual procesa IMAGEN A IMAGEN
(determinista respecto al pack; los GEMM/conv se eligen por la forma de cada imagen), y (b) los
datos del gold usan una seed sin gates degenerados. En Spec #3, cualquier test A/B con este
modelo debe vigilar ese amplificador (los parámetros pequeños del gate: `norm_key`,
`norm_query`, `key_proj` y `ngram_embedding` son los primeros en ensuciarse).

### 5.3 El filtrado del lm_head NO acelera LigerFLCE (medido)
El kernel de LigerFLCE procesa TODAS las filas aunque lleven `ignore_index=-100`: su tiempo es
independiente del ratio de máscara (50/70/90/97% → ~705 ms constante), y con pocas filas
válidas sus chunks son menores y pierde paralelismo. El valor real del filtrado es: (1)
`num_valid_tokens` exacto + `loss_reduction="sum"` para normalización global por token en
gradient accumulation (imposible con la media de Liger sola), (2) la garantía matemática
exacta (loss/grads idénticos), y (3) ~50 MiB menos de pico. Para Spec #3: no esperéis
speedup de esta parte; el coste del lm_head está en el kernel fusionado, no en las filas.

### 5.4 flex_attention en SM89 con head_dim=256
Requiere `kernel_options` explícitos (bf16: 64×64/1 stage fwd, 32×32 bwd; fp32: 16×32/16×16)
y `recompile_limit ≥ 64` si se prueban muchas formas en un proceso. Cada (forma, dtype) nueva
compila un grafo (~1-20 s la primera vez); en entrenamiento con longitud fija es amortizado.
`BlockMask.from_kv_blocks` exige capacidad de `kv_indices` ≥ nº total de bloques (usa
`_ordered_to_dense`) y tensores int32 (int64 rompe el template de Triton).

### 5.5 Otros apuntes para Spec #3
- `|<image_pad|>` entra al hash n-grama como token ordinario (§1.3): al cuantizar el Engram a
  INT8, sus hashes forman parte del tráfico normal; con vocab reducido el id se re-mapea.
- El indexador QSA no recibe gradientes (ruta entera); su coste eager a T=8192 es tolerable
  (~600 MB transitorios en scores fp32).
- El MoE usa `index_add_` atómico: hay variación run-to-run en bf16 del orden de 1e-2 en
  logits; los tests de paridad contra el oráculo (W8A16 Grouped GEMM en Spec #3) deben usar
  tolerancias, no igualdad bit-exacta, salvo que se congelen los algoritmos.
- `load_from_vlm_oracle()` carga visual + text + lm_head con nombres idénticos; preparado para
  inyectar LoRA en merger/ViT/shared expert sin tocar el cargador.
- Con `use_liger=False` y vocab 248K, materializar logits [T, 248320] reventa la memoria a
  T=8192: el filtrado también protege esa ruta de diagnóstico.
- `torch.compile(flex_attention)` cachea por forma: si Spec #3 añade `grouped_mm` W8A16 con
  formas dinámicas, considerar `dynamic=True` (no validado aquí).

## 6. Ficheros

- `src/q4forge/config.py` — make_vision_config / make_mini_vlm_config.
- `src/q4forge/packing.py` — VLMDocument/VLMImage, MRoPE por doc, pixel_values/grid_thw.
- `src/q4forge/vision.py` — torre visual (SDPA por imagen, dos modos, determinista por imagen).
- `src/q4forge/flex_qsa.py` — BlockMask top-k + mask_mod + fallback degenerate + kernel SM89.
- `src/q4forge/model.py` — VLM (visual + inyección + MRoPE), filtrado lm_head, qsa_backend,
  load_from_vlm_oracle.
- Tests nuevos: `tests/test_vlm_parity.py`, `tests/test_vlm_packing_gold.py`,
  `tests/test_lm_head_filter.py`, `tests/test_qsa_flex.py`.
- Única modificación a tests de Spec #1: `tests/test_parity_oracle.py` fija
  `ours.qsa_backend = "eager"` en `_build_pair` (la Spec #2 mantiene la ruta eager "para
  diagnósticos y tests de paridad"); todas las aserciones originales intactas.
- Diagnósticos reutilizables en `scratch/`: `smoke_vlm.py`, `diag_vlm_stages.py`,
  `seed_sweep_gold.py`.
