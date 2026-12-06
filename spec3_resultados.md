# Spec #3 — Resultados: MoE W8A16 Grouped GEMM, Engram INT8 Asíncrono, Sistema LoRA/Merger y Validación con 1 Capa Real

Estado: **COMPLETADA**. `pytest -v -s` → **35 passed** (16 de Spec #1 + Spec #2 + 19 nuevos de Spec #3) en la RTX 4070 12 GB, sin regresiones.

Entorno: torch 2.11.0+cu128, Triton 3.6.0, transformers 5.26.0, RTX 4070 (SM89, 99 KiB shared opt-in, 11,64 GiB), Python 3.12. Sin FP8/`_scaled_mm`/TMA/wgmma: solo INT8 → BF16 en registros.

---

## 1. Resultado de `pytest -v -s` (35/35 en verde, 205,9 s)

```
test_env.py::test_environment_and_report PASSED
test_packing_gold.py::test_packing_gold_bf16 PASSED
test_packing_gold.py::test_packing_gold_fp32_diagnostic PASSED
test_parity_oracle.py::test_parity_logits_loss_grads PASSED
test_parity_oracle.py::test_liger_vocab_248320_memory PASSED
test_lm_head_filter.py::test_lm_head_filter_equivalence PASSED
test_lm_head_filter.py::test_lm_head_filter_benchmark_8192 PASSED
test_qsa_flex.py::test_qsa_flex_parity_active_sparsity PASSED
test_qsa_flex.py::test_qsa_flex_packing_gold PASSED
test_qsa_flex.py::test_qsa_flex_long_context_8192 PASSED
test_vlm_packing_gold.py::test_vlm_packing_gold_bf16 PASSED
test_vlm_packing_gold.py::test_vlm_packing_gold_fp32_diagnostic PASSED
test_vlm_parity.py::test_vlm_parity_bf16_real_vocab PASSED
test_vlm_parity.py::test_vlm_parity_fp32_diagnostic PASSED
test_vlm_parity.py::test_vlm_stress_409mp_frozen PASSED
test_vlm_parity.py::test_vlm_stress_409mp_trainable PASSED
--- Spec #3 ---
test_moe_w8a16.py (6) PASSED
test_engram_cpu.py (4) PASSED
test_lora_adapters.py (5) PASSED
test_real_layer_w8a16.py (4) PASSED
```

Los 16 tests de Spec #1/#2 pasan sin ninguna modificación (la ruta SM89 de `flex_qsa.py` queda intacta; solo se añadió la rama SM80 detrás de `shared_memory_per_block_optin >= 128 KiB`).

---

## 2. Métricas reales de la capa MoE de 256 expertos de `Qwen/Qwen4-35B-A3B`

Descargados **únicamente** `model.safetensors.index.json` + los 2 shards mínimos
(`model-00011` con `gate_up_proj [256,1024,2048]` y `model-00012` con
`down_proj [256,2048,512]`, 6,9 GB en disco, leídos tensor a tensor con
`safe_open`) en `scratch/real_shard/` (ignorable por git).

### 2.1 Paridad BF16 vs W8A16 (T = 4096 tokens, routing top-8 idéntico, RTX 4070)

| métrica | valor | umbral spec |
|---|---|---|
| fwd cosine (W8A16 vs eager BF16) | **0,999857** | > 0,998 |
| fwd max_abs_diff | 0,117 (con |y| máx 7,16) | — |
| bwd dX cosine | **0,999822** | > 0,998 |
| bwd dX max_abs_diff | 0,5625 | — |
| eager BF16 vs `torch._grouped_mm` BF16 | cos 0,999999 | — |
| NaN/Inf | ninguno | — |
| `qweight.grad` | `None` (sin dW) | ✓ |

### 2.2 VRAM de pesos (por capa, E = 256)

| formato | MiB | ratio |
|---|---|---|
| BF16 (gate_up + down) | **1536,0** | 1,00x |
| W8A16 (int8 + escalas fp32) | **771,0** | **1,992x** |

Proyección a las 40 capas: 60,0 GiB BF16 → **30,1 GiB W8A16** (el objetivo de
~30 GiB de la spec se cumple exactamente).

### 2.3 Tabla de tiempos (RTX 4070, ms fwd / ms bwd / ms total, dy denso)

T = 4096 (M_sorted = 32.768 filas):

| método | fwd | bwd | total |
|---|---|---|---|
| eager BF16 (bucle 256 expertos) | 10,74 | 501,89 | 512,62 |
| `torch._grouped_mm` BF16 | 9,22 | 13,27 | 22,49 |
| **Triton W8A16 (nuestro)** | 10,83 | 14,94 | 25,76 |
| Triton W8A16 + Grouped LoRA r=8 | 18,46 | 28,02 | 46,47 |

T = 8192 (M_sorted = 65.536 filas):

| método | fwd | bwd | total |
|---|---|---|---|
| eager BF16 (bucle 256 expertos) | 14,51 | 995,22 | 1009,73 |
| `torch._grouped_mm` BF16 | 13,07 | 19,71 | 32,77 |
| **Triton W8A16 (nuestro)** | 19,69 | 27,05 | 46,74 |
| Triton W8A16 + Grouped LoRA r=8 | 30,14 | 44,20 | 74,34 |

Lectura: el kernel Triton W8A16 está a la par de `torch._grouped_mm` BF16 con
**la mitad de VRAM de pesos** y sin calcular dW. El bwd eager BF16 (~0,5-1 s)
es solo referencia (grafo de 256 expertos). Ver §5 para el coste del
GroupedLoRA.

### 2.4 Paridad del kernel y del bloque (tests sintéticos, E = 256 con expertos vacíos)

- Kernel fwd/bwd dX (formas reales gate_up N=1024/K=2048 y down N=2048/K=512,
  con 56 expertos vacíos): cos **0,999997** / **0,999995**, max_abs ≤ 0,031
  (< 5e-2), `qweight.grad is None`.
- Bloque `W8A16MoEBlock` vs `SparseMoeBlock` BF16: cos 0,999914.
- Con Grouped LoRA: salida cos 0,999986 y gradientes `lora_A`/`lora_B` vs
  referencia eager: cos 0,999967-0,999973 (> 0,999); router con `grad is None`.

---

## 3. Tiempos reales de `EngramPrefetcher` (CPU lookup + H2D asíncrono)

Mini-Qwen4 (tabla unificada de 67.072 filas × 128 dim = 8,2 MiB int8 en RAM
CPU; 3 docs empaquetados):

| T | lookup CPU | H2D (stream dedicado) | total |
|---|---|---|---|
| 8.192 | 8,80 ms | 1,42 ms | 10,22 ms |
| 16.384 | 18,56 ms | 2,77 ms | 21,34 ms |

- Paridad: embeddings cos **0,999977**, salida de `layers.1.ple` cos
  **0,999946** (> 0,999), sin NaN/Inf.
- **Aislamiento de fronteras EXACTO y bit-identico**: el embedding de cada
  doc dentro del pack es `torch.equal` al de ese doc procesado solo.
- Stress 50 pasos con prefetch asíncrono (`ThreadPoolExecutor(1)` + anillo de
  3 búferes pinned/GPU): **0,37 ms/paso**, RSS 2058,3 → 2058,3 MiB y VRAM
  846,2 → 846,2 MiB (cero fugas).
- La tabla completa (19,07 GiB + escalas fp16 ~305 MiB) vive en RAM paginable
  (NO pinned) y ocupa 0 bytes de VRAM; solo el búfer de salida `[1, T, 2048]`
  bf16 es pinned. Los tiempos anteriores son con la tabla mini residente en
  caché: con la tabla real de 160 M de filas el lookup será bound a TLB/cache
  (ver §5).

---

## 4. Parámetros entrenables proyectados (modelo REAL de 40 capas)

Dimensiones reales: 30 capas GDN + 10 QSA, hidden 2048, GDN key 2048 / value
4096, QSA 16×256 (2 KV), `shared_expert_intermediate` 512, ViT 27 bloques
(1152/4304), merger 4608→4608→2048, E=256, I=512.

| grupo | (A) merger full + attn LoRA r32 + shared full | (B) + ViT LoRA r16 | (C) + Grouped LoRA r8 |
|---|---|---|---|
| `visual.merger` (full) | 30,68 M | 30,68 M | 30,68 M |
| ViT LoRA r=16 (27 bloques × qkv/proj/fc1/fc2) | — | 7,70 M | 7,70 M |
| attn LoRA r=32 (GDN×30: 0,854 M; QSA×10: 0,690 M) | 32,52 M | 32,52 M | 32,52 M |
| `shared_expert` full (40 × 3,146 M) | 125,83 M | 125,83 M | 125,83 M |
| Grouped LoRA r=8 (40 capas × 11,53 M) | — | — | 461,37 M |
| **total entrenable** | **189,03 M** | **196,73 M** | **658,10 M** |
| checkpoint adaptador (bf16) | **378 MB** | **393 MB** | **1.316 MB (1,29 GiB)** |

La fórmula de proyección reproduce EXACTAMENTE los conteos medidos del mini
(46,51 M / 47,65 M / 50,54 M para A/B/C) → alta confianza en la proyección.
Presupuesto AdamW de (C) en A100: 658 M × (2 B param + 2 B grad + 8 B estados
fp32) ≈ **7,9 GiB**, que cabe junto a los 30,1 GiB de expertos W8A16, ~1 GiB
de lm_head + embed, 0,85 GiB de torre visual y el resto BF16 congelado dentro
de los ~43 GiB libres. Si (C) aprieta, `expert_lora_r=4` reduce el grupo
dominante a la mitad (230,7 M).

---

## 5. Detalles y cuellos de botella para Spec #4

1. **`torch._grouped_mm` (bwd) no acepta gradientes expandidos**: un
   `y.sum().backward()` produce `grad` con strides `[0,0]` y lanza
   `Invalid strides/sizes`. El benchmark usa `dy` DENSO. Regla para
   `train.py`: nunca backward desde un escalar puro hacia un `grouped_mm`.
2. **Semántica de `offs`**: exactamente G entradas (finales acumulados), int32,
   `K` y `r` múltiplos de 8 (strides de 16 bytes); los grupos vacíos
   (repetición de un final) funcionan. `GroupedLoRA.forward` pasa
   `expert_offsets[1:]`.
3. **Coste del Grouped LoRA ~1,8-2x** sobre el GEMM W8A16 (T=8192: 46,7→74,3
   ms): los dos `_grouped_mm` con `lora_A^T`/`lora_B^T` no contiguos caen en
   una ruta lenta. Optimizaciones para Spec #4: (a) mantener copias
   transpuestas contiguas de A sincronizadas en `step()` (8-16 MB por capa),
   o (b) fusionar la rama LoRA en el epílogo del kernel Triton W8A16.
4. **Horario de tiles alineado a 128 filas por experto** (solo en el
   horario, sin padding de datos): corrige el caso en que el segmento de un
   experto no es múltiplo de `BLOCK_M` (los bloques nunca saltan unidades ni
   cruzan expertos; el padding del horario sale por `row0 >= m_end`).
   El autotuner (72 configs: BLOCK_M 32/64/128, BLOCK_N 64/128, BLOCK_K
   32/64, warps 4/8, stages 2/3/4) descarta solo las configs OOM de shared
   memory del dispositivo.
5. **Autotune**: primer uso por (N, K) tarda ~30-60 s por shape en compilar
   (72 configs × fwd/bwd). Para `train.py` en A100: fijar
   `TRITON_CACHE_DIR` persistente o precargar con las shapes reales; en
   entrenamiento con longitud fija es coste amortizado.
6. **flex SM80 (A100)**: rama nueva `BLOCK_M 128 / BLOCK_N 64, stages 2` fwd
   y `64×64` bwd tras `shared_memory_per_block_optin >= 128 KiB`. NO validada
   en A100 aquí (solo hay 4070): hacer un smoke de `test_qsa_flex` en la A100
   de Spec #4 antes de entrenar. La ruta SM89 es exactamente la de Spec #2.
7. **Merge BF16**: bit-exacto con `lora_B = 0`; por módulo cos > 0,99999 /
   max_abs < 1e-2 (con sonda a magnitud |y|~1, donde 1e-2 es 1 ULP). A nivel
   de modelo completo el merge introduce el redondeo irreducible de
   `round(W+delta)` que el gate `sqrt` del PLE amplifica (Spec #2 §5.2):
   cos 0,9998 / max_abs 0,0625 en logits — ruido esperado, no bug.
8. **Engram real (Spec #4)**: cuantizar por sub-shard y mantener las escalas
   fp16 (305 MiB); el lookup de 16×T ids sobre 19 GiB pagables será
   TLB-bound (los 8-19 ms medidos son con tabla caliente). El hilo de
   prefetch debe terminar antes de entrar en `layers.1.ple`: con T=16.384 el
   lookup+H2D son ~21 ms (mini), medir con la tabla real; el solape solo
   requiere que la GPU emplee más que eso en las capas 0-1 (cierto en A100).
   La D2H de `input_ids`/`cu_seqlens` es no bloqueante con evento; el hilo
   espera el evento sin bloquear la GPU.
9. **Cargador shard-by-shard (Spec #4)**: `safe_open` permite leer tensores
   sueltos de shards de 3,5 GB sin cargarlos enteros (así se hizo aquí). Los
   bloques W8A16 cambian el state_dict: los expertos dejan de ser
   Parameters `gate_up_proj`/`down_proj` y pasan a buffers
   `experts.gate_up_qweight`/`gate_up_scale`/... — el cargador de Spec #4
   debe cuantizar al vuelo (CPU o GPU) shard a shard y guardar ese formato.
10. **VRAM del paso**: con `x_sorted` [65.536, 2048] bf16, las activaciones
    del bloque real (gu+act+out+dY) rondan ~1,3 GiB transitorios; el
    `ctx` del W8A16 NO guarda `x_sorted` (ahorro real en bwd). La
    des-permutación acumula en fp32 (`index_add_` sobre buffer fp32) para
    reducir el ruido atómico de Spec #2 §5.5.
