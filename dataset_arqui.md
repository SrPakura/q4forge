# Arquitectura del Dataset de Destilación Multimodal (`q4forge`)

Guía definitiva de formato, generación y empaquetado para destilar descripciones ultra-detalladas de imágenes de anime en **Qwen4-35B-A3B** (~30M de tokens, entrenamiento en Colab A100 80GB).

---

## 1. Presupuesto y parámetros objetivos

- **Volumen total objetivo:** ~30.000.000 tokens (~6.500 – 8.500 imágenes).
- **Resolución de imágenes:** entre **1,09 MP** (~1.065 tokens visuales) y **4,09 MP** (~3.994 tokens visuales).
  - Fórmula exacta de Qwen4-VL: `tokens_visuales = (alto / 32) * (ancho / 32)` (parches 16×16 fusionados 2×2 → 1 token = 1.024 píxeles).
- **Output (`reasoning` + `response`):** hasta **3.000 tokens** (promedio típico ~1.300 – 2.200 tokens).
- **Límite duro por ejemplo completo:** **≤ 8.000 tokens** (imagen + prompt + plantilla + razonamiento + respuesta).
- **Tamaño de bloque empaquetado (*packing*):** **12.288 o 16.384 tokens** (encaja 2–5 ejemplos por bloque con <2% de desperdicio).

---

## 2. Fase 1 — Formato crudo durante la generación (`data_raw/`)

Es el formato en el que debe escribir tu script de destilación mientras el modelo maestro genera las descripciones. Está diseñado para ser **resistente a cortes** (*append-only*) y sin pérdidas de calidad.

### Estructura de carpetas

```text
data_raw/
  images/
    000001.webp
    000002.webp
    ...
  raw_distill.jsonl
```

### Reglas para `images/`
1. **Formato:** **WebP calidad 92–95** (o **JPEG calidad 95**). Ocupa 3–5× menos que PNG sin artefactos perceptibles en trazos de anime y decodifica mucho más rápido.
2. **Espacio de color:** siempre **RGB** (convertir RGBA/transparencia sobre fondo blanco o negro consistente, y eliminar modo paleta/CMYK).
3. **Dimensiones múltiplos de 32 (muy recomendado):**
   - Antes de pasar la imagen al modelo maestro (y guardarla en `images/`), redimensionar manteniendo el *aspect ratio* original para que `width % 32 == 0` y `height % 32 == 0`, con `1.090.000 <= width * height <= 4.090.000`.
   - Así el procesador visual de Qwen4 no recorta ni reescala nada en entrenamiento: lo que vio el modelo maestro es píxel por píxel lo que ve Qwen4.
4. **Deduplicación previa:** filtrar duplicados exactos o casi exactos (pHash) antes de generar para no gastar tokens en imágenes repetidas ni contaminar el split de validación.

### Reglas para `raw_distill.jsonl`
- **Una línea JSON por ejemplo**, escrita en modo *append* (`"a"`) con `flush()` tras cada imagen completada (si el proceso se corta, reanudas comprobando los `id` ya presentes).
- **Esquema exacto por línea:**

```json
{
  "id": "000042",
  "image": "000042.webp",
  "prompt": "Describe esta ilustración de anime con el máximo nivel de detalle posible, incluyendo personajes, vestimenta, expresiones, pose, iluminación y fondo.",
  "reasoning": "Primero observo la composición general: dos personajes en primer plano bajo luz de atardecer...",
  "response": "La ilustración muestra a dos personajes de estilo anime en una azotea escolar al atardecer...",
  "width": 1600,
  "height": 1120
}
```

### Reglas de oro sobre el texto (CRÍTICO para Qwen4)
1. **Separar `reasoning` y `response` limpios:** NO metas etiquetas `<think>`, `</think>`, `<|im_start|>` ni `<|im_end|>` a mano dentro de los textos. El empaquetador de `q4forge` usará el **tokenizador oficial `tiktoken` de Qwen4 (`trust_remote_code=True`)** para inyectar los *control tokens* nativos exactos. Si se corrompen los IDs de tokens de control, el **Engram (`layers.1.ple`)** recibe hashes erróneos silenciosamente.
2. **Variar los `prompt` de usuario:** usa un pool de **8–12 variantes** de prompt (p. ej. descripción exhaustiva, enfoque en estilo/composición + detalles, análisis visual completo, inglés/español según el idioma en que vayas a inferir). Así el LoRA aprende la *habilidad* de describir anime con detalle y no se sobreajusta a una única frase literal.
3. **Filtrado de calidad antes de empaquetar:**
   - Descartar respuestas truncadas (sin cierre limpio o que cortaron por `max_tokens` del maestro).
   - Descartar bucles de repetición del modelo maestro.
   - Si quieres también conservar capacidad de responder sin razonamiento largo o en texto puro, puedes mezclar un pequeño porcentaje (5–10%) con `"reasoning": ""` o ejemplos cortos (aunque no es obligatorio).

---

## 3. Fase 2 — Formato empaquetado para `q4forge` en Colab (`data_packed/`)

Lo genera offline en tu PC el script de la Spec #4 (`q4forge pack-dataset`) en ~2 minutos a partir de `data_raw/`. Es lo único que subes a Colab / Drive / HF privado.

### Estructura generada

```text
data_packed/
  shards/
    images_000.tar      # ~1-2 GB, tar SIN compresión (solo lectura secuencial rápida)
    images_001.tar
    ...
  train_packed.bin      # ~115 MB (tokens + labels + MRoPE precalculados)
  val_packed.bin        # ~5 MB (2% de imágenes reservadas para eval loss real)
  manifest.json         # metadatos, offsets de bloques de 12K-16K e índice tar
```

### Decisiones clave del empaquetador
1. **Sin archivos sueltos en Google Drive:** las ~7.500 imágenes van dentro de 2–4 `.tar` sin compresión extra (WebP/JPG ya están comprimidos). Al arrancar Colab se copian al SSD local (`/content/data/`) en ~20 segundos.
2. **Split `train` / `val` (98% / 2%):** ~150–200 imágenes se separan antes del empaquetado para monitorizar *eval loss* real durante las 2 horas de entrenamiento y comprobar que no hay sobreajuste.
3. **Empaquetado *Best-Fit Decreasing* a 12.288 o 16.384 tokens:**
   - Ordena los ejemplos de mayor a menor longitud y rellena cada bloque buscando minimizar huecos (<2% de desperdicio).
   - Mantiene aislamiento estricto de fronteras (`doc_ids`, `cu_seqlens`, `seq_idx`, `position_ids` 3D de MRoPE reiniciados a 0 en cada ejemplo).
4. **Máscara de `labels` exacta:**
   - `labels = -100` en el turno de `system`, `user`, todos los placeholders `<|image_pad|>`, y el primer token de cada documento (para que tras el shift causal jamás se prediga el inicio de un ejemplo desde el final del anterior).
   - `labels` activos **únicamente** en `reasoning` + `response` + token de cierre (`eos`/fin de turno del `assistant`).
   - Gracias al filtrado del `lm_head` de `q4forge`, el `lm_head` de 248K solo procesa estos tokens activos (~35–45% del bloque), ahorrando >55% de su coste gratis.

---

## 4. Checklist de verificación antes de entrenar en Colab

Antes de lanzar el entrenamiento definitivo, el empaquetador comprobará automáticamente:
- [ ] **0 imágenes rotas o faltantes** respecto a `raw_distill.jsonl`.
- [ ] **0 ejemplos > 8.000 tokens** (si alguno excede, se avisa y se descarta o recorta según config).
- [ ] **Control tokens verificados:** al decodificar 3 ejemplos aleatorios con el tokenizador oficial, aparecen exactamente los IDs nativos de `<|image_pad|>`, turno `assistant`, pensamiento y cierre de turno.
- [ ] **Proporción de tokens válidos (`labels != -100`):** impresa en resumen (esperado: ~30–45% del total de tokens).
- [ ] **Cero solapamiento de `id` / imagen** entre `train_packed.bin` y `val_packed.bin`.
