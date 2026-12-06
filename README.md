# q4forge

**Specialized PyTorch + Triton SFT engine for `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) on a single NVIDIA GPU (48–80 GB) — no PCIe Block Swap, no hardware FP8.**

`q4forge` fine-tunes the full **~57B-parameter** `Qwen/Qwen4-35B-A3B` multimodal model (35B MoE backbone with 256 routed experts + 20.48B Engram/PLE table + 27-layer 0.83 GiB ViT; MTP discarded during SFT) using selective W8A16 quantization in VRAM, INT8 Engram lookup in host RAM with overlapped async prefetch, hermetic multimodal sequence packing, and fused Liger cross-entropy.

- **Pure Ampere SM80+ compatible** (no FP8, TMA, or `wgmma` required; runs on A100, H100/H200, RTX PRO 6000, L40S/A6000).
- **Text-only and Multimodal** (text + high-resolution images up to 4.09 MP / ~4,000 visual tokens per image; video is not yet supported).
- **Verified by 56/56 automated tests**: bit-exact parity against `transformers==5.26.0`, Multimodal Sequence Packing Gold Tests, real 256-expert layer weight validation, and bit-identical `--resume`.

---

## 1. Real Benchmarks (NVIDIA A100 SXM 80GB)

Measured end-to-end on a single **NVIDIA A100-SXM4-80GB** (`a100_benchmark_v2.txt`, `torch==2.11.0+cu128`, `triton==3.6.0`, `fla==0.6.1` with SM80 compat patch, `ckpt_mode=full`).

For reference, Unsloth's day-1 blog for `Qwen3.8-Flash-Next-FP8` / Qwen4 on an RTX PRO 6000 96GB reports **6.9–8.2 s/step** and **75.4–82.8 GiB VRAM** at `T=1024` text-only with Block Swap.

| Benchmark | Config | Speed | Throughput | Peak VRAM (Alloc / Reserved) | 30M-Token Projection |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Test A — Text-only (`T=1024`)** | Preset A (`ckpt=full`) | **0.792 s/step** | **1,292 tok/s** (`1,289` valid) | **38.06 GiB** (`36.91` alloc) | **8.7×–10.4× faster per GPU** vs Unsloth, <50% VRAM |
| **Test A — Text-only (`T=1024`)** | Preset B (`ckpt=full`) | **0.984 s/step** | **1,040 tok/s** (`1,037` valid) | **38.36 GiB** (`37.19` alloc) | **7.0×–8.3× faster per GPU** vs Unsloth |
| **Test B — Multimodal (`T=8192`, ~2,048 img tok)** | Preset A (`ckpt=full`) | **4.225 s/step** | **1,939 tok/s** (`581` valid) | **46.53 GiB / 47.53 GiB** | **4.30 h** (258 min) |
| **Test B — Multimodal (`T=16384`, ~2,048 img tok)** | Preset A (`ckpt=full`) | **7.318 s/step** | **2,239 tok/s** (`602` valid) | **54.26 GiB / 56.24 GiB** | **3.72 h** (223 min) |
| **Test B — Multimodal (`T=8192`, ~2,048 img tok)** | Preset B (+ViT LoRA `r=16`) | **5.589 s/step** | **1,466 tok/s** (`440` valid) | **48.17 GiB / 49.47 GiB** | **5.69 h** (341 min) |
| **Test B — Multimodal (`T=16384`, ~2,048 img tok)** | Preset B (+ViT LoRA `r=16`) | **9.947 s/step** | **1,647 tok/s** (`443` valid) | **56.68 GiB / 58.90 GiB** | **5.06 h** (304 min) |

**Streaming Shard-by-Shard Load (33 shards, 114 GB):** `157.5 s` total | Weights VRAM: `36.22 GiB` (`37.23 GiB` reserved) | Host RAM RSS: `22.36 GiB` | Peak disk usage: **< 4 GiB** (1 shard on disk at a time).

> **Honest note on real-world datasets:** In real datasets containing larger images (up to 4.09 MP / ~4,000 visual tokens), the ViT forward/backward takes slightly longer, putting a 30M-token run at roughly **~4 h** for Preset A and **~5.5–6 h** for Preset B.

---

## 2. Architecture & Optimizations

### Memory Map (VRAM vs. Host RAM vs. Disk)

```text
+----------------------------------+----------------------------------+--------------------------+
| GPU VRAM (~36.2 GiB weights)     | Host RAM (~22.4 GiB RSS)         | Local SSD (< 4 GiB peak) |
+----------------------------------+----------------------------------+--------------------------+
| 256 MoE Experts x 40L (INT8)     | Engram/PLE Table INT8: 19.07 GiB | 1 HF shard at a time     |
|   -> 30.1 GiB (W8A16 Triton)     | Engram FP16 Scales:     305 MiB  |   (deleted after load)   |
| Sensitive Layers (BF16): ~5.3 GiB| Pinned double-buffer staging     | Packed data_packed/*.tar |
|   (30 GDN, 10 QSA, Router, 4 HC, |   for async H2D prefetch         |   + .bin (~120 MB)       |
|    Shared Expert, Embed, lm_head)|                                  |                          |
| ViT 27L + Merger (BF16): 0.83 GiB|                                  |                          |
+----------------------------------+----------------------------------+--------------------------+
```

1. **Selective W8A16 in VRAM (36.2 GiB total):** The 256 stacked MoE experts across 40 layers are stored in symmetric per-channel INT8 (`30.1 GiB`) and executed via a custom Triton Grouped GEMM kernel (`forward` + `dX` backward without dequantizing weights or computing `dW` on the frozen base). All sensitive layers — 30 Gated DeltaNet layers, 10 QSA layers, Router, 4 HyperConnections, Shared Expert, Embeddings, `lm_head`, ViT, and Merger — stay in pure BF16.
2. **Engram INT8 per-row in Host RAM (0 GiB VRAM):** The 20.48B-parameter `embed_tokens_engram` table is quantized per-row to INT8 (`19.07 GiB` + `305 MiB` FP16 scales) in host memory. Vectorized CPU lookups run asynchronously in a dedicated thread/CUDA stream double-buffered one step ahead, overlapping with GPU compute before `layers.1.ple`.
3. **Hermetic Multimodal Sequence Packing (12K–16K blocks):** Strict cross-document isolation across all 5 critical boundaries: 3D MRoPE positions, Engram n-grams (`_shift_right_ignore_eos` + `seq_idx`), causal `conv1d` (`seq_idx`), Gated DeltaNet (`cu_seqlens` + automatic SM80 autotuner patch in `src/q4forge/fla_compat.py` for `fla==0.6.1`), and per-document QSA.
4. **QSA v2 (`flex_attention` + SDPA bypass):** Documents with length `T_d <= 2048` bypass `flex_attention` and route directly through `F.scaled_dot_product_attention` (FlashAttention-2). Longer documents (`T_d > 2048`) use a compact L2-resident `int32` bitmask (`512 KiB` at 4K) and length bucketing to multiples of `1024` for zero `torch.compile` recompilation explosions.
5. **248,320-Token Vocabulary without OOM:** Uses `LigerFusedLinearCrossEntropyLoss` restricted to active assistant tokens (`labels != -100`, skipping ~55–65% of tokens) with exact global-batch token-level loss normalization (`loss_reduction="sum"` divided by `total_valid_tokens`).
6. **Streaming Shard-by-Shard Load & Merge:** Downloads, quantizes on the fly, and immediately deletes each Hugging Face shard (symlinks + blobs) to keep disk usage under `4 GiB`. `q4forge-merge` performs the reverse shard-by-shard merge directly into the original BF16 shards without needing 114 GB of host RAM.

---

## 3. Hardware & Compatibility

| Target | Status | Notes |
| :--- | :--- | :--- |
| **A100 80GB (SM80), H100/H200, RTX PRO 6000 96GB** | **Optimal** | Full 16K multimodal packing, Preset A/B/C, ~54–59 GiB peak VRAM |
| **L40S / A6000 48GB** | **Supported** | Use shorter contexts (`T=2048–4096`) and Preset A/B |
| **24–32 GB GPUs (RTX 3090/4090/5090)** | **Not supported for full 57B** | 36.2 GiB weights alone exceed VRAM |
| **12 GB GPU (e.g., RTX 4070)** | **Dev / Tests only** | Runs the entire 56-test Mini-VLM suite and `--benchmark --mini` |
| **AMD ROCm / Apple Silicon** | **Not supported** | Requires NVIDIA CUDA + Triton SM80+ kernels |

- **Host RAM:** Minimum `32 GB` (recommended `>= 48–64 GB` for ~22–26 GB RSS + OS/DataLoader buffers).
- **Modalities:** Text-only and Text + Images. Video is not yet supported.

---

## 4. Step-by-Step Tutorial (From Scratch to Merged BF16)

### Step 1 — Environment Setup

```bash
git clone https://github.com/SrPakura/q4forge.git
cd q4forge

# Install uv if not present
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python --index https://wheels.astral.sh/simple/cu128/ causal-conv1d==1.7.0
uv pip install --python .venv/bin/python \
  flash-linear-attention==0.6.1 \
  liger-kernel==0.8.6 \
  transformers==5.26.0 \
  safetensors tiktoken einops hf_transfer pillow pytest xgrammar
uv pip install --python .venv/bin/python -e .
```

### Step 2 — Download Model Metadata (`meta/`, ~28 MB)

If you cloned the repository without `meta/`, download the lightweight config, tokenizer, and index files (no model weights):

```bash
.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'Qwen/Qwen4-35B-A3B',
    local_dir='meta',
    ignore_patterns=['*.safetensors', '*.bin', '*.pt'],
)
"
```

### Step 3 — Prepare Your Raw Dataset (`data_raw/`)

Organize your dataset as an `images/` folder plus an append-only `raw_distill.jsonl` file (see [`dataset_arqui.md`](dataset_arqui.md) for full details):

```text
data_raw/
  images/
    000001.webp
    000002.webp
  raw_distill.jsonl
```

Example line in `raw_distill.jsonl`:

```json
{"id": "000042", "image": "000042.webp", "prompt": "Describe this anime illustration in maximum detail, including characters, outfit, pose, lighting, and background.", "reasoning": "First, looking at the overall composition: two characters in the foreground under sunset light...", "response": "The illustration depicts two anime-style characters on a school rooftop at sunset...", "width": 1600, "height": 1120}
```

- **Images:** Use **WebP (quality 92–95)** or **JPEG (quality 95)** in RGB, ideally resized to dimensions that are multiples of `32` (`width % 32 == 0`, `height % 32 == 0`) between 1.09 MP and 4.09 MP.
- **Critical text rule:** Keep `reasoning` and `response` clean — **do not** manually insert `<think>`, `</think>`, `<|im_start|>`, or `<|im_end|>`. `q4forge-pack` injects the official `tiktoken` control tokens so Engram n-gram hashes stay exact.

### Step 4 — Pack Offline on Your PC (`q4forge-pack`)

```bash
.venv/bin/q4forge-pack \
  --raw-dir data_raw \
  --out-dir data_packed \
  --pack-len 16384 \
  --max-doc-len 8000 \
  --val-ratio 0.02 \
  --meta-dir meta
```

This validates all images, splits 98% train / 2% val, packs sequences with Best-Fit Decreasing, and writes:

```text
data_packed/
  shards/images_000.tar   # uncompressed sequential tar archives (~1.5 GB max each)
  train_packed.bin        # pre-tokenized blocks, labels, MRoPE 3D positions, cu_seqlens
  val_packed.bin
  manifest.json
```

### Step 5 — Choose an Adapter Preset (`A` / `B` / `C`)

| Preset | Trainable Modules | Trainable Params | Adapter Size | Speed / VRAM (`T=16384`) | When to Use |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | Merger (Full) + Attn LoRA (`r=32`) + Shared Expert (Full) | **189.0M** | ~378 MB | **7.32 s/step** / `54.3 GiB` | Fastest; great when ViT features already capture your domain |
| **B** *(recommended)* | Preset A + ViT LoRA (`r=16`) | **196.7M** | ~394 MB | **9.95 s/step** / `56.7 GiB` | Best visual detail (anime, OCR, fine textures) |
| **C** | Preset B + Grouped LoRA (`r=8`) on all 256 routed experts | ~658M | ~1.3 GB | Slower | Maximum capacity when changing deep domain knowledge |

You can override ranks via `--attn-r`, `--vit-r`, and `--expert-r`.

### Step 6 — GPU Verification Benchmark (`--benchmark`)

Run on an 80 GB A100 (RunPod or Colab) before starting a full training run:

```bash
HF_XET_HIGH_PERFORMANCE=1 TRITON_CACHE_DIR=/tmp/triton_cache \
  .venv/bin/q4forge-train \
  --benchmark \
  --repo Qwen/Qwen4-35B-A3B \
  --preset A \
  --also-preset-b \
  --delete-shards \
  --cache-dir /tmp/hf_cache \
  --triton-cache /tmp/triton_cache
```

To test the exact same benchmark logic on a **12 GB local GPU** (Mini-VLM):

```bash
.venv/bin/q4forge-train --benchmark --mini --preset B
```

### Step 7 — Training on Google Colab A100 80GB or RunPod

**Copy `data_packed/` to local SSD first** (avoids Google Drive / network FS bottlenecks):

```bash
# Example for Colab (after mounting Google Drive)
cp -r /content/drive/MyDrive/q4forge/data_packed /content/data_packed
```

Launch full training (with `--grad-accum`, `--schedule-steps`, periodic eval, and async checkpointing):

```bash
HF_XET_HIGH_PERFORMANCE=1 TRITON_CACHE_DIR=/tmp/triton_cache \
  .venv/bin/q4forge-train \
  --repo Qwen/Qwen4-35B-A3B \
  --preset B \
  --delete-shards \
  --data-dir /content/data_packed \
  --out-dir /content/drive/MyDrive/q4forge/runs/sft_run1 \
  --cache-dir /tmp/hf_cache \
  --triton-cache /tmp/triton_cache \
  --epochs 1 \
  --grad-accum 4 \
  --lr 1e-4 \
  --full-lr 5e-5 \
  --warmup-steps 20 \
  --schedule-steps 0 \
  --max-steps 100000 \
  --save-every-minutes 15 \
  --eval-every-steps 50 \
  --ckpt-mode full
```

**Resume after disconnection** (verified bit-identical):

```bash
HF_XET_HIGH_PERFORMANCE=1 TRITON_CACHE_DIR=/tmp/triton_cache \
  .venv/bin/q4forge-train \
  --repo Qwen/Qwen4-35B-A3B \
  --preset B \
  --delete-shards \
  --data-dir /content/data_packed \
  --out-dir /content/drive/MyDrive/q4forge/runs/sft_run1 \
  --resume /content/drive/MyDrive/q4forge/runs/sft_run1/checkpoints/latest \
  --cache-dir /tmp/hf_cache \
  --triton-cache /tmp/triton_cache \
  --save-every-minutes 15 \
  --eval-every-steps 50 \
  --max-steps 100000
```

### Step 8 — Clean Merge to BF16 (`q4forge-merge`)

Merge the trained adapter shard-by-shard into a standard Hugging Face BF16 checkpoint (ready for inference, vLLM, or GGUF quantization):

```bash
.venv/bin/q4forge-merge \
  --adapter-dir runs/sft_run1/checkpoints/latest \
  --base-repo Qwen/Qwen4-35B-A3B \
  --out-dir merged_bf16 \
  --delete-base-shards
```

### Step 9 — Run the Local Test Suite (`pytest`)

```bash
.venv/bin/pytest -v
```

- `tests/test_env.py`, `tests/test_fla_compat.py`: environment, Triton/CUDA SM80+ compatibility, and `fla` autotune patch.
- `tests/test_parity_oracle.py`, `tests/test_vlm_parity.py`: bit-exact parity vs `transformers==5.26.0` (text + ViT).
- `tests/test_packing_gold.py`, `tests/test_vlm_packing_gold.py`, `tests/test_qsa_flex.py`: Sequence Packing Gold Tests (zero cross-document leakage) + QSA v2 SDPA/flex parity.
- `tests/test_moe_w8a16.py`, `tests/test_real_layer_w8a16.py`: Triton W8A16 Grouped GEMM parity + real 256-expert shard validation.
- `tests/test_engram_cpu.py`, `tests/test_lm_head_filter.py`: INT8 CPU Engram + filtered Liger FLCE.
- `tests/test_dataset_packer.py`, `tests/test_loader_sharded.py`, `tests/test_lora_adapters.py`, `tests/test_merge_sharded.py`, `tests/test_train_and_benchmark.py`: offline packer, streaming loader, LoRA/GroupedLoRA, shard-by-shard merge, and bit-identical `--resume`.

---

## 5. Repository Structure & Troubleshooting

```text
q4forge/
├── colab/
│   └── setup_and_bench.sh        # One-shot Colab A100 setup & benchmark script
├── src/q4forge/
│   ├── config.py                 # Mini-VLM / text configs for local testing
│   ├── dataset.py                # q4forge-pack offline packer + streaming tar Dataset
│   ├── engram_cpu.py             # INT8 CPU Engram table + async double-buffered prefetcher
│   ├── fla_compat.py             # Automatic SM80 autotuner patch for fla==0.6.1
│   ├── flex_qsa.py               # QSA v2 (SDPA bypass <=2048 + bucketed flex_attention)
│   ├── loader.py                 # Shard-by-shard streaming loader with --delete-shards
│   ├── lora.py                   # Native LoRALinear & GroupedLoRA (_grouped_mm)
│   ├── merge.py                  # q4forge-merge shard-by-shard BF16 merger
│   ├── model.py                  # Qwen4TrainModel (text + multimodal + 5-point isolation)
│   ├── moe_w8a16.py              # Triton W8A16 Grouped GEMM forward & dX backward
│   ├── packing.py                # Sequence packing structures & MRoPE helpers
│   ├── train.py                  # q4forge-train CLI, benchmark, SFT loop, --resume
│   └── vision.py                 # 27-layer ViT + Merger with checkpointing
├── tests/                        # 56 automated tests
├── a100_benchmark.txt            # v1 A100 SXM 80GB benchmark log
├── a100_benchmark_v2.txt         # v2 A100 SXM 80GB benchmark log
├── dataset_arqui.md              # Multimodal distillation dataset specification (ES)
├── LICENSE                       # Apache License 2.0
└── pyproject.toml                # Package metadata & CLI entry points
```

### Troubleshooting

- **Faster Hugging Face downloads:** Set `HF_XET_HIGH_PERFORMANCE=1` (preferred in `huggingface_hub>=2.6` over `HF_HUB_ENABLE_HF_TRANSFER=1`) and optionally export `HF_TOKEN` to avoid unauthenticated rate limits.
- **Amortizing Triton JIT compilation:** Always pass `--triton-cache /path/to/cache` (or `TRITON_CACHE_DIR=/path/to/cache`) so `flex_attention` and W8A16 autotune kernels are cached across runs.
- **Why `q4forge` patches `fla==0.6.1` on SM80:** `fla`'s `chunk_gated_delta_rule_bwd_kernel_wy_dqkg` includes autotune configs (`BK=128`, `BV>=64`, `num_warps=8`, `num_stages>2`) that trigger `cudaErrorIllegalAddress` on A100 SM80 with `triton==3.6.0`. `q4forge.fla_compat.patch_fla_for_sm80()` automatically restricts this kernel to 8 verified SM80 configs on import.
- **Use `--ckpt-mode full` at `T=16384`:** On 80 GB GPUs, `--ckpt-mode selective` OOMs at `T=16384` (~78+ GiB), whereas `--ckpt-mode full` (the default) runs comfortably at `54.3 GiB` (Preset A) and `56.7 GiB` (Preset B).
- **Running `train.py` directly:** Prefer the installed entry point `q4forge-train` or `python -m q4forge.train` (not `python src/q4forge/train.py`, which fails on relative imports).
