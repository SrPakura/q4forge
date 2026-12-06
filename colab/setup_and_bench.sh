#!/usr/bin/env bash
# =============================================================================
# q4forge — Despliegue y benchmark de 5 minutos en Google Colab A100 80GB
# (Spec #4, Parte 5). Autocontenido: copia este archivo a una celda y ejecútalo.
#
# Uso:
#   !bash colab/setup_and_bench.sh            # instala el stack + corre --benchmark
#
# El stack es EXACTAMENTE el validado en Spec #1 (RTX 4070 + A100 SM80):
#   torch 2.11.0+cu128, causal-conv1d 1.7.0 (Astral), flash-linear-attention
#   0.6.1, liger-kernel 0.8.6, transformers 5.26.0, tiktoken oficial,
#   hf_transfer, safetensors, pillow.
#
# Restricciones respetadas: 0 FP8 hardware / TMA / wgmma (solo INT8->BF16 en
# registros y flex_attention SM80 con fallback verificado a SM89).
# =============================================================================
set -euo pipefail

Q4FORGE_DIR="${Q4FORGE_DIR:-/content/q4forge}"
TRITON_CACHE="${TRITON_CACHE:-/content/triton_cache}"
export HF_HOME="${HF_HOME:-/content/hf_cache}"
export HF_XET_HIGH_PERFORMANCE=1
export TRITON_CACHE_DIR="$TRITON_CACHE"
mkdir -p "$TRITON_CACHE" "$HF_HOME"

echo "== [1/4] Instalando uv y el stack exacto validado =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv pip install --system --index-strategy unsafe-best-match \
  "torch==2.11.0+cu128" --index-url "https://download.pytorch.org/whl/cu128" || \
  uv pip install --system "torch==2.11.0"
uv pip install --system \
  "causal-conv1d==1.7.0" \
  --find-links "https://github.com/astral-shine/causal-conv1d/releases" 2>/dev/null || \
  uv pip install --system "causal-conv1d==1.7.0"
uv pip install --system \
  "flash-linear-attention==0.6.1" \
  "liger-kernel==0.8.6" \
  "transformers==5.26.0" \
  "tiktoken==0.14.0" \
  "safetensors" \
  "pillow" \
  "numpy" \
  "xgrammar" \
  "huggingface_hub"

echo "== [2/4] Instalando q4forge (editable) =="
if [ ! -d "$Q4FORGE_DIR" ]; then
  # Sube el repo desde tu PC con:
  #   tar czf q4forge.tgz --exclude .venv --exclude scratch --exclude .pytest_cache . && \
  #   (en Colab) !tar xzf /content/q4forge.tgz -C /content/q4forge
  echo "ERROR: sube primero el repo a $Q4FORGE_DIR (ver comentario arriba)."
  exit 1
fi
uv pip install --system -e "$Q4FORGE_DIR"
export PYTHONPATH="$Q4FORGE_DIR/src:${PYTHONPATH:-}"

echo "== [3/4] Verificación de entorno =="
python - <<'EOF'
import torch
from transformers import Qwen4MoeConfig
import fla, causal_conv1d, liger_kernel
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| SM", torch.cuda.get_device_capability(torch.cuda.current_device()))
print("transformers OK | fla OK | causal-conv1d OK | liger OK")
smem = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
print(f"shared_memory_per_block_optin: {smem / 1024:.0f} KiB "
      f"({'SM80 rama grande de flex_qsa' if smem >= 128*1024 else 'tiles SM89'})")
EOF

echo "== [4/4] Benchmark de 5 minutos (A100 80GB, disco < 10 GB) =="
# Descarga shard a shard (pico de disco = 1 shard de ~3,5 GB + index),
# cuantiza los 256 expertos a INT8 (30,1 GiB VRAM) y el Engram a INT8 CPU
# (19,07 GiB RAM), y borra cada shard del SSD tras cargarlo.
python -m q4forge.train \
  --benchmark \
  --repo Qwen/Qwen4-35B-A3B \
  --preset A \
  --delete-shards \
  --cache-dir "$HF_HOME" \
  --triton-cache "$TRITON_CACHE" \
  --also-preset-b

# =============================================================================
# ENTRENAMIENTO REAL (2 horas aprox para 30M tokens con preset B):
#   1) Sube data_packed/ (train_packed.bin + val_packed.bin + manifest.json +
#      shards/*.tar) a Google Drive, p. ej. /content/drive/MyDrive/q4forge/.
#   2) Copia al SSD local (20-30 s) y lanza:
#
# from google.colab import drive; drive.mount('/content/drive')
# !cp -r /content/drive/MyDrive/q4forge/data_packed /content/data_packed
# !python -m q4forge.train \
#     --repo Qwen/Qwen4-35B-A3B \
#     --preset B \
#     --delete-shards \
#     --data-dir /content/data_packed \
#     --out-dir /content/drive/MyDrive/q4forge/runs/sft_anime \
#     --triton-cache /content/triton_cache \
#     --cache-dir /content/hf_cache \
#     --epochs 1 --grad-accum 4 --lr 1e-4 --full-lr 5e-5 \
#     --save-every-minutes 15 --eval-every-steps 50 \
#     --max-steps 100000
#
#   Tras una desconexión, reanuda EXACTAMENTE donde iba:
# !python -m q4forge.train \
#     --repo Qwen/Qwen4-35B-A3B --preset B \
#     --data-dir /content/data_packed \
#     --out-dir /content/drive/MyDrive/q4forge/runs/sft_anime \
#     --resume /content/drive/MyDrive/q4forge/runs/sft_anime/checkpoints/latest \
#     --save-every-minutes 15 --eval-every-steps 50 --max-steps 100000
#
#   MERGE a BF16 (en tu PC con el checkpoint original, o aquí):
# !q4forge-merge \
#     --adapter-dir /content/drive/MyDrive/q4forge/runs/sft_anime/checkpoints/latest \
#     --base-repo Qwen/Qwen4-35B-A3B \
#     --out-dir /content/drive/MyDrive/q4forge/merged_bf16 \
#     --delete-base-shards
# =============================================================================
