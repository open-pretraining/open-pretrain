#!/usr/bin/env bash
# ==============================================================================
# Dragon-8GB (85.71M) Reproducible 1-Command Cloud GPU Runner
# Companion to: https://openpretrain.ai/guides/how-to-pretrain-your-dragon/
#
# Architecture:
#   - 85,705,856 params (85.71M) | L=12, d_model=640, d_ff=2752, GQA=10/2, V=16384, S=1024
#   - Hybrid Muon (75.20M 2D hidden weights) + AdamW (10.50M embeddings + 1D norms)
#   - Warmup-Stable-Decay (WSD) schedule with 1 - sqrt(t) cooldown
#   - Activation checkpointing + checkpointed chunked cross-entropy (chunk=256)
#
# Expected VRAM (modeled via scripts/dragon_train.py --dry-run):
#   - 2.09 GB BF16 (2.087 GB total; +5.91 GB headroom under an 8.00 GB GPU ceiling)
#   - 2.27 GB FP32 fallback if run without CUDA BF16 support
#
# Expected Wall-Clock (Chinchilla 20*N = 1.71B tokens => 26,156 steps @ 65,536 tok/step):
#   - ~16.3 h @ 15 TFLOP/s sustained BF16 on an 8 GB consumer GPU (~29.2k tok/s)
#   - ~3-5 h on a cloud RTX 4090 or A10G GPU
#
# Usage:
#   # Quick smoke check on the bundled CC0 abstracts (1000 steps):
#   bash scripts/run_dragon_8gb_cloud.sh
#
#   # Full Chinchilla 1.71B-token run on a real open corpus (e.g. FineWeb-Edu / Dolma):
#   CORPUS=/data/fineweb_edu.txt STEPS=26156 EVAL_EVERY=500 SAVE_EVERY=1000 \
#     bash scripts/run_dragon_8gb_cloud.sh
#
#   # Optional Stage-2 WSD cooldown on local domain text (reusing Stage-1 tokenizer):
#   python3 scripts/dragon_train.py \
#     --preset dragon-8gb --bf16 --optimizer muon \
#     --corpus /data/stage2_domain.txt --steps 26156 \
#     --resume checkpoints/dragon_8gb/checkpoint.pt --allow-corpus-change \
#     --manifest-out runs/dragon_8gb_stage2_measured.json --out-dir checkpoints/dragon_8gb_s2
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
CORPUS="${CORPUS:-corpus/abstracts.txt}"
STEPS="${STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-250}"
SAVE_EVERY="${SAVE_EVERY:-250}"
SEED="${SEED:-42}"
OUT_DIR="${OUT_DIR:-checkpoints/dragon_8gb}"
MANIFEST_OUT="${MANIFEST_OUT:-runs/dragon_8gb_measured.json}"

echo "=========================================================================="
echo "Dragon-8GB Cloud GPU Run"
echo "  corpus       : ${CORPUS}"
echo "  steps        : ${STEPS} (65,536 tok/step; Chinchilla 1.71B tok = 26,156 steps)"
echo "  optimizer    : muon (Hybrid Muon + AdamW, WSD schedule)"
echo "  precision    : --bf16 (CUDA BF16 autocast; ~2.09 GB VRAM modeled)"
echo "  out_dir      : ${OUT_DIR}"
echo "  manifest_out : ${MANIFEST_OUT}"
echo "=========================================================================="

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

# 1. Verify exact analytical VRAM budget before allocating training state
"${PYTHON}" scripts/dragon_train.py \
  --preset dragon-8gb \
  --bf16 \
  --optimizer muon \
  --corpus "${CORPUS}" \
  --steps "${STEPS}" \
  --dry-run

# 2. Run reproducible dragon-8gb training with BF16, Hybrid Muon, and WSD schedule
"${PYTHON}" scripts/dragon_train.py \
  --preset dragon-8gb \
  --bf16 \
  --optimizer muon \
  --corpus "${CORPUS}" \
  --steps "${STEPS}" \
  --eval-every "${EVAL_EVERY}" \
  --save-every "${SAVE_EVERY}" \
  --seed "${SEED}" \
  --out-dir "${OUT_DIR}" \
  --manifest-out "${MANIFEST_OUT}"

cat <<EOF

==========================================================================
Training complete!
  Checkpoint : ${OUT_DIR}/checkpoint.pt
  Tokenizer  : ${OUT_DIR}/tokenizer.json
  Manifest   : ${MANIFEST_OUT}

Next step — Convert to GGUF and serve locally via Ollama / OpenCode:
  1. Export ${OUT_DIR}/checkpoint.pt + ${OUT_DIR}/tokenizer.json to a
     Hugging Face LlamaForCausalLM directory (config.json, model.safetensors,
     tokenizer.json).
  2. Convert to GGUF and quantize with llama.cpp:
       python3 /path/to/llama.cpp/convert_hf_to_gguf.py hf_dragon_8gb \\
         --outfile dragon-8gb-f16.gguf --outtype f16
       /path/to/llama.cpp/build/bin/llama-quantize \\
         dragon-8gb-f16.gguf dragon-8gb-q4_k_m.gguf Q4_K_M
  3. Register and run in Ollama:
       cat <<'MODELFILE' > Modelfile
       FROM ./dragon-8gb-q4_k_m.gguf
       PARAMETER temperature 0.7
       PARAMETER top_k 40
       PARAMETER num_ctx 1024
       MODELFILE
       ollama create dragon-8gb -f Modelfile
       ollama run dragon-8gb "We introduce "
  4. Use in OpenCode by pointing an OpenAI-compatible local provider at
     http://localhost:11434/v1 with model "dragon-8gb".
==========================================================================
EOF
