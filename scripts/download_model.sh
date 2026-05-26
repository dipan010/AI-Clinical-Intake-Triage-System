#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="models"
MODEL_NAME="gemma-4-26b-a4b-q4km.gguf"

mkdir -p "$MODEL_DIR"

echo "============================================"
echo "  SvasthyaSathi — Model Download Script"
echo "============================================"
echo ""
echo "This script downloads the Gemma 4 26B-A4B model."
echo "You need a Hugging Face account with access to google/gemma-4-26B-A4B-it"
echo ""
echo "Option 1: Download GGUF (for llama-cpp-python)"
echo "  huggingface-cli download google/gemma-4-26B-A4B-it-GGUF $MODEL_NAME --local-dir $MODEL_DIR"
echo ""
echo "Option 2: Use transformers (auto-downloads on first run)"
echo "  Set SVASTHYA_INFERENCE_MODE=full and the model will download automatically."
echo ""
echo "Option 3: Use mock mode (no model needed)"
echo "  Set SVASTHYA_INFERENCE_MODE=mock"
echo ""
