#!/usr/bin/env bash

ROOT=/home/tahiti/RIFT
WORKER="$ROOT/scripts/rift_generation_worker.py"

MODEL_KEY="$1"

if [ "$MODEL_KEY" = "qwen3_8b" ]; then
  PYTHON_BIN=/home/tahiti/Forensics/.venv_forensics/bin/python
elif [ "$MODEL_KEY" = "mistral_7b" ]; then
  PYTHON_BIN=/home/tahiti/Malashin_Projects/.venv_a100/bin/python
elif [ "$MODEL_KEY" = "gemma3_12b" ]; then
  PYTHON_BIN=/home/tahiti/Forensics/.venv_forensics/bin/python
else
  echo "Usage:"
  echo "  bash resume_one_model.sh qwen3_8b"
  echo "  bash resume_one_model.sh mistral_7b"
  echo "  bash resume_one_model.sh gemma3_12b"
  return 1 2>/dev/null || true
fi

env \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=0 \
  CUDA_MODULE_LOADING=LAZY \
  PYTHONUNBUFFERED=1 \
  TOKENIZERS_PARALLELISM=false \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  "$PYTHON_BIN" "$WORKER" \
    --model-key "$MODEL_KEY" \
    --max-input-tokens 4096 \
    --status-every 10
