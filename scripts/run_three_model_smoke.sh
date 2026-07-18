#!/usr/bin/env bash

ROOT=/home/tahiti/RIFT
SCRIPT="$ROOT/scripts/smoke_local_model.py"
LOGDIR="$ROOT/logs/smoke"

QWEN_PY=/home/tahiti/Forensics/.venv_forensics/bin/python
MISTRAL_PY=/home/tahiti/Malashin_Projects/.venv_a100/bin/python
GEMMA_PY=/home/tahiti/Forensics/.venv_forensics/bin/python

QWEN_MODEL="$ROOT/models/Qwen3-8B"
MISTRAL_MODEL="$ROOT/models/Mistral-7B-Instruct-v0.3"
GEMMA_MODEL="$ROOT/models/Gemma-3-12B-it"

mkdir -p "$LOGDIR"
rm -f "$LOGDIR/qwen.rc" "$LOGDIR/mistral.rc" "$LOGDIR/gemma.rc"

echo "=== WAITING FOR FREE GPU ==="

while nvidia-smi \
    --query-compute-apps=pid \
    --format=csv,noheader,nounits 2>/dev/null \
    | grep -q '[0-9]'; do

    nvidia-smi \
      --query-compute-apps=pid,process_name,used_memory \
      --format=csv,noheader

    echo "[WAIT] GPU ещё занят; повтор через 3 секунды"
    sleep 3
done

echo
echo "=== GPU IS FREE ==="
nvidia-smi \
  --query-gpu=name,memory.total,memory.used,memory.free \
  --format=csv,noheader

echo
echo "=== PARALLEL SMOKE: QWEN + MISTRAL ==="

(
  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$QWEN_PY" "$SCRIPT" \
      --kind qwen \
      --model "$QWEN_MODEL" \
      2>&1 \
      | tee "$LOGDIR/qwen.log" \
      | sed -u 's/^/[QWEN] /'

  echo "${PIPESTATUS[0]}" > "$LOGDIR/qwen.rc"
) &
QWEN_JOB=$!

sleep 2

(
  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$MISTRAL_PY" "$SCRIPT" \
      --kind mistral \
      --model "$MISTRAL_MODEL" \
      2>&1 \
      | tee "$LOGDIR/mistral.log" \
      | sed -u 's/^/[MISTRAL] /'

  echo "${PIPESTATUS[0]}" > "$LOGDIR/mistral.rc"
) &
MISTRAL_JOB=$!

wait "$QWEN_JOB"
wait "$MISTRAL_JOB"

QWEN_RC=$(cat "$LOGDIR/qwen.rc" 2>/dev/null)
MISTRAL_RC=$(cat "$LOGDIR/mistral.rc" 2>/dev/null)

echo
echo "Parallel results: Qwen=$QWEN_RC Mistral=$MISTRAL_RC"

if [ "$QWEN_RC" != "0" ]; then
  echo
  echo "=== QWEN PARALLEL RUN FAILED; RETRYING ALONE ==="

  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$QWEN_PY" "$SCRIPT" \
      --kind qwen \
      --model "$QWEN_MODEL" \
      2>&1 \
      | tee "$LOGDIR/qwen_retry.log" \
      | sed -u 's/^/[QWEN-RETRY] /'

  QWEN_RC=${PIPESTATUS[0]}
fi

if [ "$MISTRAL_RC" != "0" ]; then
  echo
  echo "=== MISTRAL PARALLEL RUN FAILED; RETRYING ALONE ==="

  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$MISTRAL_PY" "$SCRIPT" \
      --kind mistral \
      --model "$MISTRAL_MODEL" \
      2>&1 \
      | tee "$LOGDIR/mistral_retry.log" \
      | sed -u 's/^/[MISTRAL-RETRY] /'

  MISTRAL_RC=${PIPESTATUS[0]}
fi

echo
echo "=== GEMMA SMOKE ==="

env \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=0 \
  CUDA_MODULE_LOADING=LAZY \
  PYTHONUNBUFFERED=1 \
  TOKENIZERS_PARALLELISM=false \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  "$GEMMA_PY" "$SCRIPT" \
    --kind gemma \
    --model "$GEMMA_MODEL" \
    2>&1 \
    | tee "$LOGDIR/gemma.log" \
    | sed -u 's/^/[GEMMA] /'

GEMMA_RC=${PIPESTATUS[0]}
echo "$GEMMA_RC" > "$LOGDIR/gemma.rc"

echo
echo "=== FINAL RESULT ==="
echo "Qwen3-8B:             $QWEN_RC"
echo "Mistral-7B-Instruct:  $MISTRAL_RC"
echo "Gemma-3-12B-it:       $GEMMA_RC"

echo
echo "=== SMOKE MARKERS ==="
grep -H '\[SMOKE_OK\]' "$LOGDIR"/*.log 2>/dev/null

echo
echo "=== FINAL GPU STATE ==="
nvidia-smi \
  --query-gpu=name,memory.total,memory.used,memory.free \
  --format=csv,noheader
