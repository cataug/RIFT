#!/usr/bin/env bash

ROOT=/home/tahiti/RIFT

PLAN_PY=/usr/bin/python3

QWEN_PY=/home/tahiti/Forensics/.venv_forensics/bin/python
MISTRAL_PY=/home/tahiti/Malashin_Projects/.venv_a100/bin/python
GEMMA_PY=/home/tahiti/Forensics/.venv_forensics/bin/python

WORKER="$ROOT/scripts/rift_generation_worker.py"
PLAN_BUILDER="$ROOT/scripts/build_generation_plan.py"
STATUS_SCRIPT="$ROOT/scripts/show_generation_status.py"

LOGDIR="$ROOT/logs/generations"
mkdir -p "$LOGDIR"

echo "=== BUILD / VALIDATE GENERATION PLAN ==="

PYTHONUNBUFFERED=1 \
"$PLAN_PY" "$PLAN_BUILDER"

echo
cat "$ROOT/data/experiment_plan/generation_plan_audit.txt"

echo
echo "=== CURRENT GPU STATE ==="

nvidia-smi \
  --query-gpu=name,memory.total,memory.used,memory.free \
  --format=csv,noheader

echo
echo "=== CHECK FOR FOREIGN GPU PROCESSES ==="

while nvidia-smi \
    --query-compute-apps=pid \
    --format=csv,noheader,nounits 2>/dev/null \
    | grep -q '[0-9]'; do

    echo "[WAIT] GPU is still occupied:"

    nvidia-smi \
      --query-compute-apps=pid,process_name,used_memory \
      --format=csv,noheader

    echo "[WAIT] retry in 5 seconds"
    sleep 5
done

echo
echo "=== GPU FREE ==="

nvidia-smi \
  --query-gpu=name,memory.total,memory.used,memory.free \
  --format=csv,noheader

run_qwen() {
  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$QWEN_PY" "$WORKER" \
      --model-key qwen3_8b \
      --max-input-tokens 4096 \
      --status-every 10
}

run_mistral() {
  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$MISTRAL_PY" "$WORKER" \
      --model-key mistral_7b \
      --max-input-tokens 4096 \
      --status-every 10
}

run_gemma() {
  env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    CUDA_MODULE_LOADING=LAZY \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    "$GEMMA_PY" "$WORKER" \
      --model-key gemma3_12b \
      --max-input-tokens 4096 \
      --status-every 10
}

echo
echo "=== PARALLEL PASS: QWEN + MISTRAL ==="

(
  run_qwen \
    2>&1 \
    | tee -a "$LOGDIR/qwen3_8b.log" \
    | sed -u 's/^/[QWEN] /'

  echo "${PIPESTATUS[0]}" \
    > "$LOGDIR/qwen3_8b.rc"
) &
QWEN_JOB=$!

sleep 5

(
  run_mistral \
    2>&1 \
    | tee -a "$LOGDIR/mistral_7b.log" \
    | sed -u 's/^/[MISTRAL] /'

  echo "${PIPESTATUS[0]}" \
    > "$LOGDIR/mistral_7b.rc"
) &
MISTRAL_JOB=$!

wait "$QWEN_JOB"
wait "$MISTRAL_JOB"

QWEN_RC=$(cat "$LOGDIR/qwen3_8b.rc" 2>/dev/null)
MISTRAL_RC=$(cat "$LOGDIR/mistral_7b.rc" 2>/dev/null)

echo
echo "Parallel pass return codes:"
echo "Qwen:    $QWEN_RC"
echo "Mistral: $MISTRAL_RC"

echo
echo "=== STATUS AFTER PARALLEL PASS ==="

"$PLAN_PY" "$STATUS_SCRIPT"

if [ "$QWEN_RC" != "0" ]; then
  echo
  echo "=== QWEN DID NOT FINISH CLEANLY; RESUME ALONE ==="

  run_qwen \
    2>&1 \
    | tee -a "$LOGDIR/qwen3_8b_retry.log" \
    | sed -u 's/^/[QWEN-RETRY] /'
fi

if [ "$MISTRAL_RC" != "0" ]; then
  echo
  echo "=== MISTRAL DID NOT FINISH CLEANLY; RESUME ALONE ==="

  run_mistral \
    2>&1 \
    | tee -a "$LOGDIR/mistral_7b_retry.log" \
    | sed -u 's/^/[MISTRAL-RETRY] /'
fi

echo
echo "=== GEMMA PASS ==="

run_gemma \
  2>&1 \
  | tee -a "$LOGDIR/gemma3_12b.log" \
  | sed -u 's/^/[GEMMA] /'

GEMMA_RC=${PIPESTATUS[0]}

echo "$GEMMA_RC" \
  > "$LOGDIR/gemma3_12b.rc"

echo
echo "=== FINAL GENERATION STATUS ==="

"$PLAN_PY" "$STATUS_SCRIPT"

echo
echo "=== FINAL GPU STATE ==="

nvidia-smi \
  --query-gpu=name,memory.total,memory.used,memory.free \
  --format=csv,noheader
