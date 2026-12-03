#!/usr/bin/env bash
# EmoBERTa: 5 seeds x {IEMOCAP, MELD}, two runs at a time, each gated on validate_run.py.
# Skips any (dataset, seed) whose dump already exists and validates.
set -u
cd "$(dirname "$0")"
P=${PROCL_PYTHON:-python}
GPUS=(1 2)
LOG=logs/queue_emoberta.log
mkdir -p logs results scratch
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

run_one() {
  local ds=$1 seed=$2 gpu=$3
  local tag="emoberta__${ds,,}__seed${seed}"
  local t0=$SECONDS
  say "GPU${gpu} START ${tag}"
  CUDA_VISIBLE_DEVICES=$gpu $P run_one.py --dataset "$ds" --seed "$seed" \
      > "logs/${tag}.log" 2>&1
  local rc=$?
  local mins=$(( (SECONDS - t0) / 60 ))
  if [ $rc -ne 0 ]; then
    say "GPU${gpu} FAIL  ${tag} rc=${rc} (${mins} min) -- see logs/${tag}.log"
    return 1
  fi
  if ! $P -I validate_run.py "results/${tag}.json" >> logs/validate.log 2>&1; then
    say "GPU${gpu} FAIL  ${tag} did not pass validation (${mins} min)"
    tail -3 logs/validate.log | tee -a "$LOG"
    return 1
  fi
  local wf1
  wf1=$($P -I -c "import json;print('%.2f'%(100*json.load(open('results/${tag}.json'))['metrics']['weighted_f1']))")
  say "GPU${gpu} DONE  ${tag} rc=0 W-F1=${wf1} (${mins} min)"
}

JOBS=()
for ds in IEMOCAP MELD; do
  for seed in 42 43 44 45 46; do
    tag="emoberta__${ds,,}__seed${seed}"
    if [ -f "results/${tag}.json" ] && $P -I validate_run.py "results/${tag}.json" >/dev/null 2>&1; then
      say "SKIP  ${tag} (already present and valid)"
    else
      JOBS+=("${ds}:${seed}")
    fi
  done
done
say "queued ${#JOBS[@]} runs on GPUs ${GPUS[*]}"

i=0
while [ $i -lt ${#JOBS[@]} ]; do
  pids=()
  for gpu in "${GPUS[@]}"; do
    [ $i -lt ${#JOBS[@]} ] || break
    ds=${JOBS[$i]%%:*}; seed=${JOBS[$i]##*:}
    run_one "$ds" "$seed" "$gpu" &
    pids+=($!)
    i=$((i+1))
    sleep 20            # stagger model loading
  done
  for p in "${pids[@]}"; do wait "$p" || true; done
done
say "all done"
