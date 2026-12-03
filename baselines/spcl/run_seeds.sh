#!/usr/bin/env bash
# Run the SPCL-CL-ERC baseline over our seeds, one job per GPU.
# Gated on the smoke dump validating against our own test references.
set -u
BASE=$(cd "$(dirname "$0")" && pwd)
PY=${PROCL_PYTHON:-python}
SEEDS="42 43 44 45 46"
GPUS="2 4"
TASKS="${TASKS:-iemocap meld}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export SPCL_BERT_PATH=$BASE/models/sup-simcse-roberta-large
export SPCL_TEMP_ROOT=$BASE/scratch
export HF_HUB_OFFLINE=1
mkdir -p "$BASE/results" "$BASE/logs"
cd "$BASE/upstream" || exit 1

log(){ echo "[$(date '+%F %T')] $*"; }

# ---- gate on the smoke dump -------------------------------------------------
SMOKE=$BASE/results/smoke__spcl__iemocap__seed42.json
if [ ! -f "$SMOKE" ]; then
  log "running 2-epoch smoke on GPU 2"
  CUDA_VISIBLE_DEVICES=2 $PY -u train.py \
      -tr -wp 128 -epochs 2 -temp 0.05 -tsk iemocap -psz 256 -ssz 64 \
      -train_obj spcl -cl -seed 42 \
      --results_json "$SMOKE" --run_tag smoke \
      > "$BASE/logs/smoke.log" 2>&1
  log "smoke exited rc=$? ($(( SECONDS/60 )) min)"
fi
if ! $PY "$BASE/validate_run.py" "$SMOKE" iemocap; then
  log "SMOKE VALIDATION FAILED - refusing to launch the 5-seed campaign"
  exit 1
fi
log "smoke validated; launching"

# ---- queue: one job per GPU -------------------------------------------------
run_one(){
  local task=$1 seed=$2 gpu=$3
  local tag="spcl__${task}__seed${seed}"
  local out="$BASE/results/${tag}.json"
  if [ -f "$out" ]; then log "SKIP $tag (result exists)"; return 0; fi
  log "GPU$gpu START $tag"
  local t0=$SECONDS
  CUDA_VISIBLE_DEVICES=$gpu $PY -u train.py \
      -tr -wp 128 -epochs 16 -temp 0.05 -tsk "$task" -psz 256 -ssz 64 \
      -train_obj spcl -cl -seed "$seed" \
      --results_json "$out" --run_tag "$tag" \
      > "$BASE/logs/${tag}.log" 2>&1
  local rc=$? el=$(( SECONDS - t0 ))
  if [ $rc -eq 0 ] && [ -f "$out" ]; then
    log "GPU$gpu DONE  $tag rc=$rc ($((el/60)) min)"
    $PY "$BASE/validate_run.py" "$out" "$task" >> "$BASE/logs/validate.log" 2>&1 \
      || log "GPU$gpu WARN  $tag dump failed validation"
  else
    log "GPU$gpu FAIL  $tag rc=$rc ($((el/60)) min) - see logs/${tag}.log"
  fi
}

for task in $TASKS; do
  for seed in $SEEDS; do
    # wait for a free slot
    while [ "$(jobs -rp | wc -l)" -ge "$(echo $GPUS | wc -w)" ]; do sleep 15; done
    # pick the gpu whose slot is free
    for g in $GPUS; do
      if [ ! -f "$BASE/scratch/.busy_$g" ]; then
        ( touch "$BASE/scratch/.busy_$g"; run_one "$task" "$seed" "$g";
          rm -f "$BASE/scratch/.busy_$g" ) &
        sleep 5
        break
      fi
    done
  done
done
wait
log "all done"
ls -la "$BASE/results/" | tail -15
