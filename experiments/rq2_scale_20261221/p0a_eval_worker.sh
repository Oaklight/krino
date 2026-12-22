#!/bin/bash
# usage: p0a_eval_worker.sh GPU ARM CONDITION WAIT_FILE
GPU=$1; ARM=$2; COND=$3; WAIT_FILE=$4
CODE=$HOME/scratch/rq2_scale_20261221/code
PY=/home/pding/miniforge3/envs/jev-ladder/bin/python
BASE=$HOME/scratch/rq2_scale_20261221/p0a_curriculum
while [ ! -f "$WAIT_FILE" ]; do sleep 15; done
for SPEC in "val random" "test random" "test hard"; do
  set -- $SPEC; SPLIT=$1; MODE=$2
  OUT=$BASE/$COND/eval_${SPLIT}_${MODE}
  mkdir -p "$OUT"
  if [ -f "$OUT/gate.json" ]; then echo "SKIP $COND $SPLIT $MODE"; continue; fi
  echo "RUN gpu=$GPU $COND $SPLIT $MODE $(date -u +%FT%TZ)"
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$CODE $PY -m model.scripts.position_bias_probe \
    --run --heads retained --arms "$ARM" --ks 32,256 \
    --exploratory-rows "$BASE/splits/$SPLIT.jsonl" \
    --pool-file "$BASE/splits/train.jsonl" \
    --smoke --adapter "$BASE/$COND/adapter.pt" \
    --null-ks , --distractors "$MODE" --n-items 100 --n-random 10 \
    --seed 0 --n-boot 200 --budget-min 30 \
    --code-commit 1d85dc7 \
    --per-item-output "$OUT/per_item.jsonl" --output "$OUT/gate.json" \
    > "$OUT/run.log" 2>&1
  echo "DONE gpu=$GPU $COND $SPLIT $MODE rc=$? $(date -u +%FT%TZ)"
done
echo "WORKER_DONE gpu=$GPU $COND"
