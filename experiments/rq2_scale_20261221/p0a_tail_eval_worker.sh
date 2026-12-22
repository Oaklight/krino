#!/bin/bash
# Fresh-row replication on the 39 held-apart test rows never used in P0-A.
# usage: p0a_tail_eval_worker.sh GPU BASE ARM CONDITION
GPU=$1; BASE=$2; ARM=$3; COND=$4
CODE=$HOME/scratch/rq2_scale_20261221/code
PY=/home/pding/miniforge3/envs/jev-ladder/bin/python
mkdir -p "$BASE/splits"
if [ ! -f "$BASE/splits/test_tail39.jsonl" ]; then
  PYTHONPATH=$CODE python3 - "$BASE" <<'PY'
import json,sys
from pathlib import Path
from model.evaluation import position_bias_data as pbd
base=Path(sys.argv[1])
rows=[json.loads(l) for l in open("/home/pding/scratch/pbtrain/ig/rows.jsonl")]
test=pbd.split_rows(rows)["test"]
tail=test[100:]
assert len(tail)==39
p=base/"splits"/"test_tail39.jsonl"
p.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in tail))
print("tail",len(tail))
PY
fi
for MODE in random hard; do
  OUT=$BASE/$COND/eval_test_tail39_${MODE}
  mkdir -p "$OUT"
  if [ -f "$OUT/gate.json" ]; then continue; fi
  echo "RUN $(date -u +%FT%TZ) gpu=$GPU $COND test_tail39 $MODE"
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$CODE $PY -m model.scripts.position_bias_probe \
    --run --heads retained --arms "$ARM" --ks 32,256 \
    --exploratory-rows "$BASE/splits/test_tail39.jsonl" \
    --pool-file "$BASE/splits/train.jsonl" \
    --smoke --adapter "$BASE/$COND/adapter.pt" \
    --null-ks , --distractors "$MODE" --n-items 100 --n-random 10 \
    --seed 0 --n-boot 200 --budget-min 30 --code-commit 1d85dc7 \
    --per-item-output "$OUT/per_item.jsonl" --output "$OUT/gate.json" \
    > "$OUT/run.log" 2>&1
  echo "DONE $(date -u +%FT%TZ) gpu=$GPU $COND $MODE rc=$?"
done
