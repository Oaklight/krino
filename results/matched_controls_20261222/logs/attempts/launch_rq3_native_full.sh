#!/bin/bash
set -u
CODE=<host>/scratch/rq3_study/code
ROOT=<host>/scratch/krino_matched_controls_20261222/rq3_native_control
LOG=<host>/scratch/krino_matched_controls_20261222/logs
PY=<host>/miniforge3/envs/jev-ladder/bin/python
RUNNER=$ROOT/runner_native.json
PLAN=<host>/gold-arm-data/plan_indep/plan.jsonl
mapfile -t TAGS < $ROOT/tags.txt
for tag in "${TAGS[@]}"; do
  out=$ROOT/full_$tag
  mkdir -p $out
  cd $CODE || exit 1
  CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 PYTHONPATH=$CODE nohup $PY -u -m model.scripts.rq3_eval_orders_k     --runner-json $RUNNER --tag $tag --plan $PLAN --plan-sha256 86dae18afef17241     --outdir $out --orders canonical,reversed,rand0,rand1 --cross-k-subsets 2,3,4     --subset-seed 0 --native-control > $LOG/full_native_${tag}.log 2>&1 &
  pid=$!
  echo "$(date -u +%FT%TZ) launch full_native_${tag} gpu=5 pid=$pid" | tee -a $LOG/pids.txt
  wait $pid
  echo "$(date -u +%FT%TZ) exit full_native_${tag} rc=$?" | tee -a $LOG/pids.txt
done
echo "$(date -u +%FT%TZ) RQ3_NATIVE_FULL_DONE" | tee -a $LOG/pids.txt
