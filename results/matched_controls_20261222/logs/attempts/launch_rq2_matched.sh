#!/bin/bash
set -u
CODE=<host>/scratch/krino_matched_controls_20261222/code
OUT=<host>/scratch/krino_matched_controls_20261222/rq2_latency
LOG=<host>/scratch/krino_matched_controls_20261222/logs
PY=<host>/miniforge3/envs/jev-ladder/bin/python
COMMIT=53b002a7a690eb1416e63056782e062f8ba4f0ff
cd $CODE || exit 1
for seed in 42 43; do
  for arm in panel2 marker_causal list_score_chain list_score_cand_tree; do
    name="matched_${arm}_s${seed}"
    CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 PYTHONPATH=$CODE nohup $PY -u -m model.scripts.bench_latency_matrix       --mode matrix --device cuda:0       --adapter <host>/scratch/pbtrain/ig_run_d309efd_s${seed}/${arm}/adapter.pt       --arms ${arm} --ctx 1024 --opt 64 --ks 8,32,64,128,256       --cell-budget-s 20 --min-reps 20 --max-reps 20       --code-commit $COMMIT --output $OUT/${name}.jsonl       > $LOG/${name}.log 2>&1 &
    pid=$!
    echo "$(date -u +%FT%TZ) launch $name gpu=4 pid=$pid" | tee -a $LOG/pids.txt
    wait $pid
    echo "$(date -u +%FT%TZ) exit $name rc=$?" | tee -a $LOG/pids.txt
  done
done
echo "$(date -u +%FT%TZ) RQ2_MATCHED_DONE" | tee -a $LOG/pids.txt
