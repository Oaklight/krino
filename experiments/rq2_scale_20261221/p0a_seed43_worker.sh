#!/bin/bash
# Fresh-seed P0-A replication worker: one GPU, one arm, two conditions.
set -u
GPU=$1; ARM=$2
CODE=$HOME/scratch/rq2_scale_20261221/code
PY=/home/pding/miniforge3/envs/jev-ladder/bin/python
BASE=$HOME/scratch/rq2_scale_20261221/p0a_seed43
ROWS=$HOME/scratch/pbtrain/ig/rows.jsonl
MANIFEST=$HOME/scratch/pbtrain/ig/manifest.json
LEDGER=$BASE/ledger_gpu${GPU}.tsv
mkdir -p "$BASE"
if [ "$ARM" = "marker_causal" ]; then
  VAR_STEPS=200; NAT_STEPS=974
else
  VAR_STEPS=200; NAT_STEPS=495
fi
run_train() {
  local name=$1 ks=$2 steps=$3
  local out=$BASE/$name
  mkdir -p "$out"
  echo "START $(date -u +%FT%TZ) $name gpu=$GPU pid=$$" >> "$LEDGER"
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$CODE $PY -m model.scripts.position_bias_train \
    --arm "$ARM" --rows "$ROWS" --manifest "$MANIFEST" --smoke \
    --model Qwen/Qwen3-Reranker-0.6B --steps "$steps" --accum 4 --ks "$ks" \
    --lr 1e-4 --lam 0.5 --rank 16 --alpha 32 --lora-blocks 8 --seed 43 \
    --device cuda:0 --dtype bfloat16 --outdir "$out" --code-commit 1d85dc7 \
    > "$BASE/$name.log" 2>&1
  local rc=$?
  echo "END $(date -u +%FT%TZ) $name rc=$rc" >> "$LEDGER"
  return $rc
}
run_train "${ARM}_varK_s43" "8,16,32,64,128,256" "$VAR_STEPS" || exit $?
run_train "${ARM}_natural4_long_s43" "natural" "$NAT_STEPS" || exit $?
bash /tmp/p0a_eval_worker.sh "$GPU" "$ARM" "${ARM}_varK_s43" "$BASE/${ARM}_varK_s43/result.json"
bash /tmp/p0a_eval_worker.sh "$GPU" "$ARM" "${ARM}_natural4_long_s43" "$BASE/${ARM}_natural4_long_s43/result.json"
echo "WORKER_DONE $(date -u +%FT%TZ) gpu=$GPU arm=$ARM"
