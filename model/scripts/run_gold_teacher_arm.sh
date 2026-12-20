#!/bin/bash
# usage: run_arm.sh NAME GPU LOSS_MODE PLAN_DIR [extra trainer args...]
# No claim files: the GPU is checked through nvidia-smi compute processes and
# the shared ledger ${GPU_LEDGER:-~/gpu_ledger.tsv}.
set -u
NAME=$1
GPU=$2
MODE=$3
PD=$4
shift 4
SRC=${SRC:-$HOME/gold-arm-84dda18}
OUT=$HOME/gold-arm-runs/$NAME
mkdir -p $OUT
UTIL=$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
MEM=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "${UTIL:-100}" -gt 60 ] || [ "${MEM:-99999}" -gt 40000 ]; then
	echo "GPU $GPU busy (util ${UTIL}%, ${MEM} MiB); not launching $NAME" >&2
	exit 3
fi
PLAN_SHA=$(sha256sum $PD/plan.jsonl | cut -d' ' -f1)
ARGS="--model Qwen/Qwen3-Reranker-0.6B --plan $PD/plan.jsonl --plan-sha256 $PLAN_SHA --noul-gold role \
 --world 1 --rank 0 --batch-rows 8 --max-row-tokens 4096 --lr 3e-5 --seed 42 --epochs 1 --weight-decay 0.01 \
 --max-grad-norm 1.0 --score-loss ce --score-target onehot --no-stop-on-loss-rise --frozen-loss-sample 64 \
 --log-every 25 --output $OUT/result.json"
if [ "$MODE" != "ce" ]; then ARGS="$ARGS --loss-mode $MODE --teacher-targets $PD/teacher_targets.jsonl"; fi
cd $SRC
CUDA_VISIBLE_DEVICES=$GPU nohup $HOME/miniforge3/envs/jev-ladder/bin/python -m model.scripts.train_panel2_lora $ARGS "$@" >$OUT/train.log 2>&1 &
PID=$!
printf '%s\t%s\tgpu%s\tpid%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$NAME" "$GPU" "$PID" "$OUT/train.log" "$OUT/result.json" >>${GPU_LEDGER:-$HOME/gpu_ledger.tsv}
echo "$NAME gpu=$GPU pid=$PID log=$OUT/train.log result=$OUT/result.json plan_sha=$PLAN_SHA"
