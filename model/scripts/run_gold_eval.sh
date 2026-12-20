#!/bin/bash
# usage: run_gold_eval.sh GPU JOB [JOB...]   with JOB = ARM:PLANNAME  (ARM=frozen for the base model)
# Evaluates a saved LoRA checkpoint with --eval-only and dumps per-row option
# logits. No claim files: the GPU is guarded through nvidia-smi and the ledger.
set -u
GPU=$1; shift
SRC=${SRC:-$HOME/gold-arm-route}
RUNS=$HOME/gold-arm-runs
for job in "$@"; do
	ARM=${job%%:*}; PLAN=${job##*:}
	PD=$HOME/gold-arm-data/$PLAN
	OUT=$HOME/gold-arm-eval/${ARM}__${PLAN}
	mkdir -p "$OUT"
	PLAN_SHA=$(sha256sum $PD/plan.jsonl | cut -d' ' -f1)
	LOAD=""
	if [ "$ARM" != frozen ]; then LOAD="--load-weights $RUNS/$ARM/result.json/lora.pt"; fi
	printf '%s\t%s\tgpu%s\tpid%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "eval:$ARM:$PLAN" "$GPU" "$$" "$OUT/eval.log" "$OUT/result.json" >>${GPU_LEDGER:-$HOME/gpu_ledger.tsv}
	cd $SRC
	CUDA_VISIBLE_DEVICES=$GPU $HOME/miniforge3/envs/jev-ladder/bin/python -m model.scripts.train_panel2_lora \
	 --model Qwen/Qwen3-Reranker-0.6B --plan $PD/plan.jsonl --plan-sha256 $PLAN_SHA --noul-gold role \
	 --world 1 --rank 0 --batch-rows 8 --max-row-tokens 4096 --lr 3e-5 --seed 42 --epochs 1 --weight-decay 0.01 \
	 --max-grad-norm 1.0 --score-loss ce --score-target onehot --no-stop-on-loss-rise --frozen-loss-sample 64 \
	 --log-every 25 --eval-only $LOAD --dump-val-predictions $OUT/val_predictions.jsonl --output $OUT/result.json >$OUT/eval.log 2>&1
	echo "$ARM $PLAN exit=$?" >>$HOME/gold-arm-eval/status.txt
done
