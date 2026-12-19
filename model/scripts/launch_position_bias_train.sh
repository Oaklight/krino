#!/bin/bash
# usage: launch_position_bias_train.sh <rows.jsonl> <manifest.json> <outroot> <steps> [gpus: 4 ids for the four arms] [extra trainer args]
# One arm per GPU, same rows, seed, plan and step budget.  Each arm is then gated on the protected test split.
# Coordination is by running CUDA processes and the shared ledger; there are no claim files.
set -euo pipefail
rows=$1; manifest=$2; root=$3; steps=$4; gpus=${5:-0,1,2,3}; shift 5 || shift $#
IFS=, read -r -a G <<<"$gpus"
arms=(list_score_cand_tree panel2 list_score_chain marker_causal)
for i in 0 1 2 3; do
  arm=${arms[$i]}; out=$root/$arm; mkdir -p "$out"
  (
    export CUDA_VISIBLE_DEVICES=${G[$i]} HF_HUB_OFFLINE=1
    python -u -m model.scripts.position_bias_train --arm "$arm" --rows "$rows" --manifest "$manifest" \
      --steps "$steps" --seed 42 --outdir "$out" "$@" >"$out/train.log" 2>&1
    for k in 8 32 64 256; do
      python -u -m model.scripts.position_bias_probe --run --heads retained --arms "native,$arm" --ks "$k" \
        --items-file "$rows" --manifest "$manifest" --adapter "$out/adapter.pt" --null-ks , \
        ${GATE_ARGS:-} --output "$out/gate_k$k.json" >>"$out/gate.log" 2>&1
    done
  ) &
  echo "$(date -Is)	${G[$i]}	pbtrain_$arm	$!	posbias-session	$out/train.log" >> "${LEDGER:-$HOME/scratch/gpu_ledger.tsv}"
done
wait
