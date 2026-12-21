#!/bin/bash
# gate-only on existing adapters: hard distractors K=32,256; long candidates K=32.  No training.
PY=~/miniforge3/envs/jev-ladder/bin/python
T=~/projects/krino-pbtrain-d309efd; cd $T
R=~/scratch/pbtrain/ig/rows.jsonl; M=~/scratch/pbtrain/ig/manifest.json
OUT=~/scratch/pbtrain/ig_hardgate_d309efd
g=0
for s in 42 43; do for arm in list_score_cand_tree panel2 list_score_chain marker_causal; do
  A=~/scratch/pbtrain/ig_run_d309efd_s$s/$arm/adapter.pt; o=$OUT/s$s/$arm; mkdir -p $o
  (
    export CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1
    for cfg in "hard 1 32" "hard 1 256" "random 3 32"; do
      set -- $cfg
      $PY -u -m model.scripts.position_bias_probe --run --heads retained --arms "native,$arm" --ks $3 \
        --items-file $R --manifest $M --smoke --adapter $A --null-ks , --distractors $1 --long-factor $2 \
        --output $o/gate_${1}_lf$2_k$3.json >>$o/gate.log 2>&1
    done
    echo "$(date -Is)	GPU$g	hardgate_s${s}_$arm	done	posbias-session	$o" >> ~/scratch/gpu_ledger.tsv
  ) &
  echo "$(date -Is)	GPU$g	hardgate_s${s}_$arm	$!	posbias-session	$o/gate.log" >> ~/scratch/gpu_ledger.tsv
  g=$((g+1))
done; done
wait
