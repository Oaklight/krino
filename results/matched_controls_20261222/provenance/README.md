# Matched controls provenance

Run dates: 2026-12-22 (UTC). Host names are redacted as `<host>` in committed artifacts. Raw paths remain in the scratch output tree `~/scratch/krino_matched_controls_20261222` on the GPU host.

## Timing readout path

RQ2 times LoRA adapters merged into the frozen backbone and scored through each arm's LM-head readout (`lmhead_pilot.arm_panel2` / `arm_marker`), not the RQ3 `frozen_head` or `joint` learned-head paths. The candidate-wise Tree uses the `cand_tree` layout in `model/scripts/position_bias_probe.py`. Per arm/seed the sweep order was seed 42 then 43, and arm order was panel2, marker_causal, list_score_chain, list_score_cand_tree. The K order was 8,16,32,64,128,256. Two complete K-inclusive runs were made; their ratio agreed within about 1%. The final artifact directory is the latest run. No drift correction across arms is applied, so the reader should treat the ordering as a disclosed limitation.


- Worktree branch: `test/rq2-rq3-matched-controls`, base `53b002a7a690eb1416e63056782e062f8ba4f0ff`.
- Model: `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- RQ3 study tree: `981ccdd` plus the native-control patch in this branch's `model/scripts/rq3_native_control.py` and `rq3_native_common.py`. The self-contained evaluator reproduces the completed control outputs.
- RQ2 harness: `80ae69a` matrix plus the candidate-wise tree arm added in `model/scripts/bench_latency_matrix.py`.

## Commands

RQ2 final timing:

```bash
CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 python -u -m model.scripts.bench_latency_matrix \
  --mode matrix --device cuda:0 \
  --adapter <host>/scratch/pbtrain/ig_run_d309efd_s{42,43}/{panel2,marker_causal,list_score_chain,list_score_cand_tree}/adapter.pt \
  --arms panel2|marker_causal|list_score_chain|list_score_cand_tree \
  --ctx 1024 --opt 64 --ks 8,16,32,64,128,256 \
  --cell-budget-s 20 --min-reps 20 --max-reps 20 \
  --code-commit 53b002a7a690eb1416e63056782e062f8ba4f0ff \
  --output <host>/scratch/krino_matched_controls_20261222/rq2_latency_k16/matched_<arm>_s<seed>.jsonl
```

RQ3 native control:

```bash
CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 python -u -m model.scripts.rq3_eval_orders_k \
  --runner-json runner_native.json --tag {marker_causal,panel2}_frozen_head_s{42,43} \
  --plan <host>/gold-arm-data/plan_indep/plan.jsonl --plan-sha256 86dae18afef17241 \
  --outdir <host>/scratch/krino_matched_controls_20261222/rq3_native_control/full_<tag> \
  --orders canonical,reversed,rand0,rand1 --cross-k-subsets 2,3,4 \
  --subset-seed 0 --native-control
```

RQ3 self-contained reproduction smoke:

```bash
CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 python -u -m model.scripts.rq3_native_control \
  --runner-json runner_native.json --tag {marker_causal,panel2}_frozen_head_s42 \
  --plan <host>/gold-arm-data/plan_indep/plan.jsonl --plan-sha256 86dae18afef17241 \
  --outdir repro_<readout> --limit 8
```

Analyses:

```bash
python -m model.scripts.rq2_matched_latency --latency-dir rq2_latency \
  --out rq2_latency/matched_latency_summary.json \
  --inventory-latency-raw <host>/scratch/v2bench/export/latency_raw.json \
  --inventory-candtree <host>/scratch/v2bench/export/candtree_timing.json

python -m model.scripts.rq3_native_control_analysis \
  # Host layout: full_* under the run root.  In the committed tree the same
  # directories live under rq3_native_control/controls/, so use
  # --native-root results/matched_controls_20261222/rq3_native_control --native-glob 'full_*'.
  --native-root rq3_native_control --native-glob 'full_*' \
  --orders-root <host>/scratch/rq3_study/eval_orders_k \
  --runs-root <host>/scratch/rq3_study/runs \
  --plan <host>/gold-arm-data/plan_indep/plan.jsonl \
  --plan-sha256 86dae18afef17241 --out rq3_native_control/native_control_analysis.json
```

## Hashes

Plan and model:

- `plan_indep/plan.jsonl` sha256 `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da`.
- Model revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.

RQ2 adapters (seed 42 / seed 43):

- `panel2`: `ce4a893150b683216ce48f83bc8cc886e43517d86206fc602e6b712aa22e52f7` / `4c3a1ce8e95b9a2504f9c56c978b63df8823a56c3224eb9244881f9d4c05bd8a`
- `marker_causal`: `fec00325f97fe2588c229a70c1ef6d8c8c363f2aad2e0c287b97a627b42699c2` / `0dfd2932f151d048ef2ad72dbb1f60472603c578b854e6a7009a714152ddd679`
- `list_score_chain`: `41f4bbf245b15dfbdf65402823afc348b904643da6679347931d925609920896` / `0988bbf1bbea5e45e977e16e299b7352b2fbd2889fa47b20f8bcfc1175934e1b`
- `list_score_cand_tree`: `0445788b1fa4e483d71a06e16305173596b87c6eb7cd117fef70b4bd8d19ea54` / `e8845f51ea78b452d448ed7d09c23d68ba98cc227cb8917b212b3737b0c1ba22`

RQ3 source frozen-head checkpoints:

- `marker_causal_frozen_head_s42`: `46c423d781514a138be04123e8f045db5a05e1815d31ba439c81d0092c2eb939`
- `marker_causal_frozen_head_s43`: `ef94e90e16b50f1f8a0b8ccb687c97abf20a106b3d24468b6e24a6c9d95044b4`
- `panel2_frozen_head_s42`: `dfe1171d53c80c1335396fb25993c4331ed6821e52fe1ca73979f510f58e0913`
- `panel2_frozen_head_s43`: `62c97468ed9df311f59f16d92315164f942aceff7f495a38644032511055f40d`

Per-file SHA-256 for RQ3 controls is in each `meta.json`. RQ2 per-file raw timing JSONL is unmodified.

## Process and GPU state

- Final RQ2 run PIDs are in `logs/pids_k16.txt`. Driver log: `logs/rq2_k16_driver.log`.
- RQ3 PIDs are in `logs/pids.txt`. Driver log: `logs/rq3_native_full_driver.log`.
- GPU 4 and GPU 5 were at 4 MiB/0% after all jobs. See `provenance/gpu_after.txt`.
- Failed launcher attempts are under `logs/attempts/` and are not used in any result.
