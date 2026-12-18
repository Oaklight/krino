# 75 — Track A2 predeclared exploratory 0.6B LoRA reassessment on frozen canonical v2

Date: 2026-12-18 (predeclaration written before training and before viewing baseline or
trained outcomes). **Status:** predeclared; bounded exploratory run. **NOT formal
preregistered P2**, **NOT an independent benchmark/generalization claim**.
Canonical v2 is explicitly labelled **benchmark-contaminated**; formal P2 gates
and preregistration thresholds remain unchanged and blocked. No push/merge.

## Fixed inputs and model

- Code: clean checkout at `e6801727e5c96362fe8c286b9a93310e300589a2` (local
  branch `fix/fsdp2-frozen-reference-sharding`, based on `0e03af0`; unchanged
  from `0e03af0` for LoRA plus the FSDP2 frozen-reference guard). Isolated
  worktree; no push/merge.
- Frozen data (pinned bytes verified on GPU host): canonical v2
  `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`; a20k
  train plan `e191cd4cda93d25f8cb347902995377389decf285106813090be1b29edc1c844`
  (20,000 raw; 608 masked; 19,392 train; 44 skipped over cap; 19,348 retained);
  eval plan `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334`
  (41,232 logical val rows; `internal_split`; `noul_gold=role`,
  `plan_unpermuted_noul=false`). No data mutation.
- Backbone `Qwen/Qwen3-Reranker-0.6B` bf16; LoRA last 8 blocks, rank 16,
  alpha 32, targets `q_proj,k_proj,v_proj,o_proj`, dropout 0; lr `3e-5`,
  AdamW weight decay `0.01`, clip `1.0`, warmup 0, score loss CE/onehot,
  seed 42, epochs 1, batch_rows 8, max_row_tokens 4096.
- Training path: world 4 (GPUs 4-7), `--chunk-rows 8 --chunk-tokens 32768
  --chunk-ratio 1.0 --chunk-pad-power-of-two` — the documented one-forward-per-
  step chunked path from research/71. This is explicitly a separate numerical
  method from serial per-row training (measured bf16 shape drift up to +4.81%
  loss on an extreme benchmark batch; FP32 ~0.0002%); exploratory only, not
  mixed with the formal serial arm. Full one-epoch plan: 605 optimizer steps
  at 32 global rows/step (all 19,348 retained rows). No formal prereg change.
- Budget cap for this experiment: 4 GPUs, max 25 min wall / 1.7 GPU-h training
  (plus <=0.2 GPU-h preflight and <=0.5 GPU-h analysis), one job at a time;
  hard `timeout` on training; stop on non-finite/negative loss.

## Predeclared evaluation slices and metrics

- Primary val slice V: first 4,096 logical val rows of the pinned eval plan
  (`val_rows[:4096]`; verified composition before launch: choice 2,503, noul
  1,318, score 275; 26 sources including 155 synthetic). Same slice for frozen
  base and trained model. JevBench 231 items (natural + reversed) is reported
  separately, not as primary.
- Readout: panel-2 K-code vocabulary logits at the final prompt position from
  each model's own output; choice/noul accuracy argmax over K; score exact
  accuracy plus RPS/MAE; confidence=max softmax over K codes; margin=top1-top2
  probability; binary noul probability from the K=2 softmax. Both frozen base
  and trained adapter scored with the same evaluation routine and chunked
  forward (no training-time dropout; `eval()`).
- Primary endpoint: paired accuracy difference `delta_acc = acc_trained -
  acc_frozen` on V, exact two-sided McNemar p-value and paired bootstrap 95%
  CI (10,000 resamples, seed 42), with per-arm Wilson 95% intervals. Report
  overall and by q_type (`choice`, `noul`, `score`).

## Hypotheses fixed before viewing outcomes

- **H1 (primary):** trained LoRA changes overall accuracy on V relative to
  frozen base; exploratory directional expectation from prior 0.6B LoRA
  motivation is `delta_acc > 0` (two-sided test; report CI; no independent
  generalization claim).
- **H2 (task types):** predeclared secondary directional expectation
  `delta_choice > 0` and `delta_noul > 0`; `delta_score` is two-sided
  exploratory (only 275 score rows in V). Report per-type paired deltas with
  bootstrap 95% CIs; no multiplicity-adjusted confirmatory claim.
- **H3 (calibration):** on choice+noul rows, trained probabilities reduce
  mean Brier score and negative log-likelihood vs frozen base; report paired
  bootstrap 95% CIs for Brier/NLL difference and 15-bin ECE per arm (ECE
  difference descriptive; confidence computed from K-code softmax).
- **H4 (abstention/selective prediction):** report selective accuracy and
  coverage at confidence thresholds 0.5/0.7/0.9, and choice+noul
  error-detection AUROC (confidence vs correctness) for base and trained with
  bootstrap CIs; testable hypothesis: trained changes selective accuracy at
  threshold 0.7 (two-sided; direction not assumed).
- **H5 (decision-boundary stability):** for noul rows report predicted-positive
  rate, fraction with p_true within 0.1 of 0.5, and fraction of those
  near-boundary rows whose predicted class flips after training; report
  choice/noul prediction flip rate and mean absolute probability shift with
  bootstrap CI. No directional claim; this is a stability diagnostic.
- **H6 (cross-domain effects):** for each q_type/source cell with >=30 rows in
  V, report paired delta with bootstrap 95% CI; separately group synthetic vs
  non-synthetic and sources with >=100 rows. Exploratory, no generalization
  claim; canonical v2 benchmark contamination is a declared limitation.
- Leak-aware limitations recorded up front: canonical v2 includes benchmark
  families in training (contaminated), so V is not clean held-out evidence;
  single seed; one epoch; exploratory chunked bf16 path; confidence
  calibration is over K code logits and is readout-specific; abstention rows
  are absent from the val plan (selective prediction is confidence-thresholded,
  not gold abstention); no formal P2 gate or threshold is altered.

## W&B/telemetry

Online W&B run (Forge base URL `https://api.forge.coreweave.com`, project
`krino`, entity `oaklight`) with pinned commit `e680172…` and independent 5 s
system telemetry (per-GPU util/mem/power/temp, CPU aggregate/per-core, load,
RAM/swap, training process CPU/RSS), local JSONL/CSV/summary retained and
persisted; no datasets/artifacts uploaded and no secrets logged.
