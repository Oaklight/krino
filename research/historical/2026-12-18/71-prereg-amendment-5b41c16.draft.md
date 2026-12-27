# Draft preregistration amendment for the matched 0.6B LoRA rerun — perf fix `5b41c16`

Status: **local draft only; not committed, not pushed, not applied; no full rerun launched.**
Reviewed base: `main` at `5673004d245a2de70121f5d57ffcae480e3c0a28`; code commit under review:
`5b41c167910bfeabf0ef63d35f9d1bd9adc0e7db` (`perf/panel2-frozen-reference`, `krino-wt-71`).
Evidence: `research/71-panel2-frozen-reference-performance-fix.md`, host artifacts
`gpu-run-cache:krino-p2-perfdiag/bench_w{1,2,4,8}_r*.json` (15 rank files; source sha256 of the
host checkout equals commit `5b41c16`), `gpu-run-cache:krino-p2-full/lora_lr3e-5_seed42.aborted.*`,
and independent read-only dry-run on the GPU host (no GPU work).

## 1. Independent verification performed

- Tests: `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_panel2_lora_rows.py
  tests/test_matched_rerun.py -q` on the exact `5b41c16` source -> **132 passed** (26.65s).
- Frozen reference sampling is mathematically unchanged: global first `frozen_loss_sample`
  (512) train rows in plan order; row-id sha256 and row count unchanged; only
  implementation changed (no_grad, per-rank shard `rows[rank::world]`, fp64
  sum/count + per-type block all-reduce, power-of-two batch width).
- Benchmark JSON reproducibility: all 15 rank files present for world 1/2/4/8;
  19,392-row token count serial vs batched mismatch = 0; table in `research/71` matches
  `summarize_bench.py`; `bench_w4_r0` and `bench_w8_r0` serial step-1 losses reproduce
  the stage-1 smoke / aborted-baseline values exactly (1.145343 at world 4; 1.4154400155
  at world 8), so the benchmark fixture is the registered plan and first batch.
- **Benchmark caveat (actionable):** the benchmark's `chunked_step` puts all 8 rows of a
  rank batch into one padded power-of-two forward. The draft's recommended flags
  `--chunk-tokens 4096` do NOT reproduce that for the full plan: on a rank-0 dry run of
  all 303 steps, budget 4096 gives 481 forwards (avg 1.59/step; 218 steps 1 forward,
  35 two, 9 three, 39 four, 2 five; 28 single-row chunks; padded/real token ratio 2.38).
  Budget **32768** (= 8 x `max_row_tokens` 4096) with `--chunk-rows 8 --chunk-ratio 1.0`
  gives exactly 303 forwards (1 per step, max 8 rows, 0 single-row chunks; padded/real
  ratio 2.74). Therefore the amendment recommends `--chunk-tokens 32768` if the goal is
  the benchmarked one-forward-per-step path; either budget still needs a real trainer
  CLI 2-step check because the benchmark is helper-level, uses lr=0 (weights unchanged),
  and covers only 2 batches.
- **Real-bf16 drift (must be in the tolerance record):** chunked vs serial training on
  `Qwen3-Reranker-0.6B` bf16, same batch/seed, across all 15 rank/step JSONs: per-step
  loss relative difference ranges -3.39% (world=4 step 1 rank0: 1.145343 -> 1.106478)
  to **+4.81%** (world=4 step 1 rank1: 2.666004 -> 2.794282); grad-norm ranges
  -1.11% (world=1 step 1) to +2.57% (world=2 step 2); token counts equal in every case.
  The tiny fp32 gradient tolerance `atol=1e-6, rtol=1e-4` does not bound this bf16
  attention-tiling effect. Because measured max 4.81% leaves only 0.19 pp under a 5%
  bound, recommend acceptance `<= 6%` relative (measured max + margin) for bounded
  parity; abort on any reading >6%, token-count mismatch, or non-finite value.

## 2. Recommended amendment (Option A): adopt new frozen reference + chunked training flags

### 2.1 Frozen-reference convention (code default in `5b41c16`; same code for every arm)

- Implementation: `no_grad_batched_sharded_fp64_reduce`, power-of-two padded widths,
  `batch_rows = training.batch_rows`; payload field `frozen_reference` must be present.
- Measured values on the base snapshot:
  - full 512-row mean new = 1.698469 across world 1/2/4/8 (rank prints agree to 4 decimals);
  - aborted baseline old serial print = 1.6897 (world 8) -> difference +0.00877 (+0.52%);
  - 16-row comparison: old 1.777776 vs new 1.782835 (world 1-4; +0.00506), world 8
    +0.003844 (rank sharding/batch composition).
- Acceptance tolerance: `abs(new - old) <= 0.01` on the 512-row mean; per-rank printed
  values agree to 4 decimals; per-row unpadded width is bit-identical; padded bf16
  attention tiling may shift individual code logits up to ~0.125.
- Baseline comparability: the registered rerun uses the new code for all trained arms;
  never mix old `1.6897` and new `1.6985` references across arms or against stage-1
  payloads. The aborted baseline (`f52676b`, stopped at step 16) remains abort evidence
  only. The frozen eval baseline (`--eval-only`) does not compute the frozen-reference
  loop and is unaffected. The stop rule uses the new reference consistently; any epoch
  mean within +/-0.01 of the frozen reference is reported as boundary-sensitive with the
  raw values and stop decision, not treated as a clean pass/fail.
- Alternative Option B (restore old serial reference) requires new code and ~5 min
  startup per launch; not recommended.

### 2.2 Training batching flags (explicit in spec + planner; identical for all trained arms)

Recommended spec additions under `training`:

```json
"chunk_rows": 8,
"chunk_tokens": 32768,
"chunk_ratio": 1.0,
"chunk_pad_power_of_two": true
```

Planner (`model/scripts/matched_rerun.py`) emits for every trained arm/seed:
`--chunk-rows 8 --chunk-tokens 32768 --chunk-ratio 1.0 --chunk-pad-power-of-two`.
Keep `world=8`, `batch_rows=8`, `steps=303`, `max_row_tokens=4096`, optimizer/loss/eval
pins unchanged; update spec validation, planner common-key signature, and tests.
(If owner prefers budget 4096, use that value instead, but record that it yields ~1.59
forwards/step and does not match the one-forward benchmark.)

### 2.3 Acceptance tolerances before any full arm

1. Unit/compile: 132 torch tests + py_compile on changed modules; tiny fp32 frozen
   parity rel/abs 1e-5, multi-rank gloo same block, empty-shard case, tiny fp32 chunked
   gradient atol 1e-6 / rtol 1e-4.
2. Real-bf16 bounded parity: serial vs chunked on the same fixed batches: token counts
   exactly equal; per-step loss relative difference <= 6% (measured max 4.81%);
   grad-norm relative difference <= 6% (measured max 2.57%); finite losses/grads.
3. Actual trainer-CLI validation before full launch: from a clean pinned checkout at the
   merged commit, run 2 steps at world=8 on an idle host with the exact amended flags;
   payload records `chunk_rows=8`, `chunk_tokens=32768`, `chunk_ratio=1.0`,
   `chunk_pad_power_of_two=true`, `forwards_per_step=1`, padded-token counts, loss/grad
   norm, peak memory, UTC/wall/GPU-hours; stop if flags are absent, forwards != 1,
   non-finite, or loss-rise stop fires. Benchmark projections (0.79-1.79 s/step,
   padded ratio 2.74) do not replace this check.
4. Caps/stop rules unchanged: per-training launch 8.0 GPU-h / 60 min wall (evaluation
   separately 1.0 GPU-h / 60 min), initial 55.0 GPU-h, worst case 82.0 GPU-h, 1
   concurrent job; hard stop on non-finite/loss rise; one GPU job at a time.
5. Provenance: clean pinned git checkout (not an archive) so `git.commit` is resolved;
   record commit SHA, plan/eval hashes, freeze manifest SHA, argv/flags, data digest,
   frozen_reference metadata, checkpoint/eval hashes, UTC start/end.

## 3. Actionable review findings for `5b41c16`

1. Fix the recommended flags: `--chunk-tokens 4096` does not reproduce the benchmarked
   one-forward path (481 vs 303 forwards over 303 steps on rank 0); use 32768 or record
   the lower budget and benchmark it. Add this to `research/71`.
2. Add the real-bf16 serial-vs-chunked loss/grad drift numbers and acceptance tolerance
   to `research/71`; the note now records ranges (-3.39% to +4.81% loss, -1.11% to
   +2.57% grad norm) and proposes <=5%; a 5% bound leaves only 0.19 pp margin against
   the measured +4.81%, so recommend <=6% relative for the bounded parity check.
3. Run an end-to-end trainer-CLI 2-step world=8 bounded check with the final flags;
   current benchmark is helper-level, lr=0, first two batches only, no optimizer state
   or checkpoint trajectory, and chunk row order differs (chunk_by_length sorts rows).
4. Keep the amendment as a separate commit/PR after owner choice; do not launch the
   registered arm until config/planner tests + CI merge and the idle-host CLI check passes.
5. Minor: tests cover the default ce/onehot score path; add a score-row alternative-loss
   case if non-default score flags are ever considered. `frozen_reference_losses`
   requires initialized torch.distributed for world>1 (trainer path satisfies it).

## 4. Old audit branches and canonical mirror evidence (checked against main 5673004)

- `research/59-decision-model-landscape-2026-12` (7209572) vs main
  `research/64-decision-model-landscape-2026-12.md`: identical except two cross-reference
  index/range lines (`56` -> `67-ci`); content integrated and renumbered.
- `research/60-multigpu-training-plan` (7a12a55) vs main `research/65-...`: only title
  number (`# 60` vs `# 65`) differs; content integrated.
- `research/61-lora-retrospective-audit` (fff8b45) vs main `research/61-...`: only the
  note-filename/renumbering paragraph differs; integrated.
- `docs/dataset-coverage-audit-2026-12-17` (24918c8): pre-reconcile 54/55/56 versions;
  main has newer reconciled `54`, `55`, `67-coverage-gaps.*` (old `56-coverage-gaps.*`
  renamed to `67`; files differ from the old branch because of the later reconciliation).
  No unique unintegrated files remain except the old-numbered names, superseded.
- `data/storage-audit-reconcile` (4fca27c): rebased into `51ebfe8`, `312c90c`, `bdb5c84`,
  merged via PR #408; branch is archival only. All old branches/worktrees are retained
  or removed safely as recorded; no force push.
- Canonical mirror evidence: `data/canonical_freeze_manifest.json` sha256
  `443dc533a21a443c66917d5662f4a7422c2ba1e5b0437f4829b13862a1d06342` matches spec pin;
  `model/experiments/canonical/heldout_6400.json` sha256
  `aeb3c43b6a36ef50c58004b84493782e637fb244c7504e4f22ca037901391221` matches
  `research/66-storage-verification.json`; migration map sha256 `e479f83a...` matches;
  verification records 309 primary/mirror files, deep verify 0 errors both, 273/273 lock
  entries after correction, 39 derived entries, 7 outside-lock preserved; pending gates
  remain HF metadata HTTP 403 and GPU ml_lab mount (no data deletion).
