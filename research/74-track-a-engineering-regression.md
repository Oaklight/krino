# 74 — Bounded Track A engineering regression on canonical v2 (benchmark-contaminated)

Date: 2026-12-18. **Status:** bounded engineering regression `已完成`; W&B online
mirror and system telemetry `已验证`; one new-code blocker found and captured
(`已确认`): FSDP2 deadlocks when the frozen-reference sample shards have
unequal forward counts. The guard fix is a separate local commit
(`e6801727e5c96362fe8c286b9a93310e300589a2` on `fix/fsdp2-frozen-reference-sharding`,
tests `136 passed`, not pushed). **Engineering-only, NOT formal P2 and NOT an
independent benchmark.** Canonical v2 is explicitly labelled
**benchmark-contaminated**; no independent generalization claim is made, no
preregistration threshold or gate was changed, and the existing formal P2 gate
remains blocked. No datasets or frozen plans were modified; no push/merge.

Code under test: clean detached checkout at `0e03af0334c6b321ccff5a36d454c6ab84879c63`
(the performance/frozen-reference branch `perf/panel2-frozen-reference`, which
includes PR #413 FSDP2 and the PR #407 distributed/precision fixes). Data pins
verified by reading the exact bytes on the GPU host before launch (no data
mutation):

| artifact | sha256 | rows/notes |
|---|---|---|
| canonical v2 | `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` | active v2 selection |
| a20k train plan | `e191cd4cda93d25f8cb347902995377389decf285106813090be1b29edc1c844` | 19,392 train rows; 608 masked; 44 rows over 4,096 tokens skipped |
| eval plan | `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334` | 41,232 val rows |

S0/S1 are prefix sizes of the frozen a20k plan at world=8, batch_rows=8:
S0 = 16 steps = 1,024 global rows (the documented 16-step aborted baseline
`f52676b` length); S1 = 128 steps = 8,192 global rows. One job ran at a time;
all GPUs returned to idle after each job. Artifacts, logs, metrics, shards,
small `lora.pt` (not the multi-GB weights), and telemetry JSONL/CSV/summary
are persisted in the shared authoritative `krino-data` namespace at
`runs/engineering/track-a-v2-0e03af0-20261218/` with SHA-256 manifest
`track-a-manifest.json`; weights files remain on the training host with their
SHA-256 recorded in that manifest.

## 1. 0.6B LoRA S0 baseline comparison and S1 continuity

Command shape (both): `Qwen/Qwen3-Reranker-0.6B`, LoRA last 8 blocks rank 16
alpha 32 on `q_proj,k_proj,v_proj,o_proj`, lr `3e-5`, seed 42, epoch 1,
world 8, batch_rows 8, `max_row_tokens 4096`, `optimizer_precision fp32-master`,
`noul_gold role`, `no-stop-on-loss-rise`, `val-limit 1`, phase-profile on S0,
`save-weights` on S0. S0 used `max_steps 16` / `frozen_loss_sample 512`;
S1 used `max_steps 128` / log-every 25.

| job | UTC start-end | wall | GPUs / GPU-h | PIDs (timeout/child) | outcome |
|---|---|---:|---|---|---|
| S0 LoRA w8 16 steps | `13:34:55–13:40:10Z` | 315 s | 8 / 0.700 | `178412` / `178413` | RC0; weights.pt 1,507,533,521 B sha `20995d493aa6b33acafc147ad0d32679e6f84f26a13e55feabbcf99ba94cb641`; shard_0 sha `223181983d7025a0b214a81288049f9c9bcc723430f28d0651021232e4b8cf8d`; log sha `d68d6a7266925dedc04f176d3e1bf8deae5e99e5eba907e1e1f9df4570aef44f` |
| S1 LoRA w8 128 steps | `13:44:59–14:02:39Z` | 1060 s | 8 / 2.356 | `199997` / `199998` (ranks `200044–200051`) | RC0; lora.pt sha `13021ee53112099895b9bd86a412054d571f5604853e0c696798a8d82f29df6d`; shard_0 sha `1be558add01c62565aabac533b0dacb5b5cd8cb94fe44506446cf3ace267add3`; log sha `067b7d2f82be56da1eb8c96cd05b6ba1e8b43be42ca53663aa196d56eb2e37fc` |

S0 vs documented 16-step aborted baseline `f52676b` (same fixture, seed, world,
batch, lr):

- Step 1 loss `1.4154400154948235` and grad norm `4.314681529998779` match
  exactly; all 128 rank-step token counts (`real` and `padded`) match exactly;
  row/masked counts match (`19,392` train, `608` masked, `44` over cap).
- Steps 2–16 differ within the run-to-run bf16 band: max absolute loss diff
  `0.0370` (max relative `2.54%`), max absolute grad-norm diff `0.0188` (max
  relative `0.52%`). A same-code S0/S1 first-16 comparison differs by max
  `0.0295` loss / `0.0145` grad norm, showing the difference is not a regression
  in the new code.
- Frozen reference: old aborted print `1.6897`; new exact-row no-grad sharded
  fp64 helper gives full precision `1.6896895170211792` (512 rows; difference
  about `1.0e-5`, within the documented 0.01 acceptance); all ranks print
  `1.6897`; `frozen_reference` records
  `no_grad_per_row_exact_sharded_fp64_reduce`, `rows_this_rank=64`, no padding.
- Startup cost: old aborted baseline from process start to run creation took
  about `337 s`; new S0 startup took `96 s` (frozen loop about `13 s` plus model
  load), removing the startup blocker. S1 completed all 128 steps: rank-0 mean
  loss `1.3289112253532949`, last step `1.529790148139`, mean step elapsed
  `7.210 s`, mean rank-0 tokens/s `390.67`, `max_memory_gib 5.5627`, validation
  `1/1`, no NaN/negative loss.

## 2. DP world2 vs world1 parity (gradient normalization and frozen reference)

Both runs: same frozen plan/eval, seed 42, 2 steps, lr `3e-5`, LoRA config,
`frozen_loss_sample 16`, `val-limit 1`, `no-stop-on-loss-rise`.

| job | UTC | wall | GPUs / GPU-h | PIDs | metrics |
|---|---|---:|---|---|---|
| world2, batch_rows 8 | `14:04:56–14:07:34Z` | 158 s | 2 / 0.0878 | timeout `230414` | lora.pt sha `cafd7ca7ddf6ce42a5e8ae87238980bd4321953137422c9e751a0f6cc062579e`; shard_0 sha `32d3d2d055bbebe71b228de33e913d2b94ab6c201b6af05d99849f5bef040147` |
| world1, batch_rows 16 | `14:10:12–14:13:00Z` | 168 s | 1 / 0.0467 | timeout `246816` | lora.pt sha `ae60941d464758b7e7638e331c475f18af25a25eec96256e547eea95048903b1`; shard_0 sha `35af4c5610b8cbcc11c27df58d617c78236b30e5e80b48ec35185b7cdaefebd8` |

- Step 1 global loss is exactly `1.7777755679562688` for both (world2 mean of
  rank losses equals world1); tokens `6,117` match. Pre-clip grad norm
  `6.758182525634766` vs `6.758183479309082` (absolute `9.5e-7`).
- Frozen sample loss: world1 `1.7777755679562688`, world2 `1.777775526046753`
  (difference `4.2e-8`), confirming fp64 sharded reduction parity.
- Step 2 loss differs `0.00336` (`0.13%`), grad norm `0.0238` (`0.45%`), LoRA
  weights max absolute diff `4.95e-5` (mean `2.19e-7`, 64 keys) — consistent
  with bf16 run-to-run nondeterminism after the first update, not a divisor
  error.

## 3. Checkpoint resume (0.6B LoRA world8, weights-only)

Resumed from S0 `weights.pt` (`20995d49…`) with `--load-weights`, `--start-step
16`, `--max-steps 18`, `frozen_loss_sample 8`. UTC `14:14:18–14:17:13Z`,
wall 175 s, 8 GPUs / 0.389 GPU-h, timeout PID `251481`, RC0. Metrics include a
`resume` event, `planned_step_range [17, 18]`, `steps_run 2`, and
`weights_loaded_sha256` exactly equal to the saved weight SHA-256; losses
`2.7683352790772915` (step 17) and `0.8159726522862911` (step 18); lora.pt sha
`362471a7fcc73a37df1fce62c27c8c8a4d6434d37edc23356f18bfd23ed0a246`, shard_0
sha `872eef3ab9aa1cf2a5fb044737528a23c502d5478885ee4f070214f854cd45cd`.
Strict load and step accounting work. Optimizer state remains the documented
weights-only limitation: AdamW starts fresh, so resumed step 17/18 losses
differ from uninterrupted S1 by `-0.0227` / `-0.0065`; this is not an exact
optimizer-state resume.

## 4. FSDP2 0.6B parity and the deadlock blocker

Configuration: full-FT fp32-master FSDP2 world4 on GPUs 4–7, batch_rows 2,
lr `1e-5`, seed 42, 1 step, gradient checkpointing, `max_steps 1`,
`val-limit 1`, `no-stop-on-loss-rise`, `save-weights`. First attempt used
`--frozen-loss-sample 2`:

- **BLOCKER (new-code bug in `0e03af0`):** `14:18:41–14:23:43Z`, timeout
  PID `272576` / torchrun `272577`, ranks `273181–273184`, RC124 after timeout
  300 s. Log stops after `max_row_tokens` because the run is stuck in
  `frozen_reference_losses`: the new helper shards `rows[rank::world]`, so with
  2 rows and 4 ranks ranks 2–3 have empty shards and issue zero model forwards,
  while ranks 0–1 enter FSDP2 forward and block in its all-gather collective.
  Trigger condition: FSDP2 plus `frozen_loss_sample` not divisible by world
  (including any sample smaller than world). Default `frozen_loss_sample=512`
  with world 8 happens to divide evenly and avoids the worker deadlock, but the
  boundary is unguarded. This is a real blocker; it is recorded here and in the
  online W&B failure run `trackA-fsdp2-0p6b-0e03af0-20261218` (61 telemetry
  samples, 0 steps) and was not hidden by the retry.
- Retry with `--frozen-loss-sample 4` (divisible): UTC `14:25:30–14:26:44Z`,
  wall 74 s, 4 GPUs / 0.0822 GPU-h, timeout PID `279875`, RC0. Frozen loss
  `1.5173356533050537` vs single-GPU DP `1.5173356160521507` (diff `3.7e-8`);
  epoch mean loss `1.2177` both (FSDP2 rank-0 step log is the local rank loss
  `0.8383`; the epoch mean is global `1.2177`); grad norm `193.18446` vs
  `193.17969` (0.0025%); weights.pt fp32 `3,004,440,593` B sha
  `685d9ea7a13e23cf3465ba29debfbdadd1fba3b7e1107aaf81d3452c63845d32`; cast
  FSDP2 fp32 to bf16 matches DP bf16 for `750,993,879 / 751,085,568` elements
  (99.988%, max absolute fp32-vs-bf16 diff `4.58e-5`); shard_0 sha
  `398b23131c71bd4d9d5cf33945f218859556250bd647f4086012b6cab60976f9`, log sha
  `b3c878fd7998f8425f964b990bfcf216860e31505aa7233938a58180b64c336c`.
- DP comparator (GPU 4, world1, batch_rows 8, reserve override 1 GiB, same
  settings): `14:28:45–14:31:06Z`, 141 s, 1 GPU / 0.0392 GPU-h, PID `288458`,
  RC0; loss `1.217702830210328`, grad norm `193.1796875`; weights.pt bf16
  `1,502,269,457` B sha
  `c0a269352a5e53e5083cd2b12f0f2aa6c747e2666490d17b9c413fa66e9484ab`; shard_0
  sha `ad39718a473dca01eaf0d83c839bfd44fc6c2dff8422bc608c5d45bff2e2bdcc`, log
  sha `159fbdac2fca2935c7041331a70bd86872e889cc4d716b836c15885abed5681c`.

## 5. 4B short run (canonical v2, engineering-only)

Run after the 0.6B gates, using the safe divisible `frozen_loss_sample=8`:
4B full-FT FSDP2 world4 on GPUs 4–7, batch_rows 2, lr `1e-5`, seed 42, 1 step,
gradient checkpointing, `max_steps 1`, `val-limit 1`, `no-stop-on-loss-rise`,
`phase-profile 1`, no weight save. UTC `14:34:43–14:35:54Z`, wall 71 s,
4 GPUs / 0.0789 GPU-h, timeout PID `297433`/torchrun `297434`, ranks
`298058–298061`, RC0. Frozen loss `1.044683814048767`; epoch mean loss
`1.0446836948394775` (diff `1.2e-7`); rank-0 local step loss `1.4639`;
grad_norm `249.4363250732422`; real/padded tokens `829` (`512` choice, `317`
noul); `max_memory_gib 18.88234`/rank; phase rank 0: tokenise `0.00265 s`,
forward `1.09930 s`, backward `2.79509 s`, allreduce `0`, clip `0.16269 s`,
optimizer `0.51162 s`; validation `1/1`. shard_0 sha
`480687862351b39300f9dc30cbfca0ec44deee4b602d7570114ce4d1926c796d`, log sha
`8e3c55dcc8a4b6f757a8f4c2941667cd56b9ed7ac8f03c2d7f6d927034d4856a`. This is one
step on a contaminated-data prefix, not a convergence or benchmark result.

## 6. Online W&B mirror and system telemetry

`wandb 0.32.0` was installed into the training interpreter; existing
authorized credentials were verified without printing secrets (netrc entry for
`api.forge.coreweave.com`; viewer/entity `oaklight`). Actual API base URL:
`https://api.forge.coreweave.com` (Forge endpoint; healthz 200; dashboard URL
base `https://forge.coreweave.com/wandb`). `wandb-dry-run` passed with the
Forge base URL and S0 trace (16 steps; no network/import). No credentials or
dataset content were logged and no artifacts/datasets were uploaded.

Because S1 launched before the SDK was installed, an independent lightweight
monitor process tailed `metrics_rank0.jsonl` and sampled system telemetry every
5 s to one online W&B run per job. The monitor logged only scalar step/epoch
metrics plus sanitized run metadata, pinned commit `0e03af03…`, canonical-v2
benchmark-contaminated engineering-only labels, and system resource telemetry:
per-GPU util.gpu/util.memory %, memory used/total MiB/%, power W, temp C;
GPU mean/max; node CPU aggregate (delta from `/proc/stat`), per-core max/mean,
load1/5/15, RAM used/available/total GiB/%, swap, training-process CPU%/RSS
count. Every run also kept local `system_telemetry.jsonl`,
`system_telemetry.csv`, and `system_telemetry_summary.json` (p50/p95/mean/max).
S1 run telemetry summary (66 samples): GPU mean util p50 41.1 / p95 88.7 /
max 95.3%, GPU max util p50 100%, GPU mean power p50 105.0 W / p95 109.9 W /
max 113.5 W, max temp 56 C, CPU aggregate p50 2.18% (per-core max p50 89.8%),
RAM used p50 5.04%, training process CPU p50 798.6% (8 ranks), process RSS p50
55.1 GiB / max 55.9 GiB. All online runs finished cleanly:

| run ID | URL (base `https://forge.coreweave.com/wandb/oaklight/krino/runs/`) | train steps / telemetry samples |
|---|---|---:|
| `trackA-s1-lora-0e03af0-20261218` | `/trackA-s1-lora-0e03af0-20261218` | 128 / 66 |
| `trackA-dp-w2-0e03af0-20261218` | `/trackA-dp-w2-0e03af0-20261218` | 2 / 24 |
| `trackA-dp-w1-0e03af0-20261218` | `/trackA-dp-w1-0e03af0-20261218` | 2 / 33 |
| `trackA-resume-lora-0e03af0-20261218` | `/trackA-resume-lora-0e03af0-20261218` | 2 (steps 17–18) / 34 |
| `trackA-fsdp2-0p6b-0e03af0-20261218` | `/trackA-fsdp2-0p6b-0e03af0-20261218` | 0 (deadlock failure) / 61 |
| `trackA-fsdp2-0p6b-s4-0e03af0-20261218` | `/trackA-fsdp2-0p6b-s4-0e03af0-20261218` | 1 / 15 |
| `trackA-dp-fullft-0p6b-0e03af0-20261218` | `/trackA-dp-fullft-0p6b-0e03af0-20261218` | 1 / 28 |
| `trackA-4b-fsdp2-s8-0e03af0-20261218` | `/trackA-4b-fsdp2-s8-0e03af0-20261218` | 1 / 14 |

Remote API verification of all 8 runs confirmed `state=finished`, URLs,
`summary/sample_count`, `summary/steps_seen`, and `summary/last_train_step`;
S1 had 196 history rows and last train step 128.

## 7. Guarded regression fix (separate local commit, not pushed)

Local branch `fix/fsdp2-frozen-reference-sharding` at
`e6801727e5c96362fe8c286b9a93310e300589a2` (based on `0e03af0`; measurements
above remain at `0e03af0` unchanged):

- `frozen_reference_losses(..., equal_forwards=False)` adds an opt-in guard.
  When true and `world > 1`, every rank issues `max(len(local_rows),
  ceil(len(rows)/world))` forwards; ranks with empty or short shards issue an
  ignored dummy forward on `rows[0]` so FSDP2's all-gather collective count is
  equal. Dummy logits/losses never enter the fp64 sums or type counts.
  Non-FSDP2 callers keep the old no-forward empty-shard behavior.
- `train_panel2_lora.py` passes `equal_forwards=bool(args.fsdp2)` and records
  `frozen_reference.equal_rank_forwards` in the payload.
- Regression test
  `test_frozen_reference_equal_forwards_pads_dummy_on_short_or_empty_shard`
  covers an empty rank (1 row, world2: 1 dummy forward, zero counts), default
  behavior without the flag (0 forwards), and an uneven shard (3 rows, world2:
  short rank runs 2 forwards but counts 1 real row). The fake FSDP2 main test
  also asserts `equal_rank_forwards is True`.
- Host CPU/CUDA-hidden tests on the fix worktree:
  `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_panel2_lora_rows.py
  tests/test_matched_rerun.py -q` -> `136 passed, 16 warnings in 26.84s`;
  `py_compile` passed. No push, no merge, no prereg change.

## Status

Track A 0.6B S0/S1, DP world1/world2, resume, FSDP2 0.6B parity (with guarded
sample length), 4B one-step short run, online W&B/trace/telemetry, and artifact
persistence: `已完成` / `已验证` for the measured scopes above. FSDP2 plus
unequal frozen-reference shards: `阻塞` at `0e03af0`; guarded fix/tests local
`已完成` (`未推送`). Formal P2: `未开始`, remains blocked; canonical v2
benchmark-contaminated label retained; no independent generalization claim.
