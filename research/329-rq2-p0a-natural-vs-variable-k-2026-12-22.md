# 329: RQ2 P0-A natural-K vs variable-K curriculum pilot

Status: **EXPLORATORY** (`--smoke`, V3-generator manifest
`leakage_gate=UNVERIFIED`), not formal evidence and not a gate waiver.
GPU scope: GPU0-1 only. No V2 row is used; no calibration fitting, issue
triage or RQ3 work is part of this note.

## 1. Question and design

P0-A (`paper/next-phase-experiments.md`) asks for natural-K training versus a
variable-K curriculum on Choice with the same base item IDs and matched
compute/exposure. This pilot covers Marker and Panel-2, seed 42, 263 train
rows; the protected test split has 139 rows and the deterministic val split
46 rows. Evaluation is K=32 and K=256 on:

- `val` (46 rows) with random distractors;
- a separate diagnostic `test` split (139 rows, first 100) with random and
  lexically hard distractors.

The two evaluation splits are disjoint from train and from each other by
`position_bias_data.split_rows` (cluster-aware). The distractor pool is the
263 **train rows only** (605 distinct texts), supplied with the new
`--pool-file` option, so validation/test candidate texts cannot leak into
training distractors. Every probe run has a 24-order battery (canonical,
reverse, 4 rotations, 8 balanced, 10 seeded random), 100-item max, per-item
logs and EXPLORATORY metadata. K=32/256 cells are all nonempty.

Two methodological defects in the first pilot were corrected before this
comparison:

1. The original `marker_fixed32` and `panel2_mixedK32_256` were **not
   natural-K** (natural K is 4 for every row). They remain archived as
   supplementary fixed/mixed-K conditions and are not presented as natural-K.
2. The old train-time sanity evaluation built distractors only from the 46
   val rows, so K=256 reported `n=0`. The new `evaluate(..., pool_rows=train)`
   path uses the training pool; its result is a nonempty sanity check only.
   The reported K=32/256 metrics come from separate probe runs with held-apart
   rows and train-only distractors, not from this quick sanity.

## 2. Conditions and token/compute exposure

All conditions use the same 263-row train pool, seed 42, LoRA rank 16/alpha
32/last 8 blocks, 2 display orders per sampled item, and `--smoke`. Exact
exposure is reconstructed from the plan and tokenizer; `plan_sha256` matches
every `result.json`, and 254 distinct base IDs are sampled in each condition.

| arm | condition | K schedule | steps | forward sequences | forward tokens |
|---|---|---|---:|---:|---:|
| marker | fixed32 | 32 | 200 | 1,600 | 1,785,260 |
| marker | varK | 8,16,32,64,128,256 | 200 | 1,600 | 3,674,490 |
| marker | natural4 | 4 | 200 | 1,600 | 775,278 |
| panel2 | mixedK32_256 | 32,256 | 200 | 1,600 | 2,382,374 |
| panel2 | varK | 8,16,32,64,128,256 | 200 | 1,600 | 1,649,518 |
| panel2 | natural4 | 4 | 200 | 1,600 | 682,478 |

Thus fixed/mixed-K are not the natural baseline, and equal step counts do not
mean equal exposure: natural4 sees 3.2-4.7x fewer tokens than varK. A bounded
follow-up extends natural-K to the varK token budget:

- marker natural4-long: 948 steps (3,639,922 tokens, ratio 0.991 to marker varK);
- panel2 natural4-long: 483 steps (1,641,356 tokens, ratio 0.995 to panel2 varK).

These are separate conditions, not replacements for the 200-step runs.
`exposure.json` records steps, sequences, token counts per K, hard/random
distractor counts (392 hard/408 random per condition), wall seconds and plan
hashes. Adapter checkpoints (5.1 MB each) are host-only; SHA256 is recorded in
the artifact manifest. Full per-item probe logs are host-only; SHA256 and
row counts are in `metrics/cells.json`.

## 3. Results (200-step conditions)

### 3.1 Held-apart diagnostic test, random distractors

| arm | condition | K | accuracy | top1_flip | item slot-TV | n |
|---|---|---:|---:|---:|---:|---:|
| marker | fixed32 | 32 | 0.303 | 0.600 | 0.474 | 100 |
| marker | varK | 32 | 0.303 | 0.614 | 0.473 | 100 |
| marker | natural4 | 32 | 0.104 | 0.917 | 0.588 | 100 |
| marker | fixed32 | 256 | 0.283 | 0.619 | 0.912 | 100 |
| marker | varK | 256 | 0.280 | 0.602 | 0.911 | 100 |
| marker | natural4 | 256 | 0.069 | 0.954 | 0.915 | 100 |
| panel2 | mixedK32_256 | 32 | 0.278 | 0.636 | 0.505 | 100 |
| panel2 | varK | 32 | 0.278 | 0.639 | 0.503 | 100 |
| panel2 | natural4 | 32 | 0.115 | 0.933 | 0.801 | 100 |
| panel2 | mixedK32_256 | 256 | 0.090 | 0.950 | 0.931 | 100 |
| panel2 | varK | 256 | 0.081 | 0.961 | 0.937 | 100 |
| panel2 | natural4 | 256 | 0.065 | 0.989 | 0.976 | 100 |

Paired item bootstrap (2,000 resamples) on the same 100 diagnostic rows:

- Marker varK minus natural4: accuracy +0.199 [0.167, 0.233] at K32 and
  +0.211 [0.172, 0.252] at K256; flip -0.303 [-0.327,-0.280] and
  -0.352 [-0.375,-0.327]; slot TV -0.114 and -0.003.
- Panel2 varK minus natural4: accuracy +0.162 [0.125, 0.203] at K32 and
  +0.016 [0.001, 0.032] at K256; flip -0.294 [-0.330,-0.260] and
  -0.028 [-0.039,-0.019]; slot TV -0.298 and -0.039.
- Marker fixed32 minus varK: accuracy 0.000 [-0.026, 0.026] at K32 and
  +0.002 [-0.028, 0.032] at K256; the two schedules are statistically
  indistinguishable on this split. The same holds for Panel-2 mixed vs varK
  (accuracy delta 0.001 [-0.015, 0.016] at K32 and 0.010 [0.000, 0.020]
  at K256).

### 3.2 Hard-distractor diagnostic

On the same 100 rows with hard distractors, marker varK reaches 0.285/0.302
accuracy at K32/256 versus natural4 0.084/0.034; panel2 varK reaches
0.280/0.102 versus natural4 0.094/0.055. The hard split preserves the
varK advantage; this is a train-side-only hard-distractor evaluation
(`build_hard_item` samples from the train pool).

### 3.3 Token-matched natural-long follow-up

| arm | condition | K | accuracy | top1_flip | item slot-TV |
|---|---|---:|---:|---:|---:|
| marker | natural4-long | 32 | 0.114 | 0.719 | 0.485 |
| marker | natural4-long | 256 | 0.010 | 0.696 | 0.911 |
| panel2 | natural4-long | 32 | 0.116 | 0.943 | 0.814 |
| panel2 | natural4-long | 256 | 0.066 | 0.991 | 0.981 |

At approximately equal token exposure, the paired contrasts on the same 100
diagnostic rows are:

- **Marker varK minus natural4-long**: accuracy +0.188 [0.141, 0.240] at K32
  and +0.271 [0.229, 0.315] at K256; flip -0.105 [-0.144,-0.066] and
  -0.094 [-0.127,-0.060]. Variable-K is better on both metrics at both K,
  and the K256 gap is larger than in the 200-step comparison. Natural-long
  is not a stable rescue: K256 accuracy collapses to 0.010 while flip
  improves to 0.696 (a low-confidence/attractor regime, not accuracy).
- **Panel-2 varK minus natural4-long**: accuracy +0.162 [0.119, 0.205] at
  K32, but +0.015 [-0.002, 0.033] at K256; flip -0.304 [-0.339,-0.269]
  and -0.030 [-0.041,-0.021]. The K256 accuracy advantage is **not
  separable from zero** after exposure matching, though flip remains lower.
  Panel-2 natural-long reproduces natural4 closely (accuracy deltas -0.001
  at both K), so the low-K gap is a curriculum effect, not a step-count
  artifact.

Decision: the varK mechanism is not reducible to token count for Marker and
for Panel-2 at K32; only the Panel-2 K256 accuracy effect washes out. The
next bounded trial is a fresh-seed (43) replication of varK versus
token-matched natural-long for both arms, with no additional K schedules.
Stop if the Marker effect or the Panel-2 K32 effect does not replicate.

### 3.4 Interpretation and bound

Fixed32/mixed are not distinguishable from varK at 200 steps, so a K32-only
curriculum is not required to obtain the gain. This does **not** justify a
larger sweep of adjacent K schedules. Natural-K alone is weak at the
evaluation K values; the natural-long control shows that simply adding
same-K steps does not repair Marker K256 accuracy. All results remain
EXPLORATORY with 100 diagnostic rows and one training seed (42) until the
fresh-seed replication is complete.

## 4. Artifacts

- `results/p0a_curriculum_pilot/metrics/{cells,paired,manifest}.json`,
  `per_item_metrics.jsonl`: 48 cells (8 conditions x 3 eval sets x 2 K),
  72 paired contrasts, 2,000-resample CIs, derived item metrics.
- `exposure.json`: exact tokenizer-level forward exposure and plan hashes.
- `splits/*.jsonl`: deterministic train/val/test row files with sha256
  (train 263, val 46, test 139) and disjointness; distractor pool is train
  only (605 texts).
- `*/result.json`, `train_log.jsonl`, `eval_*/gate.json`: sanitized training
  and eval records; full per-item logs and adapter checkpoints remain
  host-only with sha256. `sanitize_evidence.py` removes operator paths;
  `tests/test_no_home_paths.py` guards the committed results.
- Scripts: `position_bias_train.py --ks natural`, probe `--pool-file`,
  `p0a_metrics.py`, `p0a_token_accounting.py`, `p0a_eval_worker.sh`,
  `sanitize_evidence.py`; tests `test_p0a_metrics.py`,
  `test_position_bias_train.py`, `test_position_bias_probe_per_item.py`
  (31 passed) plus repo hygiene tests.
- Code commit for the new runs: `1d85dc7` (natural-K and pool-file fixes);
  evidence commit: this branch. Verification caveat: the training wrappers
  recorded `DONE` but did not persist per-process exit codes. Successful
  completion is established by the final-step result JSONs (947/482 for the
  long runs, 199 for the 200-step runs), adapters, and downstream probe
  processes that loaded those adapters and exited `rc=0`; a missing shell rc
  is not reported as a measured rc=0.

## 5. Fresh-seed replication (seed 43)

The bounded replication used the same code, rows, K schedules and evaluation
protocol on seed 43. Steps were set from seed-43 tokenizer accounting: marker
natural4-long 974 steps = 3,716,394 tokens (varK 3,649,114; ratio 1.018);
panel2 natural4-long 495 steps = 1,647,614 tokens (varK 1,624,142; ratio
1.014). `p0a_seed43/ledger_gpu{0,1}.tsv` records all four training exits
`rc=0` and their PIDs. All 24 primary eval cells completed `rc=0` with
nonempty val (46) and diagnostic test (100) rows.

| arm | K | varK acc/flip | natural-long acc/flip | paired varK - natural-long |
|---|---:|---|---|---|
| marker | 32 | 0.282/0.619 | 0.102/0.754 | acc +0.180 [0.137,0.225]; flip -0.135 [-0.169,-0.100] |
| marker | 256 | 0.276/0.610 | 0.015/0.790 | acc +0.261 [0.220,0.305]; flip -0.180 [-0.216,-0.142] |
| panel2 | 32 | 0.282/0.621 | 0.110/0.941 | acc +0.172 [0.133,0.215]; flip -0.319 [-0.356,-0.285] |
| panel2 | 256 | 0.093/0.958 | 0.069/0.992 | acc +0.023 [0.006,0.042]; flip -0.034 [-0.043,-0.026] |

The marker gains replicate in both K with larger flip reductions than seed
42. Panel-2 K32 replicates strongly. The Panel-2 K256 accuracy delta changes
from 0.015 [-0.002,0.033] (seed 42, includes zero) to 0.023 [0.006,0.042]
(seed 43, excludes zero); the pooled effect remains small (about 2 pp) and
the flip reduction is consistent (0.028-0.034). This is not a strong K256
accuracy claim, but it is no longer a pure exposure artifact.

### 5.1 Fresh diagnostic rows

The first 100 protected test rows were used for the primary evaluation above.
To avoid reusing them for the confirmation, the 39 remaining test rows are a
separate diagnostic tail that was never scored in P0-A. The same four
varK/natural-long conditions (both seeds) are evaluated on `test_tail39`
with random and hard distractors from the train pool. All 16 tail cells
completed `rc=0` with 39 items and 24 orders per K.

Tail random-distractor accuracy/flip:

| arm | seed | K | varK | natural-long | paired varK - natural-long |
|---|---:|---:|---|---|---|
| marker | 42 | 32 | 0.356/0.594 | 0.144/0.734 | acc +0.212 [0.121,0.294]; flip -0.140 [-0.202,-0.078] |
| marker | 42 | 256 | 0.379/0.568 | 0.038/0.745 | acc +0.341 [0.266,0.424]; flip -0.177 [-0.241,-0.113] |
| marker | 43 | 32 | 0.362/0.604 | 0.190/0.716 | acc +0.172 [0.079,0.263]; flip -0.112 [-0.169,-0.048] |
| marker | 43 | 256 | 0.364/0.582 | 0.059/0.800 | acc +0.306 [0.249,0.370]; flip -0.218 [-0.274,-0.161] |
| panel2 | 42 | 32 | 0.342/0.622 | 0.114/0.950 | acc +0.228 [0.161,0.304]; flip -0.328 [-0.388,-0.275] |
| panel2 | 42 | 256 | 0.100/0.963 | 0.068/0.991 | acc +0.032 [0.007,0.064]; flip -0.028 [-0.046,-0.015] |
| panel2 | 43 | 32 | 0.353/0.623 | 0.112/0.950 | acc +0.240 [0.174,0.308]; flip -0.328 [-0.377,-0.282] |
| panel2 | 43 | 256 | 0.111/0.959 | 0.064/0.992 | acc +0.047 [0.020,0.078]; flip -0.033 [-0.048,-0.019] |

The fresh tail confirms both arms at K32 and Marker at K256 on rows not used
for the primary evaluation. Panel-2 K256 remains a small but now
reproducible accuracy gain (3.2 and 4.7 pp on the tail; both CIs exclude 0),
with a consistent flip reduction.

## 6. Decision

The registered fresh-seed replication and the fresh 39-row diagnostic tail
are `已完成` (all training/probe jobs `rc=0`; 24 primary cells plus 16 tail
cells). No further K schedules are warranted. The bounded next trial is a
single pooled held-out evaluation of the varK mechanism on a fresh
independent V3-only batch after its licence/admission status is resolved;
the pilot itself does not justify that admission and does not waive the
leakage gate. No new architecture or blind sweep is launched.
