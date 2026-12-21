# 315 — Qwen3-0.6B-Base zero-shot JevBench baseline, two readouts — 2026-12-18

**Status:** `已完成`, `已验证`. **Issues:** none. **PRs:** none (local commit only, not pushed).

This note settles the zero-shot JevBench-public (231-item) baseline for
`Qwen/Qwen3-0.6B-Base`, scored with no training and no Krino head, under two
independent zero-shot readouts: option-text continuation and per-option
judgement. Neither readout separates from the other on this checkpoint
(49–55 discordant of 231, exact McNemar p = 0.6241); both are well below the
chance-corrected 50-point internal gate and far below the reranker-scale
62–65 band recorded for 4B checkpoints in `research/35`.

## Result

| readout | overall | easy | hard | original | noul | choice | score |
|---|---:|---:|---:|---:|---:|---:|---:|
| judgement (`log P(" yes")`, independent per option) | 102/231 = 44.16% | 34/48 | 41/111 | 27/72 | 38/74 | 59/139 | 5/18 |
| continuation (option text as continuation of state+question) | 108/231 = 46.75% | 35/48 | 42/111 | 31/72 | 43/74 | 55/139 | 10/18 |

Chance on this set is 0.318 overall (`research/35`). Both readouts clear
chance but neither clears the 50-point internal Intelligence floor, and both
are well short of the 62–65% band that post-trained and reranker checkpoints
reach at 4B.

**The judgement readout ranks each option on `log P(" yes")` alone, not on the
yes/no margin** `log P(" yes") - log P(" no")`. `research/35` (#310) found the
margin changes 18.2% of predictions on a different checkpoint without
improving accuracy, so the margin stays out of the ranking rule here; `logp_no`
is recorded per option in the artifact but does not enter `predicted_idx`.

Paired per-item comparison (McNemar, 231 shared items, same frozen data/model
revision for both runs):

| | continuation correct | continuation wrong |
|---|---:|---:|
| **judgement correct** | 53 | 49 |
| **judgement wrong** | 55 | 74 |

Discordant 49–55, exact two-sided McNemar p = 0.6241 — not separable at this
n. By tier, judgement and continuation are within 1-5 items of each other in
every tier (easy 11 vs 12 wins, hard 24 vs 25, original 14 vs 18); by type,
continuation leads on `score` (7 vs 2 wins) and `choice` is close (30 vs 34),
`noul` favors continuation by a smaller margin (18 vs 13).

## Method

- Checkpoint: `Qwen/Qwen3-0.6B-Base`, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`.
- No training, no Krino head, no generation. Scoring only, `torch.inference_mode`,
  `bfloat16`, single GPU.
- Continuation readout: `model/scripts/eval_jevbench_logit.py`, mean-normalised
  log-prob of the option text as a continuation of `state`+`question`. Same
  instrument as the base-model continuation rows in `research/34`/`research/35`.
- Judgement readout: `model/scripts/eval_jevbench_judgement.py`, one forward
  pass per option of `State: {state}\nQuestion: {instructions}\nOption:
  {option}\nDoes this option correctly answer the question? Answer:`, ranked on
  `log P(" yes")` at the final position; `log P(" no")` recorded but not ranked
  (#310, reiterated above because this is the first run of this script on a
  checkpoint this small, where the base-model "yes-sayer" collapse documented
  in `research/35` is a live risk — see Limits).
- Accuracy rule and tier/type aggregation: `model/evaluation/jevbench.py`, the
  same rule every other row in `research/13`/`research/34`/`research/35` uses.
- Code commit: `5673004d245a2de70121f5d57ffcae480e3c0a28` (`main`, clean,
  matches `origin/main`). Run from a clean `git archive` of that commit on the
  GPU training host, with `--code-commit` passed explicitly since the archive
  has no `.git` (same pattern as `research/70` §5).
- Bounded smoke (5 items) run and inspected for both readouts before either
  full 231-item run; both smokes exited 0 with `failed: 0` and plausible
  per-item records before the full runs were launched.
- GPU: one H100 NVL, confirmed idle (`0 MiB`/`0%`) on the training host
  immediately before each load; confirmed idle again after the process exited.
  No persistent server, no other job observed on the device during either run.
- Full provenance (`_provenance` in each artifact): model id, resolved
  revision, dtype, device, code commit, exact prompt template(s), Python/torch/
  transformers versions, UTC timestamp, command line.

## Artifacts

- `model/experiments/jevbench_judgement_qwen3_0p6b_base.json` — sha256
  `68756973e2058c1a701d5f63a78761fed14cf2c58d23476e0791d8ced5a73a48`
- `model/experiments/jevbench_continuation_qwen3_0p6b_base.json` — sha256
  `b17e73dd79e4d55be7fffc3f4161972a6134ba5dd1eb537bebb5c7a09205e009`

The training-host files had sha256 `8aedfe3d399c3f7490c0b14a6b821e6220a016d033a222caa824092a2d605873`
(judgement) and `a327134a538cceeb91e740e918c5933bd21a77b036d8bbbd2c6c51df30802aad`
(continuation). The committed copies were rewritten by
`scripts/redact_provenance.py` (`snapshot_path` home root -> `<host>`) and
`--check` passes; no other field changed. The hashes above are the committed
copies.

## Limits

- One run per readout; no seed variation (these scripts are deterministic
  scoring passes, no sampling).
- `research/35` records that base checkpoints can collapse to "yes" under the
  judgement prompt and score at exactly chance despite a plausible-looking
  number (`Qwen3-4B-Base` 86.5% at index 0 on noul items, scoring 37/74 — chance
  on that subset). This run's noul-type judgement accuracy (38/74 = 51.4%) is
  reported without a per-index breakdown here; a follow-up should check the
  `predicted_idx` distribution on the 74 noul rows before citing this number as
  evidence the checkpoint "understands" noul items rather than defaulting to
  one answer.
- 231 predictions over 195 distinct questions (`research/35`); the `original`
  tier's `adequacy` subtask is chance-level by construction in most checkpoints
  measured so far and was not re-examined for this one.
- Not pushed or merged; local commit only, on the pre-existing worktree branch.
