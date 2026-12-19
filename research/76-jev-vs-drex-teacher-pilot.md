# 76 — Saved Jev scores vs self-hosted Drex v2.0: bounded teacher pilot — 2026-12-18

> **Correction (2026-12-19, see note 77):** every "Drex" result here is the self-hosted **free** deployment (gateway alias `drex-v2.0-free`, which reports its own id as `drex-v2.0`). The commercial model (alias `drex-v2.0`, reports `drex-max-v2`) was not queried. The pilot's conclusions apply to free Drex v2.0 Q4_K_M only.

**Status:** `已完成` for the pilot run (240 rows, 340 requests, 0 errors) and the
comparison. `已验证`: offline tests (`tests/test_drex_pilot.py`, 9 pass); live smoke
(20 rows, 27 requests, 0 errors) before the full run. The conclusion is `未确认`
for any claim beyond n=240: the pilot is small and CIs are wide.

Artifacts: `results/teacher_pilot/` (`summary.json`, `run_metadata.json`,
`sample_manifest.json`, `drex_responses.jsonl`). Code:
`probing/scripts/drex_pilot.py`. No formal P2 plan, pinned plan or corpus file was
changed. No Jev request was made.

## 1. Endpoint facts (observed, not assumed)

- The host is reachable over SSH. Drex runs as a vendor llama.cpp fork (`systemone`
  pointer head) serving `POST /v1/systemone`, the same request shape as Jev: `state`
  plus a `questions` object. Auth is a Bearer key; the key is set at server launch and
  is not recorded here.
- `/v1/models` and every answer report `drex-v2.0`. All 340 answers carry that id
  (`models_seen = ["drex-v2.0"]`); the run aborts on any other id.
- Weights are the Q4_K_M GGUF quantisation. Results do not transfer to the
  full-precision model.
- Answer semantics (read from the server source, confirmed on live answers):
  `noul` returns only P(true); `choice` returns probabilities keyed by option, in the
  request's option order; `score` returns probabilities over 0-based level indices and
  `score` = Σ i·p_i (expected index, not a level). Probabilities are rounded to 4
  decimals. Option order is preserved in the answer and changes the answer.
- One forward pass per request, no generated tokens. Slots: 2.

## 2. Design

| Item | Rule |
|---|---|
| Corpus | pinned canonical V2, sha256 `c4c07861…` (checked before sampling) |
| Population | split `train`, provenance `gold`, answerable, saved `teacher_probs["jev"]` valid (keys = options, raw sum within 0.03 of 1) |
| Exclusions | the 6,424 held-out ids, every held-out `(source, group)` cluster, source `openjev_authored144`; no external or benchmark-family data collected |
| Cluster control | at most one row per `(source, group)`; no repeated state text |
| Stratification | 100 choice, 80 noul, 60 score; round-robin over sources, order by sha256(seed, id), seed 20261218 |
| Jev side | saved values reused (jev-preview per owner; 2-decimal values) |
| Drex side | one question per request; fields sent: type, instructions, criteria; criteria order as stored |
| Order probe | each choice row is also sent with criteria reversed; answers are keyed by option, so they map back directly |
| Runs | 20-row smoke, then all 240 rows; concurrency 2; 2 retries on transport/5xx |

Sources per type are uneven because cluster-disjointness caps coarse-group sources
(arc 2, mmlu 1, race 2 choice rows). Per-source counts are in `sample_manifest.json`.

## 3. Results (n = 100 choice, 80 noul, 58 score)

Teacher agreement is reported next to gold agreement and is not read as correctness.

| Type | Gold acc. Jev / Drex | Paired Δ acc. (Drex−Jev) [95% CI] | NLL(gold) Δ [CI] | ECE Jev / Drex | argmax disagree | Spearman |
|---|---|---|---|---|---|---|
| choice | 0.81 / 0.83 | +0.020 [−0.06, +0.09] | −0.037 [−0.19, +0.10] | 0.074 / 0.079 | 14% | 0.78 (within-row options) |
| noul | 0.800 / 0.6875 | **−0.113 [−0.21, −0.025]** | +0.114 [−0.001, +0.22] | 0.059 / 0.090 | 19% | 0.84 (P(true), across rows) |
| score | 0.517 / 0.483 | −0.034 [−0.17, +0.09] | −0.138 [−0.46, +0.14] | 0.272 / 0.126 | 31% | 0.93 (expected score) |

Gold quadrants (both right / Jev only / Drex only / neither): choice 75/6/8/11,
noul 52/12/3/13, score 22/8/6/22. Mean JS divergence: choice 0.042, noul 0.034,
score 0.125.

- **noul:** Drex is worse than saved Jev by 11 pp; the CI excludes 0. Drex loses on
  boolq, mednli, multirc, sst2 (per-source counts in `summary.json`; n per source is
  2-14, so no per-source claim).
- **choice:** no detectable difference in accuracy or NLL.
- **score:** no detectable accuracy difference. Drex is less overconfident (mean top
  confidence 0.54 vs 0.77) and has lower ECE (0.126 vs 0.272); the NLL CI spans 0.
- **Order sensitivity (Drex only, choice, n=100):** argmax flips on 10% of rows under
  reversed order; mean total variation 0.086; gold accuracy 0.83 original, 0.85
  reversed. Jev order sensitivity was not measured (no Jev requests).
- **Score semantics, reported apart:** both teachers' expected index is on the gold
  scale for all rows with integer or fractional gold (sst5 0-4 with gold 1-4, stsb
  6 levels 0-5, yelp 0-4, synthetic 4-5 levels). Mean |ΔE[score]| between teachers is
  0.27-0.47. MAE vs gold is within ±0.15 of each other on each source except yelp
  (Jev 0.44, Drex 0.60) and stsb (Jev 0.71, Drex 0.61), n=13-15 each. Two fractional
  synthetic rows are in this table but excluded from accuracy/NLL (gold is not a
  level index); the row counts above reflect that.
- **Latency (self-hosted, shared GPUs):** server p50 0.31 s, p95 0.91 s; client p50
  0.67 s, p95 1.58 s through an SSH forward; 70,568 input tokens in total.
- **Errors:** 0 of 340.

## 4. Cost

Marginal API token charge for the pilot: 0 (self-hosted weights, no Jev or other
paid call). Compute: about 2 min wall time on a shared 8×T4 layer-split server for
340 requests. Throughput at concurrency 2 was about 2.6 requests/s. Operational cost
is not zero: the endpoint is a long-running process on shared GPUs, started by hand,
behind a key and an SSH forward.

## 5. Limitations

1. n = 240 with one row per cluster; per-type CIs are ±6-10 pp. Only the noul
   accuracy gap is separated from 0.
2. Rows with a saved Jev score are about a fifth of V2 (47k of 234k), not a random
   draw. Both teachers were scored on rows where Jev already ran.
3. Jev calls were batched per state in earlier runs; Drex was one question per
   request. Jev values are 2-decimal; NLL floors both at 1e-4.
4. Drex is a Q4_K_M quantisation. Quantisation loss is not separated from model
   quality.
5. The Jev version label ("jev-preview") is the owner's statement; the saved rows
   carry no version field.
6. Gold is the benchmark label. A teacher that disagrees with gold on noisy labels
   (for example, swag, hellaswag) is not necessarily wrong.
7. The pilot used train-split gold rows to measure teachers only. It does not
   collect training data and does not show that Drex labels help a student.

## 6. Decision criteria (proposed after seeing this pilot; not pre-registered)

Use these for a larger confirmation run, not as findings of this one.

1. **Drex as the primary teacher for a type** requires, on ≥1,000 cluster-disjoint
   gold rows of that type: paired accuracy Δ ≥ 0 with the CI lower bound above −1 pp,
   NLL(gold) Δ ≤ 0, ECE not worse by more than 1 pp, and reversed-order argmax flip
   rate ≤ 5% (the goal in note 15). This pilot meets none of the noul conditions and
   does not reach the sample size for the others.
2. **Saved Jev stays primary for noul.** For choice and score the data is
   inconclusive: neither teacher is shown better.
3. **Mixing:** gold labels take priority wherever they exist (hard-label rule
   unchanged). A second teacher is stored under its own namespace
   (`teacher_probs["drex"]`), never merged into `["jev"]`. Probabilities are not
   averaged blindly: fit calibration per teacher and per type on gold first, then
   decide per type whether to use one teacher, use the other where the first is
   absent, or train on both as separate targets.
4. Each teacher row keeps provenance: model id, quantisation, request form (single or
   batched), date, and the source corpus sha256.
5. Order-sensitive types need an order-permuted pass for any teacher used as a label
   source.

## 7. Reproduce

```bash
# on the CPU host (reads the whole corpus)
python3 -I probing/scripts/drex_pilot.py sample --corpus <canonical-v2.jsonl> \
  --heldout model/experiments/canonical/heldout_6400.json --out sample.jsonl --manifest sample.manifest.json
# anywhere that can reach the endpoint
DREX_BASE_URL=<url> DREX_API_KEY=<key> python3 -I probing/scripts/drex_pilot.py query --sample sample.jsonl --out responses.jsonl
python3 -I probing/scripts/drex_pilot.py analyze --sample sample.jsonl --responses responses.jsonl --out summary.json
```

`sample` refuses a corpus whose sha256 is not the pinned V2. `query` resumes: it
skips ids that already have a successful record.
