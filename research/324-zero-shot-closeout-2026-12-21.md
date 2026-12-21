# 324 — Zero-shot baseline closeout: audit of notes 33, 34, 35 and 315 with raw artifacts

Date: 2026-12-21. **Status:** documentation closeout `已完成`; committed copy hashes `已验证`; source branch archived before closure. This is an audit of existing evidence; no run was repeated and no score was recomputed from a model. It does not change any claim in notes 33/34/35/315.

## What is in scope

| source | commit/artifact | scope |
|---|---|---|
| `research/33-zero-shot-logit-baselines.md` | main | 19-benchmark zero-shot logit baseline for 3 checkpoints (#277) |
| `research/34-jevbench-zero-shot-logit.md` | main | JevBench-public (231 items) for 3 checkpoints (#278) |
| `research/35-jevbench-readout-matrix.md` | main | 12 readout × checkpoint cells on JevBench-public (231 items) |
| `research/315-qwen3-0p6b-base-zeroshot.md` | sanitized copy from `96d3bf1` | Qwen3-0.6B-Base, continuation and judgement readouts, JevBench-public |
| `experiment/qwen3-0p6b-base-zeroshot` | tip `96d3bf1` | source branch; archived on `archive/experiments-2026-12-20` |

## Required evidence fields

| field | note 33 | note 34 / 35 | note 315 |
|---|---|---|---|
| model and revision | `openbmb/MiniCPM5-2B-Base` `96a57cd572a02506b4500f54427dca24970c1bac`; `mistralai/Ministral-3-3B-Base-2512` `6f9c4b12a95b139af68670a6713616b757923735`; `openbmb/MiniCPM3-4B` `d6b14ddaefdb11c624dd75c3c779549bc90b08cb` | per-cell checkpoints incl. `Qwen/Qwen3-4B-Base`, `microsoft/Phi-4-mini-instruct`, `Qwen/Qwen3-Reranker-4B`, `Qwen/Qwen3-4B`; revisions in each cell's `_provenance` | `Qwen/Qwen3-0.6B-Base` revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` in both `_provenance` blocks |
| code | `model/scripts/eval_logit.py` at `33506b8`; `--max-items 200 --strategy description --norm mean` | `model/scripts/eval_jevbench_logit.py`, `eval_jevbench_judgement.py`, `model/evaluation/jevbench.py` | code commit `5673004d245a2de70121f5d57ffcae480e3c0a28`, explicit `--code-commit` |
| readout | option-text continuation, mean-normalised log-prob; no prompt tuning; no example | continuation; `score_options_native` reranker prompt; per-option judgement `log P(" yes")`; margin variant recorded but not the stat of record | continuation (mean-normalised) and per-option judgement ranked on `log P(" yes")` alone; `log P(" no")` recorded but not ranked |
| datasets and denominators | 16-entry aggregate over 19-benchmark set, 200 items per benchmark, 144 for `authored144`; score benchmarks excluded from accuracy average because their metric is MAE | JevBench-public 231 predictions, 195 distinct questions; `original` 72 rows = 36 questions × 2 states; chance per item (0.5 noul, 1/|options| otherwise), overall 0.318 | JevBench-public 231 items (same 195 questions); tier counts easy 48, hard 111, original 72; type counts noul 74, choice 139, score 18 |
| item-level results | per-run JSON under `model/experiments/logit_*.json` (`logits`, predictions; paths recorded in note 33) | per-cell JSON files in `results/jevbench/`; predicted_idx/logits noted in note 35; continuation rows record logits and no predicted_idx | committed copies `model/experiments/jevbench_judgement_qwen3_0p6b_base.json` and `jevbench_continuation_qwen3_0p6b_base.json`; each has 231 `predictions` with `predicted_idx`, `correct`, and per-option scores/log-probs |
| metric denominators | 16 entries; each benchmark 200 except authored144 144; MAE score benchmarks reported separately | 231/231 for all 12 cells; tier/type denominators shown in note 35 | 231/231 for both; judgement 102/231 = 44.16% (easy 34/48, hard 41/111, original 27/72; noul 38/74, choice 59/139, score 5/18); continuation 108/231 = 46.75% (35/48, 42/111, 31/72; 43/74, 55/139, 10/18) |
| paired contrast | — | — | judgement vs continuation discordant 49-55, exact two-sided McNemar p = 0.6241; not separable at n=231 |
| contamination | benchmark data; see note 61 for canonical containment | same JevBench-public instrument; 231 rows | JevBench-public only; canonical v1/v2 exact JevBench items = 0 and v2 direct held-out exposure = 0 (note 61); 20 held-out rows share a sub-threshold cluster mate, not direct exposure; V2 leakage gate stays FAIL |
| provenance and limitations | source weights on compute host; two base checkpoints and one instruct checkpoint in different families; not a controlled base-vs-instruct pair; Banking77 at chance for wide labels | different readouts are different instruments; reranker-native anchor reproduces at 0.641 not 0.628; judgement margin changes 42/231 predictions and does not improve accuracy; 231 predictions over 195 questions is slightly anti-conservative; `original` adequacy chance-level by construction | one deterministic scoring run per readout; no seed variation; 231 predictions over 195 questions; noul judgement default-yes per-index distribution was not recorded in the note and remains a follow-up; local number is not an official JevBench board score |

## Committed artifact hashes (sanitized copies)

The source commit `96d3bf1` carried a home-relative `_provenance.snapshot_path` prefix. The committed copies were rewritten with `scripts/redact_provenance.py`; `--check` reports both clean. All other fields are unchanged.

| committed file | sha256 |
|---|---|
| `model/experiments/jevbench_judgement_qwen3_0p6b_base.json` | `68756973e2058c1a701d5f63a78761fed14cf2c58d23476e0791d8ced5a73a48` |
| `model/experiments/jevbench_continuation_qwen3_0p6b_base.json` | `b17e73dd79e4d55be7fffc3f4161972a6134ba5dd1eb537bebb5c7a09205e009` |

Original training-host hashes before redaction: judgement `8aedfe3d399c3f7490c0b14a6b821e6220a016d033a222caa824092a2d605873`; continuation `a327134a538cceeb91e740e918c5933bd21a77b036d8bbbd2c6c51df30802aad`. The raw `96d3bf1` snapshot remains in the local archive branch and its worktree; the branch is closed only after archive reachability is checked.

## Verdict and limits

Zero-shot baselines are recorded as zero-training references, not as training evidence and not as a claim of Jev parity: the best 0.6B-base cells are 44-47% on JevBench-public (chance 31.8%), the 4B zero-shot band is 48-65% across readouts, and the 19-benchmark 16-entry averages are 53-55 for the three smaller checkpoints. The readout choice changes conclusions; model, readout, dataset, denominators, item-level artifacts, contamination checks, provenance and limits are now indexed in `paper/evidence-index.md`.
