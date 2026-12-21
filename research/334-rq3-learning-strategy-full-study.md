# 334 — RQ3 learning-strategy full study: Marker vs Panel-2 × frozen_head / joint / LoRA (900 steps, seeds 42 and 43)

Status: `进行中` (launched 2026-12-21 20:55 UTC). Exploratory only: V2-derived training/evaluation rows, not an independent benchmark, not V3 input, not calibrated and not confirmatory. The V2 leakage gate FAIL remains recorded.

## Design (from research/323, pre-registered at `842e419`)

The 60-step pilot (seed 42, 600-item eval slice) passed its gate: all six arms finished, wrote per-item predictions, no NaN, peak memory below 30 GiB. This run executes the pre-registered full study it opened:

| item | value |
|---|---|
| arms | Marker (`marker_causal`) and Panel-2 (`panel2`) × 3 strategies: `frozen_head`, `joint`, `lora` |
| seeds | 42 and 43 (the pilot at seed 42, 60 steps, is superseded, not reused) |
| budget | 900 steps × 8 rows × 2 orders = 3 epochs over the 2,400-row train plan |
| training data | `plan_gold_only_teacher_rows`, train split, 2,400 items (sha256 `cbc3dbda…`) |
| eval data | `plan_indep`, val split, all 3,000 items (`--eval-stride 1`, sha256 `86dae18a…`) |
| code | commit `981ccdda97c7` (branch `experiment/contract-eval-wiring`), the newest pre-registered trainer with contract checks wired in |
| loss/optimizer | identical to pilot: symmetric CE over 2 orders + 0.5 × generalised JS; AdamW wd 0.01, head lr 1e-3, LoRA lr 3e-5 |
| artifacts per run | `checkpoint.pt`, `adapter.pt` (lora), `train_log.jsonl`, `train_result.json`, `eval/predictions.jsonl`, `eval/summary.json` |

Hypotheses H-LS1 to H-LS5, metrics (choice accuracy and flip, noul accuracy, score RPS and expected-level MAE, NLL, ECE) and the paired item-bootstrap/McNemar contrasts are those of research/323 and are not changed here.

## Launch

- 12 processes, one per (readout, strategy, seed), 4 GPU lanes, 3 waves; allocated GPUs disjoint from RQ2 (RQ2 reserved GPUs 0–3 by agreement with the registry session; this study uses GPUs 4–7 only).
- Launch files: `launch.sh` and `launch_missing.sh` on the GPU host under `rq3_study/`; ledger lines appended to the host GPU ledger with PID, GPU and log path; per-run `run.log` and `train_log.jsonl` hold step-wise loss, grad norm, elapsed seconds and peak memory.
- W&B is not configured on the host (no API key); logging is the host ledger plus the JSON/JSONL artifacts.
- Tests on the host before launch: `tests/test_rq2_learning_eval_wiring.py`, `tests/test_rq2_learning_head_capacity.py`, `tests/test_contract_checks.py`, `tests/test_rq2_contract_eval.py` → 26 passed.

## Caveats recorded at launch

- Exploratory only; no calibration-ready or confirmatory claim.
- Code caveats carried from the calibration-gate review of `981ccdd`: residuals R3, R5, R9 and R10 (see research/332–333) remain open on the calibration gate; they concern calibration/eval-gate semantics, not the learning-strategy trainer, and this run does not claim calibration readiness.
- Peak memory and training wall time differ between strategies by design (frozen_head does not back-propagate through the backbone); reported, not hidden.

## Results

`未开始` — to be appended when the 12 runs finish. Per-item predictions stay on the GPU host; a sanitized summary will be committed with the paired contrasts and pilot-gate-style checks.
