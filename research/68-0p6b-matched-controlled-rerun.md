# 68 — 0.6B matched controlled LoRA vs frozen baseline rerun: first-stage design, gate and blocked status

Date: 2026-12-18. **Status:** first-stage code merged in PR #409 at `1b7483e`; host-side CPU/CUDA-hidden validation `已完成` on clean archive commit `180bbdf` (135 tests passed; CPU materializer smoke on the cached 0.6B model with 0.0 probe logit difference for LoRA and full-FT); the P0 freeze manifest sha256 `443dc533…` and on-main handoff commit `312c90ccbad6699fe3ad03c4c5b4f6832fe73e07` are pinned; owner authorization for the dedicated 8x H100 server is recorded in the spec as `budget.owner_authorization.status = satisfied` (not silently flipping `owner_approved`); spec status is `preregistered`. **Training `未开始`; remaining gates are the full-FT memory preflight, launch-time idle/no-peer check, and the gated staged smoke.**

Machine-readable pre-registration: `model/configs/exp_0p6b_matched_lora.json`. Gate and launch planner: `model/scripts/matched_rerun.py`. Checkpoint materialiser: `model/scripts/panel2_materialize_hf.py`. Trainer option changes: `model/scripts/train_panel2_lora.py`. Tests: `tests/test_matched_rerun.py`, `tests/test_panel2_materialize_hf.py`, and three torch-dependent tests appended to `tests/test_panel2_lora_rows.py`. Branch: `experiment/0p6b-matched-lora`, created from `main` at `dd23493`.

## 0. Bottom line

1. **Preregistration is recorded; training waits on technical gates.** The P0 freeze handoff landed on the data branch and merged into `main` at `bdb5c84`; the data-branch handoff `4fca27c` has the on-main equivalent `312c90c`. The committed manifest `data/canonical_freeze_manifest.json` has sha256 `443dc533a21a443c66917d5662f4a7422c2ba1e5b0437f4829b13862a1d06342` and validates against the gate schema; the spec pins the manifest, its values (`published_v1_split`; canonical `c4c07861…`; a20k plan `e191cd4c…`; full eval plan `6388641e…`; 20,000 rows / 19,392 train rows / 9,923 non-synthetic val rows; `internal_split`; `noul_gold=role`) and `freeze_handoff_commit=312c90ccbad6699fe3ad03c4c5b4f6832fe73e07`. The spec is `preregistered`; `budget.owner_approved` stays false and the owner's dedicated-server authorization is recorded explicitly in `budget.owner_authorization` (`status=satisfied`). With the committed manifest supplied, the gate reports `ready: false` only because of `gate_checklist_incomplete` (`gpu_idle_verified`, `no_peer_gpu_job`, `full_ft_memory_preflight` still false); `code_validation_passed` and `owner_launch_approval` are true. The 303-step count matches the frozen plan.
2. **The rerun is matched by construction.** All trained arms consume one shared training block: same `Qwen/Qwen3-Reranker-0.6B` backbone, same frozen plan and eval-plan hashes, same split field, same `epochs`, `steps=303`, `batch_rows=8`, `world=8`, `max_row_tokens=4096`, optimizer settings, loss, seeds `[42, 43]` and evaluation. Arms differ only in kind and learning rate.
3. **The two readouts are kept separate.** `trained_vocab_panel2` is the panel-2 vocabulary-code readout trained in the arm (listwise CE over the K code logits, one forward per item; JevBench natural + reversed). `native_reranker` is Qwen3-Reranker's own per-option P(yes) readout on the base or materialised merged/full-FT weights. It is order-invariant because options are scored independently in separate prompts. Neither is the historical `DecisionModel` trained choice head.
4. **Compute is bounded and predeclared.** Three trained arms (`lora_lr3e-5`, `lora_lr1e-5`, `fullft_lr1e-5`) plus the frozen baseline. The worst-case envelope is 14.0 GPU-hours including the optional third seed 44 (9.5 GPU-hours for the two initial seeds), at 1.0 GPU-hour per training launch, 0.5 GPU-hour per evaluation launch, and one concurrent GPU job. `owner_approved` is false, so the gate blocks until the operator approves the budget.
5. **A flat 231-item JevBench cell will not be reported as proof of equivalence.** One JevBench item is 0.4329 pp; the minimum detectable difference at 80% power is about 10.8 pp overall and 15.7 pp on the hard tier (`research/23`, `research/61` §5.2). Per-seed paired deltas and intervals are reported separately; seeds are not pooled as extra items. The 9,923-row benchmark val is the primary endpoint.

## 1. Historical 0.6B code paths and what this rerun changes

The retrospective audit (`research/61`) found no clean 0.6B LoRA method test on the current fixed code. The relevant historical 0.6B paths were:

| historical path | what actually ran | status for this rerun |
|---|---|---|
| Round-2 `arch_*` 0.6B LoRA arms | `train_multitask.py` -> `model/training/supervised.py`; `last`/`weighted`/`mean_last_4` readouts, all-target or last-8 LoRA, `q_proj`/`v_proj` or wider targets | pre-`214c26d` accumulation scaling bug affects absolute numbers; direction of the large in-distribution LoRA gains was positive. Not reproduced under this design; the design uses the corrected code and a frozen plan. |
| Residual `confirm_lora_s43/s44` (0.6B claim not applicable; 4B residual line) | `train_residual.py`; eval JSON records `lora_layers: null` and the trainer at the claimed time had no LoRA path | provenance-compromised (`research/61` §3.2); not cited as a LoRA result. |
| Merged 0.6B LoRA native readout (`research/13`) | merged adapter scored through Qwen3-Reranker's native yes/no readout: 0.541 vs 0.476 untouched (+6.5 pp), while the trained-head path was 4.3 pp below the native readout | the motivating 0.6B signal, but single-run and on a pre-freeze corpus. This rerun evaluates both readouts on the same frozen data, code and seeds. |
| Panel-2 readout line (`research/50`, `51`, `53`) | `train_panel2_lora.py`; **4B only**, hardcoded model id and hardcoded `q_proj,k_proj,v_proj,o_proj` targets; LoRA at 3e-5 admissible on 231 items, full-FT at 1e-5 strong on val | model id and targets are now CLI flags with legacy defaults preserved; payload records both. Historical 4B numbers are unchanged and not reinterpreted here. |

The trainer change is deliberately minimal and backward-compatible: `--model` defaults to `Qwen/Qwen3-Reranker-4B`; `--lora-targets` defaults to `q_proj,k_proj,v_proj,o_proj`; both are recorded in the run metadata and shard payload. Empty model ids or target lists are refused before any model load. Historical runs are not rewritten.

## 2. Matched design

| arm | kind | lr | model / data / steps / seeds / eval |
|---|---|---:|---|
| `frozen` | frozen base evaluation | — | `Qwen/Qwen3-Reranker-0.6B`, pinned plan and eval plan, both readouts |
| `lora_lr3e-5` | panel-2 LoRA, last 8 blocks, rank 16, alpha 32, q/k/v/o | 3e-5 | same backbone, plan hashes, split, 303 steps × 2 seeds `[42, 43]`, same val and JevBench |
| `lora_lr1e-5` | same LoRA config | 1e-5 | matched-lr LoRA cell against `fullft_lr1e-5` (addresses the LR confound in `research/61` §6.4) |
| `fullft_lr1e-5` | full fine-tune, fp32 master optimizer state | 1e-5 | same shared training block; feasibility gated by memory preflight |

- All arms use `max_row_tokens=4096` so both LoRA and full-FT see the same retained row set; skipped rows are counted by the trainer. Removing the historical full-FT-only row cap as a confound.
- `steps=303` is derived from the predeclared 19,392 training rows at 64 rows per step (`8 ranks × 8 rows`), matching the historical a20k panel-2 point. The gate recomputes `ceil(plan_train_rows / (batch_rows × world)) × epochs` from the frozen manifest and blocks on any mismatch.
- The noul-gold contract is not assumed: the frozen manifest must state `noul_gold` (`role` or `position`) and `plan_split_field`; the launch planner emits `--noul-gold role` or `--noul-gold position --plan-unpermuted-noul` accordingly.
- The optional third seed 44 runs for all trained arms only if seeds 42 and 43 disagree in sign on a primary contrast's benchmark-val paired delta; otherwise the rerun stops at two seeds. The 14.0 GPU-hour envelope covers the third seed.
- `fullft_lr1e-5` is dropped in an amended pre-registration if the full-FT memory preflight fails; no capacity result is reported against an OOM arm.

### 2.1 Readout distinction

| readout | implementation | JevBench orders | what a difference means |
|---|---|---|---|
| `trained_vocab_panel2` | one forward per item; argmax over K single-token option-code logits; same readout used in training with listwise CE | natural and reversed, order-averaged | movement in the trained decision readout; val (9,923 non-synthetic rows) is primary |
| `native_reranker` | Qwen3-Reranker yes/no prompt per option, P(yes) per option, independent forwards | natural only (order-invariant by construction) | whether adaptation preserved or improved the backbone's own relevance scorer on the materialised weights |

The native readout is scored on a materialised HF directory, not on the training checkpoint: `panel2_materialize_hf.py` folds LoRA into base weights (or loads full-FT weights), saves the model and tokenizer, reloads the saved directory with no adapter, and compares logits on fixed probe prompts against the in-memory model. A merge that loses or double-applies the adapter fails the check and stops before native evaluation. The materialisation manifest records checkpoint sha256, merge count, probe difference, lora config and code commit.

## 3. Data-freeze gate and P0 dependency

Status update (2026-12-18): the P0 freeze handoff landed and the data branch merged into `main` at `bdb5c84`; the data-branch handoff `4fca27c` has the on-main equivalent `312c90c`. The committed manifest records authoritative v1 `8eb3b2a4…`, authoritative v2 `c4c07861…` on the published v1 split (`published_v1_split`), archived rebuilt-split v2 `768c4e53…`, the plan pair a20k `e191cd4c…` (20,000 rows, 19,392 train) and full eval `6388641e…` (9,923 non-synthetic val rows), with `noul_gold=role`. Its sha256 is pinned in `data_pins.freeze_manifest_sha256`; `data_pins.freeze_handoff_commit` is `312c90ccbad6699fe3ad03c4c5b4f6832fe73e07`. Any later edit to the manifest blocks the gate on a sha mismatch until the pin is refreshed deliberately.

The gate (`python -m model.scripts.matched_rerun --spec model/configs/exp_0p6b_matched_lora.json --mode report`) refuses to emit a launch plan unless all of the following hold:

1. **Verified frozen-data manifest** passed with `--freeze-manifest` and pinned by `data_pins.freeze_manifest_sha256` in the spec. Required manifest fields: `schema_version=1`, `state="frozen"`, `verified=true`, `unresolved=[]`, `canonical_sha256`, `split_variant`, `split_decision`, `plan_sha256`, `eval_plan_sha256`, `plan_rows`, `plan_train_rows`, `eval_plan_val_rows`, `plan_split_field`, `noul_gold`.
2. Every data pin in the spec is set and equals the manifest value, and `freeze_handoff_commit` is the 40-hex commit that handed off the frozen manifest. This now holds (`312c90c…`).
3. Spec status is `preregistered` (now set).
4. Budget is authorized: `owner_approved=true`, or `budget.owner_authorization` is recorded with `status="satisfied"`, non-empty scope/evidence/date, and the worst-case envelope is within `max_gpu_hours_total`. The owner dedicated-server authorization is recorded; `owner_approved` remains false as a separate field.
5. All five pre-launch checklist gates are true: `code_validation_passed`, `gpu_idle_verified`, `no_peer_gpu_job`, `owner_launch_approval`, `full_ft_memory_preflight`. Launch-time technical gates may be satisfied by a runtime evidence JSON passed with `--runtime-evidence`; it records its sha256 in the gate report.

**Dependency state:** the P0 freeze handoff is recorded (`312c90c`; merge `bdb5c84`) and the manifest sha256 matches the pinned value. No data dependency remains. Owner authorization is recorded and code validation is true; remaining technical gates are the full-FT memory preflight, launch-time GPU idle/no-peer evidence on assigned GPUs 0-3, and the bounded staged smoke. No full experiment starts until those pass.

## 4. Compute budget, stop rules and launch policy

| item | predeclared value |
|---|---|
| max GPU-hours total | 82.0 (amended after measured stage-1 preflight/smoke, see `research/70`); 55.0 for initial two seeds; supersedes the pre-measurement 14.0/9.5 caps |
| per training launch | 8.0 GPU-hour ceiling and 60 min wall cap on 8 GPUs (amended from 1.0 after measured ~11.5 s/step; `research/70`) |
| per evaluation launch | 1.0 GPU-hour ceiling and 60 min wall cap (amended from 0.5; `research/70`) |
| concurrency | 1 GPU job at a time; P2 LoRA owns GPUs 0-3 and P1 FSDP2 owns GPUs 4-7 (coordinated with krino-training); GPU idle check on assigned devices immediately before each launch |
| owner authorization | dedicated 8x H100 server for Krino, recorded in `budget.owner_authorization` with evidence and `status=satisfied`; `owner_approved` remains false as a separate field |
| stopping | trainer stop on non-finite/negative loss and loss rise; hard GPU-hour cap; stop after two seeds unless the sign-disagreement trigger fires; no new architecture sweeps, no seed fishing, no new datasets |
| feasibility | full-FT arm requires memory preflight; otherwise drop it in an amended pre-registration |

The ceilings remain hard stop limits on the dedicated server. The measured stage-1 preflight and bounded smoke are recorded in `research/70`, which is the authority for the amended measured-derived caps. The owner authorization satisfies the GPU-hour approval gate; it does not bypass the technical gates.

## 5. Uncertainty intervals and JevBench power

- **JevBench public 231 items:** one item = 0.4329 pp. From `research/23` and `research/61` §5.2, a true 2 pp difference has low power on hard-111 and the smallest difference reaching 80% power is about 10.8 pp overall and 15.7 pp hard-only. Order averaging removes option-order noise but not item sampling noise.
- **Reporting rule:** for every contrast (`lora_lr3e-5 vs frozen`, `lora_lr1e-5 vs frozen`, `lora_lr1e-5 vs fullft_lr1e-5`), report per-seed paired deltas with exact two-sided McNemar p-values and the paired interval screen (`model/scripts/paired_mcnemar.py` / `model/evaluation/gate.py`), plus per-arm Wilson intervals. Report the mean, min and max across seeds; **do not pool seeds as 231 × seeds independent items**.
- **Interpretation rule:** a flat JevBench cell is reported as underpowered, not as proof of equivalence, unless its interval lies inside the predeclared ±0.5 pp band (two-run repeatability band from `research/51`/`61`) — and even then only for benchmark val, which has 9,923 paired rows and is far better powered than 231 items.
- **Primary endpoint:** paired accuracy on the 9,923 non-synthetic benchmark-val rows. **Secondary:** JevBench order-averaged accuracy (trained readout) and natural-order native accuracy. A capacity claim requires `fullft_lr1e-5` to beat `lora_lr1e-5` by more than 1.0 pp on the primary endpoint at both initial seeds; any gap inside 0.5 pp is reported as flat/no capacity gap at this resolution.

## 6. Provenance capture

Each launch must write a per-run provenance JSON carrying at least the fields pinned in the spec: git sha, clean-worktree status, canonical/plan/eval-plan/freeze-manifest sha256, split variant, hyperparameters, seed, checkpoint sha256, evaluation-output sha256, environment, lora config, lr, readout orders, run argv and UTC timestamps. The training trainers already record git/config/dataset metadata through `RunLogger`; the planner lists the required fields and each arm/seed command sequence. Host paths stay out of committed research notes; any public summary redacts path prefixes.

## 7. Verification and gate report

Commands run in the isolated worktree:

```text
python3 -m pytest tests/test_matched_rerun.py tests/test_panel2_materialize_hf.py -q
32 passed
python3 -m py_compile model/scripts/matched_rerun.py model/scripts/panel2_materialize_hf.py model/scripts/train_panel2_lora.py tests/test_matched_rerun.py tests/test_panel2_materialize_hf.py tests/test_panel2_lora_rows.py
passed
python3 -m model.scripts.matched_rerun --spec model/configs/exp_0p6b_matched_lora.json --freeze-manifest data/canonical_freeze_manifest.json --mode report
ready: false; blocked_by: gate_checklist_incomplete (gates_false: gpu_idle_verified, no_peer_gpu_job, full_ft_memory_preflight)
python3 -m pytest tests/ -q
1915 passed, 61 skipped
ruff check <changed python files>
All checks passed
```

Host-side code validation on a clean archive of the merged main code (CPU-only, `CUDA_VISIBLE_DEVICES=""`, design-host interpreter): `python -m pytest tests/test_matched_rerun.py tests/test_panel2_materialize_hf.py tests/test_panel2_lora_rows.py tests/test_lora_merge.py -q` passed 134 tests on `main@1b7483e`. Direct path invocation exposed a missing repo-root `sys.path` insert in `panel2_materialize_hf.py`; the fix and a regression test are on branch `fix/panel2-materialize-sys-path` (commit `180bbdf`). On that commit the same host test command passed 135 tests, and direct script invocation from another working directory materialised both a synthetic LoRA adapter and a full-FT state dict of the cached `Qwen3-Reranker-0.6B` on CPU with `probe max |logit difference| = 0.000000` and `verified: true` for both manifests (LoRA merged 32 layers). The host summary is recorded on the GPU host; no GPU job was run. Torch-dependent tests remain skipped on the workstation interpreter.

## 8. Disposition of historical claims

No historical conclusion is revised by this first stage; the verdict buckets in `research/61` stand. A completed rerun may only change claims tied to its predeclared primary and secondary endpoints, with per-seed intervals and the stated JevBench power limits. The single-run 0.6B native merged-LoRA gain remains a motivating observation until replicated under this frozen, matched design. No blanket "LoRA does not work" statement is supported before or after this stage.

## Status

Design, gate, materialiser, config, tests and historical/provenance review: `已完成`; PR #409 merged at `1b7483e`. P0 freeze handoff verification and pinning: `已完成` (`312c90c`, manifest sha `443dc533…`, manifest errors empty, steps 303/303). Host-side CPU/CUDA-hidden code validation: `已验证` on commit `180bbdf` (135 passed; LoRA/full-FT materializer CPU smoke 0.0 logit difference); materializer path fix PR pending. Preregistration with recorded owner authorization and `code_validation_passed=true`: `已完成` in this branch. Training launch: `阻塞` on full-FT memory preflight, launch-time GPU idle/no-peer check and the bounded staged smoke; no full experiment started. Note renumbered from 66 to 68 to avoid the data-governance 66 and coverage-gaps 67 collisions on `main`.
