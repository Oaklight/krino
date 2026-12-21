# 323 — P2 evidence closeout: pre-registered 0.6B LoRA gate, bounded smoke evidence and unresolved items

Date: 2026-12-21. **Status:** documentation audit `已完成` from committed repository evidence. No P2 training was relaunched, no GPU job was started, no dataset was modified, no exploratory run is reclassified as formal. The V2 leakage gate stays `FAIL`.

## 1. What is settled and what is not

| item | evidence | status |
|---|---|---|
| Formal 0.6B matched LoRA pre-registration | `model/configs/exp_0p6b_matched_lora.json` (sha256 `76972d1bbda746916d7e3b80b14e63ae9593fd15f0c370a41a22692839f4e087`), `research/68-0p6b-matched-controlled-rerun.md`, `model/scripts/matched_rerun.py` | recorded, `status=preregistered`; **no formal arm has run** |
| Budget and authorization | config `budget.owner_approved=false`; `budget.owner_authorization.status=satisfied` records the dedicated 8-GPU server authorization; amended caps: 8.0 GPU-h per training launch, 1.0 per evaluation, 2-seed initial 55.0, worst case with optional seed 44 = 82.0 GPU-h | cap arithmetic verified in note 70; `owner_approved` stays false by design, not silently flipped |
| Host validation and preflight | `research/70-0p6b-stage1-preflight-and-smoke.md` (sha256 `1a48c1be5ac277a7125a76f9ace12eebee61264c66d77115d38c77f45017865a`): host CPU/CUDA-hidden tests 135 passed on `180bbdf`; full-FT memory preflight ok (`frozen_loss` 2.0408, 1 step, 118.807 s, exit 0); two bounded non-preregistered 4-GPU LoRA smokes (1-step 147.6 s, 3-step recorded) | preflight and smokes `已验证`; the 4-GPU runs are explicitly **non-preregistered smoke**, not the registered world=8/batch_rows=8/steps=303 arm |
| Registered full arm | config and note 70: registered design unchanged; remaining launch gates are launch-time GPU idle/no-peer evidence on assigned devices and the amended-pre-registration merge plus an all-8-GPU window | `未开始` and `阻塞`; no formal result exists |
| 0.6B LM-head readout pilot | `research/316-0p6b-lm-head-readout-pilot.md` and `results/lmhead/*.json` (commit `914d56c`) | frozen zero-shot pilot `已完成`/`已验证`; trained LoRA proposal in that note is `未开始`, not P2 training |
| Historical LoRA retrospective | `research/61-lora-retrospective-audit.md` (sha256 `b2f793b2a81ec3c3771db4c06aa2080b0daff9de23a538cd6b4dda42f141430c`) and `research/61-lora-run-matrix.json` (sha256 `e3393ce90ebabd3cd5bd4957a9d9fdbc196c72d5e98fdeb73bf6e8e28443f65d`, 61 rows) | read-only audit; valid/invalid/inconclusive buckets stand; historical numbers are not formal P2 results |
| FSDP2 prototype | `research/69-fsdp2-full-ft-prototype.md` and `model/training/fsdp2.py` | prototype and bounded smoke only; DP remains default; not a P2 arm |

## 2. Pre-registered design and blocking gates (exact)

- Backbone `Qwen/Qwen3-Reranker-0.6B`; four arms `frozen`, `lora_lr3e-5`, `lora_lr1e-5`, `fullft_lr1e-5`; seeds 42 and 43; world=8, batch_rows=8, steps=303 (derived from 19,392 frozen train rows at 64 rows/step), max_row_tokens=4096.
- Frozen data pins: canonical v2 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`; a20k plan `e191cd4cda93d25f8cb347902995377389decf285106813090be1b29edc1c844`; full eval plan `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334`; freeze manifest sha256 `443dc533a21a443c66917d5662f4a7422c2ba1e5b0437f4829b13862a1d06342`; handoff commit `312c90ccbad6699fe3ad03c4c5b4f6832fe73e07`.
- Primary endpoint: paired accuracy on 9,923 non-synthetic benchmark-val rows; secondary: JevBench order-averaged accuracy and natural-order native accuracy; per-seed paired deltas with exact two-sided McNemar and Wilson intervals, no pooling of seeds as 231 × seeds independent items.
- Gate state recorded in `research/68`/`70`: `code_validation_passed=true`, `owner_launch_approval=true`, `full_ft_memory_preflight` later verified in note 70; `gpu_idle_verified` and `no_peer_gpu_job` at launch time remain `未确认` for any registered run because none launched; amended-pre-registration merge remains required. These are unresolved gates, not waived conditions.

## 3. Training logs, W&B and checkpoints

- `RunLogger` is the source of truth for local JSONL traces (config, dataset fingerprints, hyperparameters, environment, per-step losses, checkpoint references); note 70 records that clean-archive runs recorded `git.commit = unresolved` because the archive has no `.git`, so registered runs must run from a clean checkout with the real commit SHA and pin archive hashes explicitly if ever used.
- W&B is an **optional mirror** (`research/58-wandb-backend.md`): disabled by default; online mode is explicit, never calls `wandb.login()`, stores no secrets and redacts absolute paths; a real W&B network session on the training host is `未开始`. No W&B run is claimed as evidence.
- Raw training logs and checkpoints stay on the compute host. The only committed host checkpoint hash in note 70 is the bounded smoke `lora.pt` (5,259,793 B, sha256 `9f07a7eee1347558a5d24e91bc59877c1fc5a24f1fb16b2c885a7fe940fe22b4`). No formal checkpoint, per-run provenance JSON or evaluation-output sha exists in the repository; these are listed as unresolved/`未确认`, not reconstructed.
- The P2 branch `experiment/0p6b-stage1-results` tip `2f95f18` has tree blobs identical to `main` for `model/configs/exp_0p6b_matched_lora.json`, `research/68`, `research/70` and `tests/test_matched_rerun.py`; it is kept in the archive branch and closed only after reachability verification.

## 4. Leakage, numeric checks and scope

- V2 leakage gate remains `FAIL`; canonical v2 is pinned `c4c07861…` (234,285 rows). Note 61: 65.2% of canonical v2 rows are synthetic; exact JevBench items in canonical v1/v2 = 0; v2 direct held-out exposure = 0; 20 held-out rows share a sub-threshold cluster mate (cluster-only, not direct exposure). This does not clear the gate or relabel exploratory rows.
- Historical v3 fullarm on the 6,254-row frozen held-out is the one well-powered LoRA-line positive in note 61 (3 seeds, +1.09 to +1.41 pp chance-corrected, exact McNemar p 6.9e-8 to 3.3e-5; choice/score driven, noul unchanged); its JevBench column was flat/negative and the pre-registered gate blocked promotion. It remains a historical result, not a formal P2 result.
- Numeric checks in note 61: early `arch_*` accumulation scaling pre-`214c26d` makes absolute numbers untrusted; the noul validation defect (#271, `f3bff30`) corrupted checkpoint selection for six canonical noul runs, while the held-out gate used `eval_listwise` and is not corrupted; residual `confirm_lora` is provenance-compromised. No blanket "LoRA does not work" statement is supported.
- Note 70 host-side preflight checked loss vs frozen (1.2177 vs 2.0408), one full-FT step exit 0, and the bounded smoke exit 0; these are smoke checks only, not primary-endpoint results. No paired endpoint test was run.

## 5. Disposition

P2 enters the paper evidence index as a **registered but unlaunched** experiment with verified preflight/smoke evidence and open launch gates. Raw `research/61` matrix and config/report files are preserved; the worktree `krino-wt-69` and branch are closed only after the archive branch carries `2f95f18` and reachability is proven. Nothing is admitted, relaunched or promoted.
