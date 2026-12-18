# 70 — 0.6B LoRA stage-1 host validation: full-FT memory preflight, bounded LoRA smoke and measured budget amendment

Date: 2026-12-18. **Status:** host CPU validation `已验证`; full-FT memory preflight `已验证`; bounded non-preregistered 4-GPU LoRA smoke `已验证`; registered full arm `未开始` and blocked on the amended preregistration merge plus an all-8-GPU idle/no-peer window. No full or staged experiment was started; no dataset was modified.

Base archive validated: `main` at `3346f71ea464ef55a3f5b963cbdf7b15124bc003` (clean `git archive`, archive sha256 `106005c5c785d12c5997d41f877ac84d7ec028927573c6ff2b5a8380e3bb15e2`). Data pins verified on the training host immediately before the preflight: plan `e191cd4cda93d25f8cb347902995377389decf285106813090be1b29edc1c844`, eval plan `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334`, canonical v2 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`, manifest sha256 `443dc533a21a443c66917d5662f4a7422c2ba1e5b0437f4829b13862a1d06342`. Owner dedicated all 8 GPUs of the training host to Krino and partitioned P2 LoRA to GPUs 0-3, P1 FSDP2 to GPUs 4-7; FSDP2 released GPUs 4-5 at `09:51:21Z` before these runs. No other job ran during these runs.

## 1. Host-side CPU/CUDA-hidden validation (completed before the GPU runs)

Clean archive of `main@1b7483e` on the training interpreter with `CUDA_VISIBLE_DEVICES=""`:

```text
python -m pytest tests/test_matched_rerun.py tests/test_panel2_materialize_hf.py tests/test_panel2_lora_rows.py tests/test_lora_merge.py -q
134 passed
```

Direct path invocation exposed a missing repo-root `sys.path` insert in `panel2_materialize_hf.py`. The fix and regression test are in PR #412 (merged at `3346f71`). On fixed commit `180bbdf` the same host test command passed `135 passed`, and direct script invocation from another working directory materialised both a synthetic LoRA adapter and a full-FT state dict of the cached `Qwen3-Reranker-0.6B` on CPU with `probe max |logit difference| = 0.000000` and `verified: true` for both manifests (LoRA merged 32 layers).

## 2. Full-FT memory preflight (GPU 0, single rank, registered per-rank batch_rows=8)

Command shape: clean archive `main@3346f71`, `CUDA_VISIBLE_DEVICES=0`, `train_panel2_lora.py --model Qwen/Qwen3-Reranker-0.6B --full-ft --optimizer-precision fp32-master --plan <e191…> --plan-sha256 e191… --eval-plan <6388…> --eval-plan-sha256 6388… --noul-gold role --world 1 --rank 0 --batch-rows 8 --max-steps 1 --max-row-tokens 4096 --lr 1e-5 --seed 42 --epochs 1 --weight-decay 0.01 --max-grad-norm 1.0 --score-loss ce --score-target onehot --no-stop-on-loss-rise --frozen-loss-sample 2 --val-limit 1 --log-every 1`.

- UTC start/end: `2026-12-18T09:56:30.909098+00:00` / `2026-12-18T09:58:29.715991+00:00`; wall 118.807 s; 1 GPU = `0.033 GPU-h`.
- Model: `Qwen/Qwen3-Reranker-0.6B`, trainable parameters 595,776,512; `fp32-master` preflight ok (`required_bytes` 9,532,424,192; `free_bytes` 98,227,650,560; `reserve_bytes` 32,998,812,549; remaining 88,695,226,368).
- Peak memory: `max_memory_allocated` 12.278 GiB, `max_memory_reserved` 15.283 GiB.
- One step: elapsed 7.896 s; 4,573 real/padded tokens; 579.2 tokens/s; loss 1.2177; grad_norm 193.18 clipped; epoch mean loss 1.2177 vs frozen 2.0408; exit 0, `shard_0.json` written.
- Plan structure lines: 19,392 train rows; 41,232 val rows on the full eval plan; 608 masked; 44 of 19,392 train rows skipped by `max_row_tokens=4096` (longest 11,576 tokens).

## 3. Bounded non-preregistered 4-GPU LoRA smoke (GPUs 0-3)

Both smokes are explicitly **non-preregistered** world=4/batch_rows=8 runs (effective 32 rows/step), labelled smoke only; they are not the feasibility gate for the registered world=8/batch_rows=8/steps=303 arm. `--model Qwen/Qwen3-Reranker-0.6B`, LoRA last 8 blocks rank 16 alpha 32 on `q_proj,k_proj,v_proj,o_proj`, lr 3e-5, seed 42, epoch 1, `max_row_tokens=4096`, `--no-stop-on-loss-rise`, `--lora-preflight` not used.

| run | UTC start/end | wall | GPU-h | steps | step elapsed | peak GiB | loss | grad_norm | other |
|---|---|---:|---:|---:|---|---:|---|---|---|
| 1-step | `09:59:54Z` / `10:02:22Z` | 147.6 s | 0.164 (4 GPUs) | 1 | 11.815 s | 4.642 | 1.1453 (rank0) | 5.385 | 462 JevBench order-items scored; `lora.pt` 5,259,793 B sha256 `9f07a7eee1347558a5d24e91bc59877c1fc5a24f1fb16b2c885a7fe940fe22b4`; exit 0 |
| 3-step | `10:03:47Z` / `10:06:35Z` | 168.6 s | 0.187 (4 GPUs) | 3 | 11.699 / 11.508 / 11.543 s | 5.519 | rank0 1.1453 / 1.3573 / 1.4997 | 5.385 / 4.042 / 3.879 | rank-level losses vary by rows; global grad_norm shared; exit 0 |

All 8 GPUs returned to idle (`4 MiB`, 0%) after each run. Rank 0 `metrics_rank0.jsonl` records run metadata with dataset file hashes (plan/eval digests above), seed 42, world 4, per-rank rows 8 and optimizer AdamW wd 0.01 lr 3e-5; `git.commit` is `unresolved` because the run used a clean `git archive` without `.git` (see §5).

## 4. Measured budget amendment (proposal; effective after this PR merges)

The old predeclared caps (1.0 GPU-h per training launch, 0.5 GPU-h per evaluation launch, 14.0 GPU-h total) are below the measured steady-state cost: a 3-step world=4/batch8 smoke took ~11.5 s per optimizer step (runtime per step ~11.5 s at 32 rows/step, dominated by setup/forward/backward on 0.6B LoRA with `chunk` default one-row forwards). The registered full arm is world=8, batch_rows=8, steps=303 (64 rows/step); projecting the measured 11.5 s step to 303 steps gives ~58.1 min wall and, on 8 GPUs, ~7.75 GPU-h per training launch.

Proposed amended caps, with margin and derived from the measurement:

| item | old | amended cap |
|---|---:|---:|
| per training launch | 1.0 GPU-h | **8.0 GPU-h** (measured projection 7.75 + ~3% margin; wall cap 60 min on 8 GPUs) |
| per evaluation launch | 0.5 GPU-h | **1.0 GPU-h** (conservative single-device 9,923-row val + JevBench cap; to be tightened if measured) |
| max concurrent jobs | 1 | 1 |
| initial two-seed total (seeds 42, 43) | 9.5 GPU-h | **55.0 GPU-h**: 3 trained arms × 2 seeds = 6 training launches × 8.0 = 48.0; 1 frozen + 6 trained evaluation launches = 7 × 1.0 = 7.0 |
| optional seed 44 envelope | +4.5 GPU-h | **+27.0 GPU-h**: 3 training launches × 8.0 + 3 evaluation launches × 1.0 |
| worst-case total including optional seed 44 | 14.0 GPU-h | **82.0 GPU-h**: 9 training launches × 8.0 + 10 evaluation launches × 1.0 |

The exact arithmetic encoded in the amended spec: trained arms = 3 (`lora_lr3e-5`, `lora_lr1e-5`, `fullft_lr1e-5`); training launches = 3 arms × seeds; evaluation launches = 1 frozen + 1 per trained checkpoint. Initial seeds 42/43: 6 × 8.0 + 7 × 1.0 = 55.0 GPU-h. Worst case with optional seed 44: 9 × 8.0 + 10 × 1.0 = 82.0 GPU-h. The registered design stays **world=8, batch_rows=8, steps=303, 64 rows/step**; no world=4/batch16 substitution. `owner_approved` remains false as a field while `budget.owner_authorization` records the owner dedicated-server authorization and the measured-budget amendment.

Stop rules unchanged: trainer stop on non-finite/negative loss and loss rise; wall-clock cap per launch (amended 60 min on 8 GPUs); stop after two initial seeds unless the predeclared sign-disagreement trigger fires; no new architecture sweeps, no seed fishing, no new datasets. A registered full launch requires all 8 GPUs idle immediately before launch, a clean pinned checkout at the merged amended commit, and the coordinator-confirmed no-peer window.

## 5. Provenance gap and full-run requirement

The clean archive runs above record `git.commit = unresolved` in `RunLogger` metadata because the archive contains no `.git`. For every registered full or staged launch the code must run from a clean git worktree/checkout at the merged amended commit (git status clean) so the trainer records the real commit SHA, branch/dirty status, dataset fingerprints, hyperparameters and environment. The full-run ledger must record UTC start/end, wall time, GPU-hours, peak memory, tokens/s, steps, commit SHA, data pins, checkpoint SHA and evaluation output SHA per arm/seed. If an archive is ever used instead, the source commit and archive sha256 must be recorded explicitly and verified.

## 6. Verification and status

- Host CPU/CUDA-hidden tests: `135 passed` on fixed commit `180bbdf` (PR #412); materializer direct invocation LoRA/full-FT smoke: `probe max |logit difference| = 0.000000`, `verified: true` both.
- Full-FT memory preflight on GPU 0: passed (`max_memory_allocated` 12.278 GiB / reserved 15.283 GiB; step 7.896 s; exit 0).
- 4-GPU LoRA smoke 1-step and 3-step: exited 0; JevBench 462 order-items scored; steady step ~11.5 s; artifacts recorded on host.
- Full rerun: `未开始` — blocked on this amended preregistration merging, CI green, clean pinned checkout and all-8-GPU idle/no-peer window. No staged/full experiment has been launched; no push.

## Status

Stage-1 host validation, full-FT memory preflight and bounded 4-GPU LoRA smoke: `已完成` and `已验证`; measured budget amendment and PR: `进行中`; registered full arm: `未开始`, `阻塞` on amended pre-registration merge and all-8-GPU window.
