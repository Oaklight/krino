# 60 — CUDA smoke validation of training correctness fixes

Date: 2026-12-17. Status: smoke `已完成` and `已验证`; training fixes
`214c26d` and `26db815` are ancestors of `main` (they were not duplicated or
force-merged). No full or production training run, no dataset download and no
online W&B upload occurred.

## Scope and model

A single GPU was exposed (`CUDA_VISIBLE_DEVICES=0`; torch reported
`cuda_device_count=1`) after checking GPU memory/utilization and host processes
were idle. The run used a tiny synthetic model and synthetic items with three
heads/parameters, short accumulation checks, one objective/checkpoint epoch and
an optional offline W&B run. Code was exported from `main` with
`git archive HEAD`; the smoke script itself was copied alongside it.

Exact remote execution shape (operator-local hostname and absolute interpreter
path are omitted from this committed note; they were reported to the owner):

```bash
cd <clean-code-copy>
CUDA_VISIBLE_DEVICES=0 /home/<operator>/miniforge3/envs/jev/bin/python \
  -m model.scripts.smoke_training_correctness \
  --output /tmp/krino-cuda-smoke-run --wandb-offline
```

The smoke script is committed as `model/scripts/smoke_training_correctness.py`
(sha256 `f883baa4bde7fdcfe3e9c0685c9cf6ed2f5bae7dc90b8f8215a160479e5295b5`).

## Versions

- Python 3.12.16
- torch 2.11.0+cu128, CUDA toolkit 12.8, `torch.cuda.is_available() == True`
- transformers 5.21.0
- wandb 0.31.3
- device: `cuda:0` (single exposed GPU)

## Results

- **Accumulation equivalence** (10 mixed noul/choice synthetic items,
  `accumulation_steps=4`, `batch_backbone=0` vs `8`, SGD momentum=0.9):
  - both paths: `n_steps=3`, `n_items=10`, mean loss `0.7403928101062774`
  - maximum parameter difference: `0.0`
  - timing: per-item `0.9174 s` (includes first CUDA initialisation), batched
    `0.00555 s`
  - `ok: true`
- **Skipped-only windows** (4 invalid-label choice items,
  `accumulation_steps=2`, actual AdamW weight_decay=0.1, both
  `batch_backbone=0` and `2`):
  - `n_steps=0`, `n_items=0`, `n_skipped=4`
  - optimizer state entries `0`; parameters bitwise unchanged; no callbacks
  - timing: `0.000372 s` / `0.000447 s`
  - `ok: true`
- **Objective logging + checkpoint** (tiny model, 1 epoch, teacher-probability
  choice item, `RunLogger`, checkpoint directory):
  - event kinds: `run, step, step, checkpoint, checkpoint, epoch, end`
  - eval loss `0.5911633968353271`, eval objective loss `0.42712193727493286`
    (separate fields; objective used for selection)
  - `n_checkpoint_events=2`: `best_heads.pt`, `training_state.pt`
  - timing: `0.1037 s`
  - `ok: true`
- **Optional W&B offline** (`--wandb-offline`, project `krino-smoke`, local
  directory): `available: true`, `mode: offline`, 8 local files including one
  `offline-run-*.wandb`; no online upload; timing `0.0398 s`; `ok: true`.
  wandb emitted non-fatal warnings about the ignored `anonymous` setting,
  missing git root in the throwaway run directory, and deprecated `reinit`.
- Total script wall time: `2.13 s` (summary `total_seconds = 2.1273512383922935`).

## Hashes and artifacts (final run)

Summary captured from the remote run directory:

- `summary.json`: 2965 bytes, sha256
  `83e0a6633cf22757fbd43b729a2afc08119fb79c74853a8cdfb98e97db63810b`
- `objective_checkpoint/metrics.jsonl`: 2837 bytes, sha256
  `510e4a9276aba33ea15f11c63f5f7fc952c4b70e28b250f7a47738c8aaa7931b`
- `objective_checkpoint/best_heads.pt`: 2172 bytes, sha256 `cbb8e3b2434117b8ca3b0544fdd12b4ec25feee7a3763a592b4d19a3392c724a`
- `objective_checkpoint/training_state.pt`: 4466 bytes, sha256
  `d9ef2752efdcbd864d586b5f92220374d7658e5ece694cd6ae14d32b3e18dedc`
- `objective_checkpoint/history.json` and the offline W&B directory were also
  produced in the temporary run directory.

## Cleanup

The exported code copy, temporary run directory and remote summary artifact
were removed after hashes/summary were captured; the host reported no leftover
smoke process and GPU memory/utilization returned to the idle baseline. Local
temporary summary/log files are also removed after recording this note.
