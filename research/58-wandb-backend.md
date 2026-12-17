# 58 — Optional W&B backend for local-first training traces

Status: implementation and torch-free tests `已完成` and `已验证` locally; a
real W&B session on the training host is `未开始` (operator action; no GPU
experiment was run). Scope: optional mirror of the canonical JSONL trace; local
JSONL remains the source of truth.

## What changed

- `model/training/observability.py`
  - `resolve_wandb_config`: CLI > `KRINO_WANDB_*` > `WANDB_PROJECT` /
    `WANDB_ENTITY` (project/entity only) > defaults (`disabled`, project
    `krino`). It never reads an API key environment variable.
  - `sanitize_wandb_metadata`: recursively removes credential-like keys,
    redacts absolute paths to basenames, and makes values JSON-safe.
  - `WandbSink`: redesigned for `disabled` / `offline` / `online`. Disabled
    never imports `wandb` or calls `init`. Online is explicit, sets
    `anonymous="never"`, and never calls `wandb.login()`. Init failure records
    only the exception type (the message is not stored, so it cannot leak a
    secret). No artifact/file upload API is called. Checkpoint events send
    redacted references (basename, role, step/epoch, sha256, bytes) in the run
    summary, plus heldout metrics from `extra.eval` and `extra.jevbench`.
  - Step/epoch payloads cover total/per-task train and eval losses, LR, grad
    norm, tokens (real/padded/by-type), memory, throughput.
  - `add_wandb_arguments`: shared CLI flags; wired into
    `model/scripts/train_multitask.py` and `model/scripts/train_panel2_lora.py`
    (rank 0 only in panel-2). Other trainers using `RunLogger` honor the
    environment variables.
  - CLI `wandb-dry-run [--trace PATH]`: validates resolved config and payload
    keys without importing `wandb` or using network; prints redacted paths,
    missing metadata keys, checkpoint references and safety flags.
- `tests/test_observability_wandb.py`: 12 torch-free tests using an in-process
  fake `wandb` module. They cover config precedence, disabled no-op,
  offline/online init kwargs, secret stripping and path redaction, step/epoch
  and heldout payloads, checkpoint references, non-fatal init/import failure
  without message leakage, resume preservation, and dry-run/CLI behavior.
- `model/docs/training-observability.md` and `model/docs/training-runbook.md`
  document modes, configuration, privacy rules, dry-run and secure login.

## Privacy and connection rules

- Default is `disabled`: no import, no account, no network.
- Mode and entity/project are configurable via CLI or environment; project
  default is `krino`.
- Tests require no W&B package, account, key or network.
- API keys are never requested, printed, logged, committed or transmitted by
  this code. Login is a separate interactive operator action (`wandb login`).
- No files, datasets or artifacts are uploaded; only sanitized metadata,
  scalar metrics and checkpoint references in the summary.
- `online` remains off until the operator configures the account and approves
  connectivity.

## Local verification

- `python -m pytest tests/test_observability.py tests/test_observability_wandb.py`
  passed (36 tests).
- `python -m model.training.observability wandb-dry-run` returned `mode:
  disabled`, `wandb_imported: false`, `network_used: false`,
  `artifact_uploads: false`, with redacted checkpoint path `ckpt.pt` and no
  absolute source paths. An environment-configured run (`KRINO_WANDB_MODE=online`,
  entity, tags, project override) resolved correctly without importing `wandb`.
- Full torch-free suite result is in the handoff message for this session.

## Host login procedure (sanitized)

On the designated training host, in the approved training environment:

1. Install the client if needed: `python -m pip install wandb`.
2. Run `wandb login` interactively and paste the key at the prompt only. Do not
   pass the key on the command line, write it into `.env` or a config, or copy
   `~/.netrc` into the repository.
3. Run `python -m model.training.observability wandb-dry-run` and confirm the
   safety flags and redacted metadata.
4. Run one approved training job with `--wandb-mode offline` and inspect the
   W&B local directory before enabling `online`.

No hostnames, hardware details or absolute operator paths are recorded here or
in committed docs.
