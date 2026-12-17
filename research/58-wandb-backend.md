# 58 — Optional W&B backend for local-first training traces

Status: implementation, configurable `WANDB_BASE_URL` support and torch-free
tests `已完成` and `已验证` locally; a real W&B/Forge network session on the
training host is `未开始` (no network test or GPU experiment was run). Scope:
optional mirror of the canonical JSONL trace; local JSONL remains the source of
truth.

## What changed

- `model/training/observability.py`
  - `resolve_wandb_config`: CLI > `KRINO_WANDB_*` >
    `WANDB_PROJECT`/`WANDB_ENTITY`/`WANDB_BASE_URL` > defaults (`disabled`,
    project `krino`, SDK default endpoint). Base URL resolution records
    `base_url_source` (`cli`, `krino_env`, `wandb_env`, `sdk_default`) and
    validates http(s) URLs. It never reads or changes an API key or the
    environment.
  - `sanitize_wandb_metadata`: recursively removes credential-like keys,
    redacts absolute paths to basenames, and makes values JSON-safe.
  - `WandbSink`: redesigned for `disabled` / `offline` / `online`. Disabled
    never imports `wandb` or calls `init`. Online is explicit, sets
    `anonymous="never"`, and never calls `wandb.login()`. A resolved base URL
    is passed via `wandb.Settings(base_url=...)` without mutating
    `WANDB_BASE_URL`; if Settings is unavailable it only continues when the
    existing environment endpoint already matches. Init failure records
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
- `tests/test_observability_wandb.py`: torch-free tests using an in-process
  fake `wandb` module. They cover config/base-URL precedence, disabled no-op,
  offline/online init kwargs, `Settings(base_url=...)` without environment
  mutation, secret stripping and path/URL redaction, step/epoch and heldout
  payloads, checkpoint references, non-fatal init/import/settings failure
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
  passed (41 tests).
- `python -m model.training.observability wandb-dry-run` returned `mode:
  disabled`, `wandb_imported: false`, `network_used: false`,
  `artifact_uploads: false`, with redacted checkpoint path `ckpt.pt` and no
  absolute source paths. An environment-configured run resolved project, entity,
  tags and base URL correctly without importing `wandb`; URL credentials/query
  strings were removed from display.
- Full torch-free suite result is in the handoff message for this session.

## CoreWeave Forge / non-cloud endpoint

The operator confirmed an existing W&B-compatible endpoint configuration on the
training host. This change does not re-login, replace credentials or alter an
existing `WANDB_BASE_URL`. It honors `WANDB_BASE_URL` when set, allows a
per-run override via `KRINO_WANDB_BASE_URL` or `--wandb-base-url`, and passes
the endpoint to `wandb.init` via `wandb.Settings(base_url=...)`.

Compatibility with the Forge endpoint has not been network-tested here
(`未验证`; no network or GPU work was run). To verify without a training job:

1. Check the effective endpoint reported by
   `python -m model.training.observability wandb-dry-run` (`base_url`,
   `base_url_source`). It must show the intended Forge API endpoint, not the
   W&B cloud endpoint.
2. Confirm the Forge dashboard URL from the deployment/operator settings; do
   not assume `https://wandb.ai/<entity>/<project>` is the destination.
3. Only after explicit operator approval, run a tiny approved job with
   `--wandb-mode offline` first, then `online` if the operator approves; check
   the Forge UI for the run under the confirmed entity/project.

## Host login procedure (sanitized)

On the designated training host, in the approved training environment:

1. Install the client if needed: `python -m pip install wandb`.
2. Run `wandb login` interactively and paste the key at the prompt only. Do not
   pass the key on the command line, write it into `.env` or a config, or copy
   `~/.netrc` into the repository.
3. Run `python -m model.training.observability wandb-dry-run` and confirm the
   safety flags, redacted metadata, and effective `base_url`/`base_url_source`.
4. Run one approved training job with `--wandb-mode offline` and inspect the
   W&B local directory before enabling `online`.

No hostnames, hardware details or absolute operator paths are recorded here or
in committed docs.
