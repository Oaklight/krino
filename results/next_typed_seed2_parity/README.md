# Second-seed typed and parity evidence

Focused registration of completed artifacts against main `9be4cca87013cb8c9e825ffb35d064bce05126fc`. No experiments were rerun for this PR.

Scope: 12 native typed train/eval pairs (Noul and Score, frozen/LoRA/full, seeds 42 and 43), six independent ordinal recomputations, and three adapted-forward parity artifacts. Registered R5 role exclusion and val-only checkpoint selection passed. Production training-corpus admission remains unaccepted; results are exploratory.

Raw predictions, checkpoints, full logs, and the PID ledger remain in the private experiment workspace. This directory contains sanitized workspace-relative paths and hashes, not raw datasets or operator details.

## Verification

```bash
python -I results/next_typed_seed2_parity/verify_evidence.py
python -I -O results/next_typed_seed2_parity/verify_evidence.py
```

Expected output: `VERIFIED 12 typed runs, 6 ordinal artifacts, and 3 parity artifacts; bf16 FAIL preserved`.

The verifier requires public hashes, run roster, subset roles, raw row counts, native Noul K2/Score K5, selection histories, metrics, parity-row K, actual producer hashes, and explicit coverage limits. Missing fields fail closed. It does not claim to recompute unavailable raw files; independent raw verification was performed separately before packaging.

## Parity interpretation

- Native bf16 LoRA pilot: FAIL, preserved at SHA-256 `b788ce1428db4ddc5f6112b46ce656685fbb6399ac3e545fe02a53d302b9b392`.
- Explicit post-load fp32 conversion LoRA pilot: PASS at `37cd1e67f9976bc75ecdbc2d0412e436f61c6ca4706dbf820a5317cc272ba2ca`.
- Explicit post-load fp32 conversion full pilot: PASS at `d6910c5b87920b09358406c27298a51d72d893149f76a251e23ffed4e669757f`.

The conversion results do not clear native bf16 adapted-forward parity. All parity artifacts come from custom canonical-only drivers, not the built-in full parity command. Reverse/order diagnostics and the full parity contract were not evaluated. The full fp32 pilot uses the step-0 initialization checkpoint and is not trained full-arm adaptation evidence. Actual producer sources and hashes are registered under `provenance/`. The exact dense reference is pinned at `provenance/pinned-reference/model/evaluation/marker_local.py` with SHA-256 `88162dfb00439faceb6fd5ee8bd312304c89a5892f074d73bdced13e00ef9819` from merged PR #444 (`48144f75`). Latest PR base `9be4cca8` has a different `marker_local.py` (`a88eba7d…`), which was not used for these completed artifacts. Checkpoint, dense-reference, and plan hashes are now compared exactly against the selected run and registered eval plan.

## Observability

W&B configuration and credentials were unset at the final remote check, and the trainer has no W&B integration. Local logs and JSONL artifacts are authoritative.
