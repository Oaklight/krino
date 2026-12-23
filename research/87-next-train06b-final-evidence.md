# Next train06b final bounded evidence

Date: 2026-12-23. Base: `caa11afe6544d1c9b5a09cfb9f9fbdac86b9e0a7`. Implementation SHA-256: `7979db9767867ee77805f65937cb5bd51c559302ca4ffeb22c9650db4a5d84c7`.

## Scope

The registered R5 train, model-selection, and eval roles passed their exact hash and role checks. Cross-role item, group, state-key, and normalized-state overlap checks passed. Production training-corpus admission remains unaccepted. These are bounded exploratory runs, not clean-data, licence, calibration, P2, or JevBench acceptance claims.

The branch was not rebased onto the newer main because `model/evaluation/marker_local.py`, used by the dense parity reference, changed upstream. All reported artifacts remain pinned to the base and implementation hashes above.

## Completed runs

Six Choice train/eval pairs cover frozen, LoRA, and full arms at seeds 42 and 43. Six additional typed pairs cover native Noul and Score at seed 43 for the same three arms. Every training run completed 12 steps and 48 examples. Every eval used the exact selected checkpoint and train-result file hash.

Choice used 128 train rows and 32 model-selection rows. Seed 42 processed 118,278 tokens; seed 43 processed 142,334 tokens. Each Choice eval contains 96 prediction rows across four metric cells: K4 native, K4 native subset, K32, and K256.

Typed runs used 128 train rows, 32 model-selection rows, and 32 eval rows for the selected type. Noul remained at native K2 and Score at native K5. Noul processed 62,348 tokens and Score processed 178,904 tokens. Noul and Score were separate runs, not a mixed-task arm. Choice was not repeated.

## Selection and eval highlights

| Run | Selected step | Selection macro NLL | Eval highlight |
|---|---:|---:|---|
| frozen_s42 | 12 | 1.19713053852 | K32 accuracy 0.468750; NLL 2.815448 |
| lora_s42 | 12 | 1.19006805681 | K32 accuracy 0.468750; NLL 2.805905 |
| full_s42 | 12 | 1.13410730287 | K32 accuracy 0.156250; NLL 3.430860 |
| frozen_s43 | 12 | 0.681291737594 | K32 accuracy 0.406250; NLL 2.679237 |
| lora_s43 | 12 | 0.669601152651 | K32 accuracy 0.468750; NLL 2.673072 |
| full_s43 | 6 | 0.259999341508 | K32 accuracy 0.406250; NLL 2.613014 |
| noul_frozen_s43 | 12 | 0.671332678758 | accuracy 0.531250; Bernoulli NLL 0.695298 |
| noul_lora_s43 | 12 | 0.672739905305 | accuracy 0.468750; Bernoulli NLL 0.693480 |
| noul_full_s43 | 12 | 0.678423179314 | accuracy 0.562500; Bernoulli NLL 0.699871 |
| score_frozen_s43 | 12 | 1.45020862296 | RPS 0.107391; level MAE 0.465654; level NLL 1.415254 |
| score_lora_s43 | 12 | 1.45326700807 | RPS 0.107380; level MAE 0.466833; level NLL 1.414987 |
| score_full_s43 | 0 | 1.52026487887 | RPS 0.118685; level MAE 0.459606; level NLL 1.617444 |

Score full selected step 0 with macro NLL `1.5202648788690567`; steps 6 and 12 were worse. This is a selection result, not evidence that full adaptation improved Score.

Canonical/reverse/raw-order score equality is structural for this representation: each candidate is encoded independently and scores are remapped to natural candidate indices. Zero flips and order TV therefore are not independent evidence of display-order robustness.

Small typed samples and one typed seed do not support a powered comparison. K256 with 32 rows leaves 224 empty slots, so no balanced per-slot position-bias conclusion is made.

## Verification

Final-code fp32 parity passed 12 rows across Noul, Choice, and Score, including Choice K4/5/32/256, with all top-1 identities true. Artifact SHA-256: `08e53cdc06fce7bc210b4121d1466ea3a452904eeae2058415fcaf6e846503cc`. This covers the frozen/no-checkpointing path, not adapted-forward dense parity.

Memory smoke passed for all three arms, including mixed-task accumulated batches. Artifact SHA-256 values are frozen `eea24f025e37be565c60710e92b6ea3a69ca9a8ca42f16f659318bebcc9fe198`, LoRA `bc8af7800e4e6af6b0b2fa1853e8a14ad4a3c7b94c23c20d362462db43e349e4`, and full `5cf0918e4f7ee4a8ddbfbf54b9d9aaef28c810affa872c67b9ef80d7bbb7ebbb`.

For every Choice eval, independent arithmetic from the 96 raw rows reproduced accuracy, reverse accuracy, canonical/reverse mean categorical NLL, Brier score, canonical/reverse flip rate, and order TV within `1e-12`. Recompute artifact SHA-256: `2c019340ca6d5ca24a77c18c88c2a26362e1bda5aab0f0efadf5e0af8c9d21bd`. Diagnostics requiring option text or plan metadata were not independently recomputed. Typed raw checks also reproduced all three Noul accuracy/reverse/Bernoulli-NLL/Brier results and all three Score top1/reverse-top1 results within `1e-12`; typed recompute artifact SHA-256: `50fb9124d122621d844194b13d0ae8524c373114a92dd897804d86eb9a03b693`. Score ordinal RPS/MAE/NLL still require parsed rubric metadata and were not independently recomputed.

The combined sanitized evidence index covers all 12 runs. Public summary SHA-256 and config bindings are checked by:

```bash
python -I results/next_train06b/verify_evidence.py
```

Raw predictions, checkpoints, full logs, and the PID ledger remain in the private experiment workspace. Their private-workspace-relative paths and SHA-256 values are recorded in `results/next_train06b/all_choice_and_typed_evidence.json` and the experiment config. Operator paths and host identifiers are omitted.

## Launch corrections and observability

One initial seed-43 Choice launch accidentally retained seed 42. It was terminated before training with rc 143, preserved as invalid, and excluded from evidence. Corrected runs use the `s43_corrected_final` names. One eval launcher failed before process creation with an unbound shell variable; the corrected eval completed normally.

W&B configuration and credentials were unset, and the trainer has no W&B integration. Local JSONL and hashed artifacts are authoritative.

Actual training/eval PIDs and return codes are recorded in the PR description. The full per-step losses, tokens, wall times, throughput, peak memory, checkpoint hashes, and prediction hashes are in the sanitized evidence index.
