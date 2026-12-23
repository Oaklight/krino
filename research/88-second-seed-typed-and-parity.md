# Second-seed typed evaluation and adapted parity registration

Date: 2026-12-23. Target base: `9be4cca87013cb8c9e825ffb35d064bce05126fc`.

## Scope

This PR registers completed second-seed typed and parity artifacts only. It does not repeat Choice or any other experiment. Twelve native typed train/eval pairs cover Noul and Score with frozen, LoRA, and full arms at seeds 42 and 43. Every training run completed 12 steps and 48 examples; every eval used 32 rows and the exact val-selected checkpoint.

Noul remained at native K2 and Score at native K5. Each run used 128 train rows, 32 model-selection rows, and 32 eval rows for its type. Exact registered R5 role hashes and cross-role item/group/state-key/normalized-state exclusion passed. Production training-corpus admission remains unaccepted; all results are exploratory.

## Selected checkpoints and metrics

| Run | Seed | Selected step | Selection macro NLL | Eval highlight |
|---|---:|---:|---:|---|
| noul frozen | 42 | 12 | 0.665187575854 | accuracy 0.437500; Bernoulli NLL 0.789747 |
| noul frozen | 43 | 12 | 0.671332678758 | accuracy 0.531250; Bernoulli NLL 0.695298 |
| noul lora | 42 | 12 | 0.665199142881 | accuracy 0.437500; Bernoulli NLL 0.789744 |
| noul lora | 43 | 12 | 0.672739905305 | accuracy 0.468750; Bernoulli NLL 0.693480 |
| noul full | 42 | 6 | 0.747075610794 | accuracy 0.562500; Bernoulli NLL 0.718945 |
| noul full | 43 | 12 | 0.678423179314 | accuracy 0.562500; Bernoulli NLL 0.699871 |
| score frozen | 42 | 0 | 1.69160893187 | RPS 0.152185; level MAE 0.779539; level NLL 1.739110 |
| score frozen | 43 | 12 | 1.45020862296 | RPS 0.107391; level MAE 0.465654; level NLL 1.415254 |
| score lora | 42 | 0 | 1.69160893187 | RPS 0.152185; level MAE 0.779539; level NLL 1.739110 |
| score lora | 43 | 12 | 1.45326700807 | RPS 0.107380; level MAE 0.466833; level NLL 1.414987 |
| score full | 42 | 0 | 1.69160893187 | RPS 0.152185; level MAE 0.779539; level NLL 1.739110 |
| score full | 43 | 0 | 1.52026487887 | RPS 0.118685; level MAE 0.459606; level NLL 1.617444 |

Score frozen, LoRA, and full at seed 42 all selected step 0. Their identical metrics follow from checkpoint identity and are not independent evidence of adaptation improvement. Noul full at seed 42 selected step 6.

## Independent ordinal verification

Six Score eval artifacts were independently recomputed from raw logits and registered option text. RPS, level MAE, canonical/reverse mean level NLL, Brier score, expected levels, and order diagnostics matched the recorded metrics within `1e-12`.

| Score run | Artifact SHA-256 |
|---|---|
| score_frozen_s42_typed | `5137a35d23201ff2d543bfdefbf8030a730a7193f7abd2c64ea84a4fd3abc27d` |
| score_lora_s42_typed | `06bd5fbd8fe9f8b0b6c170abfe2d1c04b2ddd96db0465c824a0d543eb8ad19ba` |
| score_full_s42_typed | `61d46937ad43f64c9bd16713ada53b92b54441225bbb6a86f1b50ae316e2da21` |
| score_frozen_s43_typed | `70f8d31d183c22932257b3b4436db4988af10cba5a4ff75a76d4f29f5a3e4dd3` |
| score_lora_s43_typed | `87c896912be299af937294a7a56e15442bef4fa3aa407b940dfcc5f65dc82483` |
| score_full_s43_typed | `93cb192914ce107c0ce6fd282c893b758db1b0bf83f1520ef1251f37f36c8f6f` |

## Adapted-forward parity

The native bf16 LoRA pilot failed all four rows, with state differences `0.5–0.625` and matching top-1 identities. Artifact SHA-256: `b788ce1428db4ddc5f6112b46ce656685fbb6399ac3e545fe02a53d302b9b392`. This failure is preserved and is not hidden by later conversion runs.

Custom canonical-only diagnostic drivers produced the parity artifacts; the built-in full parity command was not used. Reverse/order diagnostics and the full parity contract were not evaluated. Explicit post-load fp32 conversion pilots passed all four canonical rows for LoRA and full. LoRA artifact SHA-256: `37cd1e67f9976bc75ecdbc2d0412e436f61c6ca4706dbf820a5317cc272ba2ca`; full artifact SHA-256: `d6910c5b87920b09358406c27298a51d72d893149f76a251e23ffed4e669757f`. Maximum state differences were `0.0001010895` and `0.0001449585`, respectively, within the recorded `0.001` tolerance. These conversion results do not clear native bf16 adapted-forward parity. The full fp32 pilot used the step-0 initialization checkpoint, so it is an initialization/conversion pilot, not trained full-arm adaptation evidence. Actual producer sources and raw/registered hashes are registered under `results/next_typed_seed2_parity/provenance/`. The exact dense reference is pinned at `provenance/pinned-reference/model/evaluation/marker_local.py` with SHA-256 `88162dfb00439faceb6fd5ee8bd312304c89a5892f074d73bdced13e00ef9819` from merged PR #444 (`48144f75`). Latest PR base `9be4cca8` has a different `marker_local.py` (`a88eba7d…`), which was not used for these completed artifacts. Checkpoint, dense-reference, and plan hashes are now compared exactly against the selected run and registered eval plan.

## Verification and observability

Before packaging, an independent remote re-read verified every train/eval result hash, canonical payload hash, selected checkpoint, raw prediction hash, native K, selection history, finite log, role exclusion, and tied-embedding hash. All six ordinal artifacts and all three parity artifacts were also re-read and checked.

```bash
python -I results/next_typed_seed2_parity/verify_evidence.py
python -I -O results/next_typed_seed2_parity/verify_evidence.py
```

W&B configuration and credentials were unset at the final remote check, and the trainer has no W&B integration. Local logs and JSONL artifacts are authoritative.

Raw predictions, checkpoints, full logs, and the PID ledger remain private. Public files use private-workspace-relative paths and omit hostnames, operator paths, GPU identifiers, and credentials.

## Producer provenance and assurance scope

The parity records bind the actual custom driver sources and hashes. Only the private `ROOT` assignment was sanitized in the registered copies; producer logic is unchanged. Raw and registered hashes are both recorded in `evidence.json`. The drivers evaluated canonical dense-versus-independent state/logit/top-1 diagnostics for two Noul and two Score rows. They did not evaluate reverse/order diagnostics, Choice, or the built-in full parity contract. Missing raw-row, native-K, producer, or coverage fields now fail the public verifier.
