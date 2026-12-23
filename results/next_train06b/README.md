# Next train06b bounded evidence

Scope: registered R5 roles; production training-corpus admission remains unaccepted. All results are exploratory.

The private experiment workspace holds raw predictions, checkpoints, logs, and the PID ledger. This directory contains a sanitized index, compact summary, and public verifier. Operator paths, hostnames, GPU UUIDs, credentials, datasets, and checkpoints are not committed.

## Verification

```bash
python -I results/next_train06b/verify_evidence.py
```

Expected output: `VERIFIED 12 runs; public hashes, native K, selection history, and internal arithmetic pass`. Explicit checks also run under `python -O`.

The verifier checks public file hashes, run counts, role/subset metadata, per-step arithmetic, and config bindings. It cannot recompute metrics from raw predictions because those files are private. The separate Choice raw recomputation artifact is identified in the config and report.

## Runs

| Run | Type | Seed | Arm | Selected step | Macro NLL | Predictions SHA-256 |
|---|---|---:|---|---:|---:|---|
| frozen_s42 | choice | 42 | frozen | 12 | 1.19713053852 | `e6b8f73da86c9a868bd05a8e10fec44a9bf8bed9db2fd81657b175bb490aa6fe` |
| lora_s42 | choice | 42 | lora | 12 | 1.19006805681 | `0d5e4366e777ef010a0760babbd66cedf7d5020c524ece29c0b221304cb7f6ef` |
| full_s42 | choice | 42 | full | 12 | 1.13410730287 | `88c347041a0b4061714598b00a74fc17af8afbbc37af10b30c6cceb4d489190d` |
| frozen_s43 | choice | 43 | frozen | 12 | 0.681291737594 | `24511cf3a0dd357e0a94023b5a2a444d433c4df37fd3bcf1ca6a71595604aaf1` |
| lora_s43 | choice | 43 | lora | 12 | 0.669601152651 | `7d1d1052614fe8c4082294b549909452c20a025afb7cf6e2ff220b67181580e5` |
| full_s43 | choice | 43 | full | 6 | 0.259999341508 | `5ef75191f1363e24d4ab6fa4db2eccfc65fb8a9abe22ece79f5bea20a2b8e3b1` |
| noul_frozen_s43 | noul | 43 | frozen | 12 | 0.671332678758 | `aac6bd9ff43029c7a6c9814cf175ccaa5601bb3ff4fa88bc0e7c9a0d2234419a` |
| noul_lora_s43 | noul | 43 | lora | 12 | 0.672739905305 | `d781417830615d09876af637507f6aa9f3407c5020d9a6d862ae1065308354ef` |
| noul_full_s43 | noul | 43 | full | 12 | 0.678423179314 | `8ad831b083313db9796240a579d9902668114eb5b2f0e1ae646c4de85602ef43` |
| score_frozen_s43 | score | 43 | frozen | 12 | 1.45020862296 | `121ed726df70be7bac25464bbbdec30de815e97e9f807bc2262a9f0ef74c098e` |
| score_lora_s43 | score | 43 | lora | 12 | 1.45326700807 | `59dee3de09587e3d126971944ed8bc52dfa4d082e6920b798a5eef065075b964` |
| score_full_s43 | score | 43 | full | 0 | 1.52026487887 | `97bff99ab19dcd94e2bdf5008fa8a17050dfdaf77693bdf922c90f3ae23f6051` |

## Gates and limits

- Final-code fp32 parity: PASS, 12 rows, Noul/Choice/Score and Choice K4/5/32/256.
- Memory smoke: PASS for frozen, LoRA, and full, including mixed-task accumulated batches.
- Protected train/model-selection/eval role disjointness: PASS for every run.
- Typed Noul/Score: seed 43 only, native Noul K2 and Score K5, 32 eval rows per type.
- Score full selected step 0 because later checkpoints had higher selection NLL.
- W&B was unset and is not integrated; local JSONL artifacts are authoritative.
- Adapted-forward dense-reference parity and production corpus admission remain unverified.

Canonical/reverse/raw-order score equality is structural for independently encoded candidates remapped to natural indices; it is not independent display-order robustness evidence.
