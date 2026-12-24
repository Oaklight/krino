# Larger batched native shared-prefix training and matched GPU benchmark (2026-12-24)

Status: exploratory larger matched pilot with batched execution. Registered R5
train/model-selection/eval roles were used; production training-corpus
admission remains unaccepted. No clean-data, licence, calibration, P2, or
JevBench acceptance claim is made.

Protocol: Qwen3-0.6B, bf16, Choice, `execution=batched`, item micro-batch 4,
row batch 32, 512 steps, batch 4 examples per step (2048 examples), 512 train
rows in the pool, 128 model-selection rows per type, 128 eval rows per type,
`n_perm=2`, selection evaluation every 32 steps. Checkpoints are selected on
model-selection macro NLL only; the eval plan is never used for selection.
Twelve runs cover frozen/LoRA/full x seed 42/43 x dense/shared-prefix.

Implementation: `model/scripts/train_candidate_local_matched.py` at commit
559bd4e3, SHA-256 `daacdd0c85fe7cc1258eb91dfe86b02a398b545d5de1e2d95ad3bc66c32ccda2`.
The exact copy is archived under `results/shared_prefix_native_implementation_daacdd0c/`.

All 12 training and 12 evaluation processes returned rc 0. Each training run
completed 512 steps and 2048 examples; each selected checkpoint was present in
the private run tree and its recorded SHA-256 matched the saved tensor file.
W&B was unset and the trainer has no W&B integration; local JSONL artifacts
are authoritative. No run failed, so none was restarted. The private PID
ledger holds 24 START/END pairs with matching PIDs.

Files:

- `evidence.json` — sanitized run index, execution fields, throughput, VRAM,
  metrics, recomputation deltas, per-order reverse/random diagnostics, both
  benchmark artifacts, the archived benchmark script hash, and the sanitized
  PID ledger. Schema v2 reconciles per-cell and aggregate order metrics.
- `summary.json` — compact per-run and benchmark summary.
- `bench_candidate_local_batched.py` — exact archived benchmark entry point;
  its SHA-256 is bound in the evidence and summary.
- `bench_frozen.json` — 36-row matched benchmark, frozen arm, K=4/32/256,
  per-item vs batched at row batch 16/32, eval and training-style passes.
- `bench_lora_k4_32.json` — 24-row matched benchmark, LoRA arm, K=4/32.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

```bash
python -I results/shared_prefix_native_larger_batched_20261224/verify_evidence.py
python -I -O results/shared_prefix_native_larger_batched_20261224/verify_evidence.py
```

## Headline observations

- Batched shared-prefix training cuts per-item prefix serialization: at K=256
  the frozen benchmark is 5.02x faster than per-item shared execution and
  3.62x faster than batched dense (2.279 s vs 8.257 s), with 3.34 GiB vs
  5.19 GiB peak device memory.
- The batched dense matched control is 1.29-1.38x faster than per-item dense;
  it starts with lower wall time than shared at small K and approaches the
  shared time as K grows.
- Batched bf16 logits differ from per-item logits by up to 0.112 (dense) and
  0.125 (shared) at K=256; the benchmark records these deltas and gates
  nothing on bitwise equality. Benchmarks use one backward per item after
  summing orders, matched loss normalization, synthetic distractors, and the
  archived public script hash.
- LoRA K=32 batched dense memory reaches 79.49 GiB while shared stays at
  15.62 GiB; the larger training runs used the native-K training mix and
  stayed within device memory.
- Training wall time at 512 steps: shared is 6.9-8.7% slower for frozen,
  0.4-2.9% slower for LoRA, and 15.9-16.2% faster for full. Training peak
  memory is lower for shared frozen (2.8 vs 3.9 GiB), higher for shared LoRA
  (5.8-6.4 vs 4.1-4.3 GiB) and shared full (19.2-20.7 vs 9.8-9.9 GiB).
- Shared-prefix eval order scores are exactly equal (max abs diff 0, no
  prediction flips) in all 6 shared runs; dense matched controls show max
  order diff 0.157-0.547 with 1-13 flips per run.
- Accuracy and selection NLL are mixed across arms and seeds; this pilot does
  not establish an accuracy advantage for either representation.
