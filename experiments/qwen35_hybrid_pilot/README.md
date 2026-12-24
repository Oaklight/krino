# Qwen3.5-0.8B text-only hybrid architecture pilot (exploratory)

Read-only architecture inspection plus a bounded dense-vs-branch pilot on
`Qwen/Qwen3.5-0.8B-Base` revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.

## Scope

- Text-only inputs. No vision tower is loaded or called and no image data is
  read.
- Reuses the R5 eval-role Choice/Noul/Score plan and the R5 train-role option
  inventory for distractors. The registered plan SHA-256 values are checked
  before loading.
- Bounded: 16 eval rows per type, one assigned GPU slot, no training, no
  claims. It does not displace primary Qwen3 native runs; the operator checked
  GPU processes and the shared host ledger before each launch, used an idle
  slot, and released it when the process exited.
- No data generation was required, so no `nemochonk-flash` call was made.

## Files

| File | Purpose |
|---|---|
| `inspect_arch.py` | Real-weight inspection: layer layout, cache state shapes, fork isolation, local positions, differentiable-backward check |
| `pilot.py` | Matched dense control, shared-prefix forked branch, and shipped `RawReranker._score_option` on the R5 eval subset across K |

Artifacts are under `results/qwen35_hybrid_pilot/`:
`arch.json`, `pilot_public.json`, `summary.json`, `verify_evidence.py`.
The full private run record (device name, absolute paths, PID, measured peak
device memory) stays on the operator host. Public files omit hostnames,
operator paths, PIDs, device identifiers and measured peak device memory; the
model-derived per-row cache state sizes are reported.

## Commands (operator GPU host)

```bash
# Architecture inspection
python experiments/qwen35_hybrid_pilot/inspect_arch.py \
  --out results/qwen35_hybrid_pilot/arch.json

# Bounded pilot (16 rows/type, choice K grid native/4/32/256)
python experiments/qwen35_hybrid_pilot/pilot.py \
  --eval-plan <r5_eval_plan.jsonl> --train-plan <r5_train_plan.jsonl> \
  --per-type 16 --ks native,4,32,256 --device cuda:N \
  --out-private <private.json> --out-public <pilot_public.json>

# Recompute aggregates from the per-item probability arrays
python -I results/qwen35_hybrid_pilot/verify_evidence.py results/qwen35_hybrid_pilot
```

## Arms

- `dense`: one full forward per candidate with `use_cache=False`, no cache and
  no sharing. The prefix and suffix use the same padding buckets (including the
  branch's 64-token suffix floor), mask and float32 two-token readout as the
  branch, so prompt shape is matched.
- `branch`: one prefix forward, one forked GDN cache per eight-row group, one
  batched suffix forward per group. This is the shipped shared-prefix path.
- `shipped`: the existing `RawReranker._score_option` (model-dtype `lm_head`)
  on the pilot's stable labels and unpadded prompts, run at native K only.
  Reported for context as a re-labelled raw-reranker probe, not the registered
  baseline; its readout and prompt shape differ by design.
- Both arms are warmed on the first item's exact shapes before the timed pass.

## Tests

The new helper test and the existing hybrid CPU tests run on the reference
kernel path. In the fused-kernel environment (`fla` + `causal_conv1d`
installed) the tiny-model CPU tests take the fused CUDA path and fail because
the tensors are on CPU; that is an environment path, independent of this
change. The pilot itself ran in the fused environment.

```bash
# reference-kernel environment
python -m pytest tests/test_qwen35_hybrid_pilot.py tests/test_hybrid_prefix.py \
  tests/test_marker_hybrid_cache.py tests/test_logit_scorer_hybrid.py \
  tests/test_qwen35_loading.py -q
# 55 passed, 1 skipped
```
