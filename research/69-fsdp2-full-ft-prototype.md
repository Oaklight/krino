# 69 — FSDP2 full-FT prototype (plain causal LM, tiny smoke only)

Status: prototype implementation and CPU tests `已完成`; bounded 2-GPU tiny
smoke `已验证`; real 4B full-FT correctness/memory/throughput `未开始`;
G3 adoption decision `未确认` (DP remains the default).

Date of the smoke: 2026-12-18. Base during implementation and smoke:
`origin/main` `1b7483e00e71a673caa4bd13e3f4747fdd804daa`; the branch was updated
onto `origin/main` `3346f71` before PR submission (the intervening commits touch
no FSDP2 files). The owner dedicated the training host to Krino and partitioned
GPUs: P2 LoRA owns GPUs 0-3; P1 FSDP2 used only GPUs 4-5 for the tiny smoke.
No bounded/full real-model training was launched and no dataset was modified
or copied.

## Scope and design

The prototype follows `research/65-multigpu-training-plan.md` Phase 3 on the
plain Hugging Face causal LM used by `train_panel2_lora.py --full-ft`; the DP
path remains intact and default behind `--fsdp2`. The flag is refused unless
`--full-ft` and `--world > 1` are set, and `--optimizer-precision bf16-legacy`
is refused with `--fsdp2`.

`model/training/fsdp2.py` provides:

- `promote_trainable_to_fp32(model)`: converts only trainable parameters to
  fp32 in place; frozen parameters are left untouched. Panel-2 calls this
  before the strict `--load-weights` load so an fp32 FSDP2 checkpoint restores
  exact master values (a bf16 checkpoint copies into fp32 with its exact bf16
  values).
- `shard_model(model, device, world_size)`: builds a 1D device mesh,
  applies `fully_shard` to each detected decoder block and then the root with
  `MixedPrecisionPolicy(param_dtype=bfloat16, reduce_dtype=float32,
  output_dtype=bfloat16)`. This is the native PyTorch FSDP2 mechanism: the
  sharded parameters stay fp32 for the optimizer step and AdamW moments are
  fp32 DTensor shards, while forward/backward compute uses bf16 and gradient
  reduction uses fp32. The report records strategy, world size, mesh, sharded
  block count, dtypes, and global/local parameter elements (local shards are
  DTensor `to_local()` counts).
- `full_state_dict(model)` / `load_full_state_dict(model, state_dict)`:
  rank-0 full CPU state-dict gather via `get_model_state_dict` with
  `StateDictOptions(full_state_dict=True, cpu_offload=True)`, and sharded load
  via `set_model_state_dict` with `broadcast_from_rank0=True`. The load helper
  copies the input mapping before calling PyTorch because PyTorch may mutate
  the mapping values to DTensors while loading; without the copy the caller's
  saved full dict was overwritten and mixed Tensor/DTensor comparisons failed.
  Non-rank-0 ranks may receive an empty dict from `full_state_dict`.
- `fsdp2_memory_plan` / `preflight_fsdp2_memory`: a heuristic additional-memory
  plan using 2 bytes/parameter for the bf16->fp32 conversion plus 12 bytes per
  parameter divided by world size for fp32 gradients and two Adam moments, with
  the same default reserve as the DP preflight (`max(4 GiB, 1/3 total)`).
  For 4B parameters at world size 8 this estimates about 13.1 GiB per rank
  (7.5 GiB conversion + 5.6 GiB sharded optimizer state), but this is an
  estimate, not a measured peak. It returns a CPU note without a device check.
- `annotate_optimizer_report`: records `mode: fp32-master`, `fsdp2: true`,
  `sharding: "fsdp2"`, `master_parameter_count`, fp32 state/master dtypes and
  the memory/sharding reports in the existing panel-2 metadata field.

Panel-2 changes:

- `--fsdp2` flag and guards; CUDA device selection is set before process-group
  initialization so the mesh binds to the rank's device.
- Full-FT FSDP2 path skips `load_grads_from_model` (no wrapper is created),
  skips the manual DP `reduce_gradients` call, and lets FSDP2 reduce-scatter
  gradients during backward. `clip_grad_norm_` and native AdamW operate on
  fp32 DTensor parameters; the existing LR warmup updates `param_groups`.
- Bucket prewarm is skipped under `--fsdp2` because per-rank prewarm shapes can
  otherwise differ and mismatch FSDP2 collectives; the payload records
  `prewarm_skipped_fsdp2`.
- Validation forwards are synchronized across ranks to the global maximum row
  count using an ignored dummy-row forward, because FSDP2 all-gathers inside
  every forward and validation shards can have unequal lengths. Rank-0-only
  JevBench forwards are skipped under FSDP2 and explicitly recorded as skipped
  in periodic checkpoints and the final payload.
- Rank-0 full checkpoints gather the full state via `full_state_dict` on every
  rank before rank 0 writes `weights.pt`; the payload records the checkpoint
  format/dtype. Existing weights-only resume remains fresh AdamW; an FSDP2
  checkpoint is fp32 and therefore larger than the bf16 DP checkpoint.

## Measured results

### CPU 2-rank gloo tests

Command on the training interpreter with CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest   tests/test_fsdp2_training.py tests/test_panel2_lora_rows.py -q
# 101 passed, 1 skipped, 1 warning in 9.53s
```

The skipped test is the CUDA-only smoke. The warning is the pre-existing
panel-2 `float(loss_of(row))` warning. `tests/test_fsdp2_training.py` covers:
memory plan arithmetic, fp32 promotion leaving frozen params untouched,
optimizer report annotation, two-process gloo FSDP2 vs single-rank DP
bf16-model + fp32-master parity, fp32 optimizer state dtypes, local shard
reduction, rank-0 full-state checkpoint round-trip, and the CUDA smoke.
`tests/test_panel2_lora_rows.py` adds the `--fsdp2` guard tests and a fake
2-rank full-FT main path that verifies no manual `reduce_gradients` call,
fp32-master/vs-sharding metadata, periodic/final checkpoint metadata, and
`weights_format`/`weights_dtype`.

### Bounded 2-GPU tiny smoke

Allocated GPUs 4-5 were checked idle before launch. Command shape:

```bash
CUDA_VISIBLE_DEVICES=4,5 KRINO_FSDP2_SMOKE_OUT=/tmp/fsdp2_smoke.json   python -m pytest tests/test_fsdp2_training.py::test_two_gpu_fsdp2_tiny_smoke -q -s
```

- Start UTC: `2026-12-18T09:51:05Z`; end UTC: `2026-12-18T09:51:21Z`
- Wall time: 15 s (pytest reported 13.98 s), 2 GPUs = 0.0083 GPU-hours.
- GPUs 4-5 returned to idle (4 MiB, 0% utilization); GPUs 0-3 were not touched
  and all GPUs were idle at end.
- Model: tiny 2-layer linear causal-LM fixture, 171 trainable parameters,
  world size 2, bf16 model converted to fp32 masters before sharding, one
  optimizer step with clip threshold 1.0, lr 0.05, wd 0.01. This is a smoke of
  the FSDP2 plumbing, not a 4B performance measurement.
- FSDP2 vs single-rank DP fp32-master reference (same seed and global input):
  - loss: 1.3128904104232788 vs DP 1.3128904104232788, difference `0.0`
  - pre-clip grad norm: 0.6903089284896851, difference `5.96e-08`
  - max absolute parameter difference after the step: `9.52e-4` (bf16 compute
    tolerance; loss/grad norm matched exactly)
- Sharding: local parameter elements per rank `90` and `81` vs global `171`
  (the uneven split is expected for 2D linear parameters).
- Per-rank peak memory: allocated `0.06349 GiB`, reserved `0.06836 GiB` each;
  these numbers are dominated by tiny-model allocations and are not a 4B
  static-memory or activation-peak measurement.
- Step wall time: `4.11 s` / `4.18 s` per rank, including first CUDA
  initialization in this tiny smoke; not a steady-state throughput number.
- Optimizer state dtypes: `torch.float32` on both ranks.
- Checkpoint: rank-0 full `full_state_dict` gather saved, reloaded into a
  fresh sharded model with `load_full_state_dict`, and re-gathered; round-trip
  equality `true` on both ranks.
- Preflight: `ok: true` on both ranks with `reserve_gib=1.0` for the tiny
  fixture.

## Gate G3 status

- Tiny-fixture correctness parity: `已验证` within the stated tiny tolerances
  (loss/grad norm exact, parameter delta at bf16 magnitude).
- Tiny-fixture checkpoint write/read round-trip: `已验证`.
- 4B full-FT per-GPU peak memory and throughput: `未开始` / `未确认`; no real
  4B training, no 4B benchmark and no steady-state throughput measurement was
  run. The 13.1 GiB/rank planning estimate is not evidence of fit.
- Decision: keep the DP path as default and do not adopt FSDP2 yet. The
  prototype is ready for a separately authorized bounded 4B smoke; adoption
  remains gated on that measurement.

## Limitations and follow-ups

- `full_state_dict` returns a full dict only on rank 0; non-rank-0 ranks must
  call the collective but should not use their (possibly empty) return value.
  The prototype's rank-0 checkpoint file is fp32 (roughly 16 GB for 4B vs
  ~8.8 GB for the bf16 DP weights), and resume remains fresh AdamW
  (optimizer state is not checkpointed).
- JevBench and per-rank-only evaluation paths are skipped/not run under
  FSDP2 in this prototype. Validation is padded to equal forward counts with
  ignored dummy-row forwards, which costs extra forwards when shards differ.
- Bucket prewarm is skipped under `--fsdp2`; no bucket/prefetch tuning is
  implemented.
- The memory plan is a heuristic and uses the default reserve; an operator can
  override the reserve just as on the DP path. It does not measure activation
  memory.
- No NCCL topology/HSDP/sharding-degree tuning; the prototype uses a 1D mesh
  across all ranks. No full 4B run was launched.
- The prototype tests use gloo CPU and a tiny 2-GPU CUDA fixture; a real HF
  Qwen3-Reranker-4B model path is still `未验证`.

## Files changed

- `model/training/fsdp2.py` (new)
- `model/scripts/train_panel2_lora.py`
- `tests/test_fsdp2_training.py` (new)
- `tests/test_panel2_lora_rows.py`
- `model/docs/training-runbook.md`
- `model/docs/training-observability.md`
- `research/69-fsdp2-full-ft-prototype.md` (this note)
