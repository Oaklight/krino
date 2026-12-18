# 69 — FSDP2 full-FT prototype (plain causal LM, 4B world=4 one-step smoke)

Status: prototype implementation and CPU tests `已完成`; bounded 2-GPU tiny
smoke and bounded 4B world=4 one-step FSDP2/DP/checkpoint smoke `已验证`;
steady-state 4B throughput and full-FT convergence `未验证`; G3 adoption
decision: keep DP as default and do not adopt FSDP2 yet.

Dates of the smokes: 2026-12-18. Prototype code merged in PR #413 (merge
commit `d1e3b57797442d9b7284cb928c2f1d7a51ca4c52` on `origin/main`); this
result note was prepared on top of `origin/main` `f52676b`. The owner
dedicated the training host to Krino and partitioned GPUs: P2 LoRA owned GPUs
0-3; P1 FSDP2 used only GPUs 4-7 for the 4B smoke (GPUs 4-5 for the earlier
tiny smoke, single GPU 4 for the DP comparator). No unbounded or
full 4B training was launched and no dataset was modified or copied.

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
  (7.5 GiB conversion + 5.6 GiB sharded optimizer state); this is an estimate,
  not a measured peak. It returns a CPU note without a device check.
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

Command with CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest \
  tests/test_fsdp2_training.py tests/test_panel2_lora_rows.py -q
# 101 passed, 1 skipped, 1 warning in 9.53s
```

The skipped test is the CUDA-only tiny smoke. The warning is the pre-existing
panel-2 `float(loss_of(row))` warning. `tests/test_fsdp2_training.py` covers:
memory plan arithmetic, fp32 promotion leaving frozen params untouched,
optimizer report annotation, two-process gloo FSDP2 vs single-rank DP
bf16-model + fp32-master parity, fp32 optimizer state dtypes, local shard
reduction, rank-0 full-state checkpoint round-trip, and the CUDA tiny smoke.
`tests/test_panel2_lora_rows.py` adds the `--fsdp2` guard tests and a fake
2-rank full-FT main path that verifies no manual `reduce_gradients` call,
fp32-master/vs-sharding metadata, periodic/final checkpoint metadata, and
`weights_format`/`weights_dtype`.

### Bounded 2-GPU tiny smoke (earlier, GPUs 4-5)

GPUs 4-5 were checked idle before launch:

```bash
CUDA_VISIBLE_DEVICES=4,5 KRINO_FSDP2_SMOKE_OUT=/tmp/fsdp2_smoke.json \
  python -m pytest tests/test_fsdp2_training.py::test_two_gpu_fsdp2_tiny_smoke -q -s
```

- Start UTC `2026-12-18T09:51:05Z`; end UTC `2026-12-18T09:51:21Z`;
  wall 15 s; 2 GPUs = 0.0083 GPU-hours.
- Tiny 2-layer linear causal-LM fixture, 171 trainable parameters, world 2,
  bf16 model converted to fp32 masters before sharding, one optimizer step,
  clip 1.0, lr 0.05, wd 0.01.
- FSDP2 vs single-rank DP fp32-master reference: loss
  `1.3128904104232788` vs `1.3128904104232788` (difference `0.0`); pre-clip
  grad norm `0.6903089284896851` (difference `5.96e-08`); max absolute
  post-step parameter difference `9.52e-4`.
- Optimizer state dtype `torch.float32` on both ranks; rank-0 full
  checkpoint write/load/re-gather round-trip equality `true`.

### Bounded 4B world=4 one-step smoke (GPUs 4-7)

Model: cached `Qwen/Qwen3-Reranker-4B`, `Qwen3ForCausalLM`, 36 decoder layers,
`4,021,784,576` trainable elements and `4,410,057,216` state-dict elements in
399 keys. Fixture: synthetic 4-row internal-train plan, 2 choice options per
row, 25 tokens per row (100 global tokens), global batch 4 rows, lr `1e-5`,
seed 42, `--gradient-checkpointing`, `--optimizer-precision fp32-master`,
`--plan-unpermuted-noul`, `--max-row-tokens 512`, `--frozen-loss-sample 1`,
`--no-stop-on-loss-rise`, `--phase-profile 1`, `--log-every 1`,
`--eval-every 0`. Four separate bounded jobs were run; the first two used
world size 4 (`--fsdp2`), the comparator used one GPU DP, and the last was an
FSDP2 eval-only load/save round-trip. All GPU jobs ran only on GPUs 4-7; the
DP comparator ran only on GPU 4 (with an explicit
`--optimizer-memory-reserve-gib 1` because the default reserve blocks single-GPU
4B preflight). All GPUs 0-7 were idle after the jobs ended at
`2026-12-18T11:17:40Z`; GPUs 4-7 were released.

| Job (UTC start-end) | Devices / wall | Peak memory | Loss / grad norm | Step time | GPU-h |
| --- | --- | --- | --- | --- | --- |
| FSDP2 world=4, no checkpoint save | 4 GPUs, 25 s (11:08:54-11:09:19Z) | 18.88234 GiB/rank | `0.12692804634571075` / `63.21623229980469` | 2.29 s | 0.0278 |
| FSDP2 world=4, `--save-weights` | 4 GPUs, 73 s (11:11:21-11:12:34Z) | 18.88234 GiB/rank | `0.12692804634571075` / `63.21623229980469` | 2.381-2.383 s/rank | 0.0811 |
| DP fp32-master, 1 GPU comparator | 1 GPU, 29 s (11:13:50-11:14:19Z) | 83.01631 GiB | `0.12692804634571075` / `63.21623229980469` | 1.945 s | 0.0081 |
| FSDP2 eval-only checkpoint round-trip | 4 GPUs, 107 s (11:15:53-11:17:40Z) | 35.40235 GiB/rank | no step (`steps_run 0`) | n/a | 0.1189 |

Total measured GPU-hours across the four jobs: `0.2359`. Evaluation was
accuracy `1.0` (`1/1` each FSDP2 rank; `4/4` in the DP comparator); validation
was fixture-scale, not a benchmark result.

Processes and artifact hashes (training-host temporary run artifacts under
`/tmp/fsdp2_4b_*`; logs and checkpoints are not committed):

| Job | timeout PID / child PID | Log sha256 | Output dir |
| --- | --- | --- | --- |
| FSDP2 no-save | `4083610` / `4083611` | `4301a7a37c86876fd07ab386aeb69ff1707868fa745c0cb0a4e62225b4f184bf` | `fsdp2_4b_smoke_out/` |
| FSDP2 save | `4087167` / `4087168` | `a7111ca1744f96b85abe1a034b67da825a4808a92d4f353f2d4ec3ba8b62c9b0` | `fsdp2_4b_smoke_ckpt/` |
| DP comparator | `4097458` / `4097459` | `2b35cddf0b14fb41b4b58efd3c24166d763ffc8a1259c4722a73d6e9debe9391` | `fsdp2_4b_dp/` |
| FSDP2 round-trip | `4099685` / `4099686` | `c7e32bef655b09b3c09cfc9521b1a459bb8cd0ef7a07d8c1d2ceabbd759e08b8` | `fsdp2_4b_rt/` |

Checkpoint and comparison measurements:

- FSDP2 `weights.pt`: `17,640,359,013` bytes, `weights_format`
  `fsdp2_full_state_dict`, `weights_dtype` `float32`, sha256
  `390c798eb0c6f27fe1e12df4e7b2fb92be8eafb8309aa2cafc9f0d9c4b2a32cf`.
  All four ranks reported optimizer state dtype `torch.float32`.
- DP `weights.pt`: `8,820,243,153` bytes, sha256
  `a4ace81a1657f06fde8171663c25624336c68ab117578d6dc4e4974b9189aef1`.
- FSDP2 round-trip: loaded sha256 equals saved sha256
  `390c798eb0c6f27fe1e12df4e7b2fb92be8eafb8309aa2cafc9f0d9c4b2a32cf`, and
  the eval-only re-saved `weights.pt` has the identical sha256 and byte size.
  Peak memory during eval-only load was `35.40235 GiB/rank`, higher than the
  training step because the full fp32 state dict is loaded before sharding.
- CPU comparison (CUDA hidden) of all 399 state-dict keys: FSDP2 full state is
  float32, DP state is bfloat16; `roundtrip_exact_equal: true`; max absolute
  parameter difference between FSDP2 fp32 masters and DP bf16 weights is
  `1.33514404296875e-05` (mean `7.137803595075686e-06`, worst key
  `model.layers.33.input_layernorm.weight`). After casting FSDP2 fp32 state
  to bf16, all `399/399` keys exactly equal the DP bf16 weights. Loss and
  pre-clip grad norm were identical between the two paths on the same fixture
  and seed.
- Phase profile (rank 0, second FSDP2 save run): tokenise `0.000504 s`,
  forward `0.098122 s`, backward `1.33933 s`, allreduce `0`, clip `0.18678 s`,
  optimizer `0.65665 s`. FSDP2 on this tiny 4-row fixture was slower per step
  than the DP comparator (`2.383 s` vs `1.945 s`); this is a single-step
  fixture timing with first-step/CUDA/checkpoint effects, not a steady-state
  throughput measurement and not evidence for or against scaling at larger
  batches or sequences.

## Gate G3 status

- Tiny-fixture correctness parity: `已验证` within the stated tiny tolerances
  (loss/grad norm exact, parameter delta at bf16 magnitude).
- 4B world=4 one-step paired correctness parity: `已验证` on the synthetic
  4-row fixture (identical loss and grad norm; all 399 keys exact after
  casting the FSDP2 fp32 masters to bf16; fp32-vs-bf16 max diff `1.34e-5`).
- 4B per-GPU memory: `已验证` on the fixture step: FSDP2 peak
  `18.88234 GiB/rank` on 4 GPUs vs DP `83.01631 GiB` on 1 GPU (about 4.4x
  lower per GPU). This is measured on a tiny activation fixture; a real
  long-sequence/job batch peak is `未验证`.
- 4B checkpoint write and eval-only round-trip: `已验证` (exact sha256 match;
  load peak `35.40235 GiB/rank`).
- 4B steady-state throughput, long-run training, convergence, and real-data
  peak memory: `未验证`; no long or unbounded training was launched.
- Decision: keep the DP path as default and do not adopt FSDP2 yet. The
  measured one-step 4B parity, memory reduction, and fp32 checkpoint round-trip
  pass on the bounded fixture, but throughput is slower on this tiny fixture
  and steady-state scaling is unmeasured.

## Limitations and follow-ups

- `full_state_dict` returns a full dict only on rank 0; non-rank-0 ranks must
  call the collective but should not use their (possibly empty) return value.
  The rank-0 checkpoint file is fp32 (`17,640,359,013` bytes for 4B vs
  `8,820,243,153` bytes for the bf16 DP weights), and resume remains fresh
  AdamW (optimizer state is not checkpointed).
- JevBench and per-rank-only evaluation paths are skipped/not run under
  FSDP2 in this prototype. Validation is padded to equal forward counts with
  ignored dummy-row forwards, which costs extra forwards when shards differ.
- Bucket prewarm is skipped under `--fsdp2`; no bucket/prefetch tuning is
  implemented.
- The memory plan is a heuristic and uses the default reserve; an operator can
  override the reserve just as on the DP path. It does not measure activation
  memory.
- No NCCL topology/HSDP/sharding-degree tuning; the prototype uses a 1D mesh
  across all ranks. The measured 4B run is a single step on a 4-row synthetic
  fixture, not full-FT convergence or steady-state throughput.
- The DP comparator used an explicit reserve override
  (`--optimizer-memory-reserve-gib 1`) on one GPU; that was an operator
  decision for the bounded smoke, not a change to the default preflight.

## Files changed

- `model/training/fsdp2.py` (new)
- `model/scripts/train_panel2_lora.py`
- `tests/test_fsdp2_training.py` (new)
- `tests/test_panel2_lora_rows.py`
- `model/docs/training-runbook.md`
- `model/docs/training-observability.md`
- `research/69-fsdp2-full-ft-prototype.md` (this note)
