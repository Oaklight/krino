# 60 — Multi-GPU training efficiency audit and phased plan — 2026-12-17

**Status:** read-only code and host audit `已完成`; multi-GPU benchmark matrix `未开始` (not run while the GPU correctness smoke test is active); plan and acceptance gates `已完成`; no training run launched, no dataset copied, no file owned by another agent changed.

**Scope:** existing Krino training code (`model/training/`, `model/scripts/train*.py`, `model/src/`), current single- and multi-GPU paths, the designated 8-GPU training host and the designated CPU data host (read-only inspection only), and a phased plan for DDP, FSDP2, TP and PP. Hostnames, absolute operator paths and hardware serial details are deliberately omitted; the host facts below are from read-only inspection and are not a public hardware inventory.

**Evidence classes used below:**

- **[observed]** — read from a live command output or a committed artifact in this checkout.
- **[recorded]** — stated in a research note whose run artifacts are host-only and uncommitted; treated as a historical record, not independently verified here.
- **[code-read]** — read directly from the current source; runtime effect not measured.
- **[hypothetical]** — an estimate or expectation that has not run; every gate exists to test it before it is relied on.

## 0. Answer in one paragraph

For the current Krino workloads the 4B models fit on one 95.8 GB GPU in every configuration that trains heads or LoRA adapters (static weights 7.54 GiB in bf16; observed head/LoRA peaks are far below the card), so single-GPU memory is sufficient and weight sharding is unnecessary for those paths. Full fine-tuning of the 4B reranker is the exception: it already reaches 83.84 GiB peak on one card at the 4,096-token cap with activation checkpointing, leaving about 10 GiB headroom, and data-parallel replication does not lower that per-card peak because weights, gradients, optimizer state and one-row activations are replicated. The bigger efficiency losses are not GPU count: the panel-2 trainer computes full-vocabulary logits over every token (`[B, T, vocab]`) although only the last position's K option-code logits are used, full fine-tuning keeps Adam moments in bf16 instead of fp32 master weights, tokenisation runs on the step critical path, and gradient all-reduce is exposed rather than overlapped. Do Phase 1 single-GPU and instrumentation work first, then measure 1/2/4/8-GPU scaling with the existing manual data-parallel path, and consider FSDP2 only if full-FT memory or sequence length cannot meet the gate. TP and PP have no current use case on eight 95 GB GPUs for a 4B model.

## 1. Constraints observed during this audit

- The GPU correctness smoke test was observed running on the training host during the audit window (a `model.scripts.smoke_training_correctness --output ... --wandb-offline` process on GPU 0; GPU 0 showed about 821 MiB allocated, the other seven GPUs 4 MiB and 0% utilization). No GPU profiling, benchmark, or training command was launched by this audit. All host inspection was read-only (`nvidia-smi`, `ps`, `mount`, `ls`, `df`, `proc` reads).
- No dataset was copied to the workstation. The data-governance agent's read-only search processes were observed on the CPU host and were not touched.
- The shared NFS data volume is mounted on the CPU host, not on the GPU host. The GPU host has its own local data copies (`canonical` 16 GB, `runs` 66 GB) and mounts two separate radiology NFS volumes; it has no shared-volume mount. Any staging decision belongs to the data-governance workstream; this note only records the topology.

## 2. Host and interconnect facts on the 8-GPU training node

All facts in this table are **[observed]** from read-only commands unless marked otherwise.

| Item | Observation | Implication for training |
| --- | --- | --- |
| GPUs | 8 × NVIDIA H100 NVL, 95,830 MiB (about 93.6 GiB) per GPU, driver 615.71.09 | One card holds the current LoRA/head models; full-FT 4B is close to the ceiling |
| Topology | Four 2-GPU NVLink pairs: GPU 0-1, 2-3, 4-5, 6-7 (`NV12`); between pairs `NODE` within a socket, `SYS` across sockets | 2-rank all-reduce can stay on one NVLink pair; 4 ranks cross a host bridge; 8 ranks cross the inter-socket link. Scaling past 2 GPUs is not NVLink-switched like an 8-GPU HGX node |
| NUMA / CPU | 2 sockets, 2 NUMA nodes, AMD EPYC 9654, 384 hardware threads total; GPUs 0-3 on NUMA 0, GPUs 4-7 on NUMA 1 | Pin each rank and any data workers to the socket of its GPU; unpinned CPU tokenisation can cross sockets |
| Host RAM | 1,511 GiB total, about 980 GiB free at inspection | Enough for in-memory JSONL loading by 8 ranks; 8 × multi-GB plans can still add up |
| NICs | Two `mlx5_0`/`mlx5_1` NICs, connected `SYS` to GPU 0-5 and `NODE` to GPU 6-7 | NCCL single-node collectives travel the GPU interconnect; NIC placement is only relevant if multi-node is added |
| Local filesystem | `/home` ext4 10 TB (2.8 TB used); `/tmp` on the 1.8 TB root disk; local canonical data 16 GB and run outputs 66 GB | Training data can be read locally; no per-step network dependency in that case |
| NFS on GPU host | Two radiology NFSv4.2 mounts with 64 KiB rsize/wsize; no shared ml_lab mount; `/nfs` does not exist | Do not assume the CPU-host shared data path exists on the GPU host |
| NFS on CPU host | Shared ml_lab NFSv4.2 mount with 1 MiB rsize/wsize; Krino data tree about 260 MB (`data/benchmarks`, synthetic 43 MB, largest JSONL files about 43 MB) | Startup copies are cheap relative to training; the governance owner decides staging, not this note |
| Occupancy at inspection | GPUs idle except the smoke process on GPU 0 | Host is available after the smoke agent releases it, subject to approval |

**[code-read] No NCCL environment tuning is set in the repository launch scripts or code.** `torch.distributed.init_process_group` is called with the default backend (`nccl` on CUDA) and default timeout; no `NCCL_ALGO`, `NCCL_PROTO`, `CUDA_DEVICE_MAX_CONNECTIONS`, rank-to-GPU reordering, or explicit timeout option is present. The actual NCCL version and measured collective bandwidth are **[unverified]**.

## 3. Current single- vs multi-GPU code paths

| Trainer | Entry | Multi-GPU support | Sharding / sampler | Gradient sync | Checkpoints / logging |
| --- | --- | --- | --- | --- | --- |
| Frozen-backbone head training | `model/scripts/train_multitask.py` → `model/training/supervised.py` | `torchrun` env (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`); `init_process_group` sets device then NCCL/gloo **[code-read]** | Sampler runs on every rank over the full item list; `k_augment` runs before sharding; `shard()` is a stride slice padded to equal length (`model/training/sharding.py`) | Custom `average_gradients()`: flat concatenation per grad dtype, one `all_reduce(SUM)` divided by world size; one extra `any_rank_true` all-reduce per step **[code-read]** | Rank 0 logs and writes `best_heads.pt` + `training_state.pt`; non-zero ranks silence stdout **[code-read]** |
| Panel-2 code readout (LoRA or full-FT) | `model/scripts/train_panel2_lora.py` | `--world/--rank` + env; `dist.init_process_group("nccl")` before `set_device` **[code-read]** | Plan bytes read once per rank and digest agreed by `all_gather_object`; `step_plan` derives one step count for all ranks; default stride shard, optional `--balance-rows` length deal or `--bucket-tokens` cost deal **[code-read]** | Own `reduce_gradients()`: bucket by dtype and 64 MB default size, `all_reduce(SUM)`/world per bucket **[code-read]** | Per-rank outputs (metrics JSONL, checkpoint eval shard, phase profile); rank 0 writes 8.8 GB full weights; Adam state not saved **[code-read][recorded]** |
| Judgement readout | `model/scripts/train_judgement.py` | Uses `distributed.init_process_group()` and `_batch_shard` over a shared shuffled order **[code-read]** | Fixed per-rank `batch_rows`; every global batch is sliced across ranks | Calls the shared `distributed.average_gradients()` then clips; `reduce_step` all-reduces stats **[code-read]** | Rank 0 writes metrics/provenance **[code-read]** |
| Listwise / residual / pairwise / calibrated / set-head / judgement-head / `train.py` | `model/scripts/train_*.py` | Single process only (`world_size: 1` recorded) **[code-read]** | One process | None | Local files |

**[code-read] No DDP wrapper, FSDP1/FSDP2, tensor parallelism, pipeline parallelism, `no_sync`, or `torch.distributed.tensor` exists anywhere in the repository.** `model/training/distributed.py` states that DDP cannot wrap `DecisionModel` because the loop calls `forward_noul`, `forward_choice` and `forward_score`, which bypass `DDP.forward` and its gradient reducer. The current design is therefore a manual gradient-averaging data-parallel loop.

## 4. Global batch, loss weighting and distributed correctness

### 4.1 `train_multitask` / `supervised.train_epoch`

- **[code-read]** One optimizer step consumes exactly `accumulation_steps` positions (`supervised.py` step loop); `batch_backbone` only groups forwards inside that step. Fixes from research/59 are in the current tree (`research/59-training-correctness-fixes.md` `[observed]`).
- **[code-read]** Global batch rows = `world_size × accumulation_steps`. Each rank divides each position loss by its local step size, then `average_gradients` takes the mean of rank-local means. This equals the global item mean only when every rank has the same divisor and the same number of valid items in the step.
- **[code-read] Caveat 1 — skipped rows and all-masked windows.** `any_rank_true` makes all ranks skip or step together. When at least one rank has a valid item, a rank whose positions were all skipped still contributes a zero gradient; its missing items are counted as zero rather than removed from the global denominator. With equal position counts per rank the gradient is `sum(rank valid gradients)/ (world × accumulation_steps)`, which dilutes the mean when a rank contributes none.
- **[code-read] Caveat 2 — uncertainty weighting.** `_apply_uncertainty_weight` divides by the per-rank count of scored items of each type in the local step, and the `log_var / 2` regularizer is added once per active type per rank. After cross-rank averaging, the data term is an average of rank-local per-type means, not a global per-type mean, when type counts differ across ranks. Type-balanced sampling makes counts close but not guaranteed equal after skips.
- **[code-read] Caveat 3 — padding duplication.** `shard()` repeats item 0 on shorter ranks so step counts match. With `epoch_size` divisible by world size (for example 15,000 / 8) there is no duplication; for arbitrary row counts up to `world_size - 1` extra item-steps per epoch are trained and the same padding is applied to the eval shard, so merged eval counts can exceed the unique eval set by up to `world_size - 1`. This is documented in `model/training/sharding.py`; it is a correctness caveat, not a deadlock.
- **[code-read] Loss weighting:** noul BCE, choice CE, score CE/RPS, teacher KL; `batch_backbone` grouping routes augmented noul through choice; best-checkpoint selection uses `mean_objective_loss` with fallback to `mean_loss` (research/59). The logged per-step loss and `step_callback` run only on rank 0 and carry rank-0 `samples`/`tokens`; epoch `train_stats` are item-weighted across ranks by `gather_train_stats`. `train_multitask.py` does not pass `token_counts`, so step records have no token throughput on this path **[code-read]**.

### 4.2 Panel-2 trainer

- **[code-read]** `step_plan(n_rows, world, batch_rows)` computes one step count from the plan total; `batch_indices()` wraps modulo shard length, repeating early rows on short shards (documented). `--balance-rows` and `--bucket-tokens` re-deal each step's union rows across ranks, but the loss divisor is fixed at the nominal `batch_rows` per rank, so the step's gradient is invariant to which rank holds which row (pinned by tests in the tree). Global rows per step = `world × batch_rows`; there is no accumulation-steps flag.
- **[code-read]** Under `--full-ft` the loss is summed row terms over the nominal divisor; gradient reduction is bucketed and divided by world size. Ranks must all take the same number of steps; failure paths abort all ranks through `abort_if_any_failed`.
- **[code-read] Caveat — reduction precision.** Full-FT parameters and gradients are bf16, so `reduce_gradients` all-reduces and divides bf16 buffers; there is no fp32 accumulation of the cross-rank sum. The error is unmeasured.

### 4.3 Judgement trainer

- **[code-read]** Each rank forms a weighted local mean over its chosen rows and divides by its local weight sum; `average_gradients` then equal-weights the ranks. Rows filtered by length or answerable masking can give ranks unequal denominators, which makes the update a mean of rank means rather than a global row-weighted mean.

## 5. Synchronization, accumulation, clipping and optimizer memory

| Mechanism | Observed implementation | Consequence |
| --- | --- | --- |
| DDP synchronization | Custom all-reduce, not `DistributedDataParallel`; in `supervised.py` and `train_judgement.py` one flat per-dtype buffer per step; in panel-2 64 MB buckets per dtype | Correct collective cadence when every rank executes the same step loop; no overlap with backward and no gradient-bucketing pipeline in supervised.py. For LoRA/head grads the communication is small; for 4B full-FT grads (about 8 GB in bf16) the exposed all-reduce is material **[hypothetical until profiled]** |
| `no_sync` accumulation | Not used because no DDP wrapper; panel-2 and supervised both accumulate local positions and call the custom all-reduce once per optimizer step | Accumulation already avoids per-microbatch communication; switching to DDP later would need `no_sync()` or a custom reducer to keep that property |
| Gradient clipping | `clip_grad_norm_` after all-reduce and before `optimizer.step()`; default max norm 1.0; panel-2 exposes `--max-grad-norm`; clipped after averaging so all ranks see identical averaged gradients | Clip threshold is consistent across ranks. On bf16 full-FT grads the norm is computed in bf16, a precision caveat |
| Activation checkpointing | `DecisionModel`: enabled when `GPUConfig` asks or forced on for LoRA unless explicitly disabled; `use_reentrant=False` with LoRA; disabled for `option_marker + LoRA` to keep the KV cache **[code-read]**. Panel-2: opt-in `--gradient-checkpointing`, `use_reentrant=False`; required for full-FT **[code-read]** | Recomputation trades about a third of step time for memory in full-FT **[recorded]**. Frozen-backbone head training needs no graph for frozen weights, so checkpointing mainly matters for LoRA/full-FT |
| Mixed precision | `DecisionModel`: backbone loaded bf16, CUDA autocast bf16 for backbone, readout/heads fp32, LoRA factors fp32 **[code-read]**. Panel-2: model loaded bf16; logits slice cast fp32; LoRA factors fp32; full-FT trains all bf16 params directly **[code-read]** | LoRA/head paths have fp32 trainable state. Full-FT has no fp32 master weights: AdamW moments are bf16 (recorded as 14.98 GiB for 4.02B params) and updates/eps/weight decay are quantised to bf16 |
| Optimizer memory | `train_multitask`: AdamW over trainable heads/LoRA only; frozen 4B backbone has no optimizer state. Panel-2 LoRA: AdamW over LoRA factors only. Panel-2 full-FT: AdamW over 4.02B bf16 params, Adam state bf16 | Frozen-head and LoRA single-GPU memory is dominated by bf16 weights (about 7.54 GiB for 4B) plus activations. Full-FT static memory is about 30 GiB (weights 7.54 + grads 7.54 + bf16 moments 14.98 GiB; recorded weights/moments) before activations **[recorded/code-read]** |

### 5.1 Two code-level defects worth fixing before any large multi-GPU run

1. **Full-FT bf16 optimizer state (precision risk).** `train_panel2_lora.py` loads the model in `torch.bfloat16`, enables all parameters when `--full-ft`, and builds `torch.optim.AdamW(trainable)` without fp32 master weights or autocast **[code-read]**. Recorded memory measurements say the moments are bf16 (14.98 GiB for 4.02B params) **[recorded]**. AdamW's `eps=1e-8` is not representable in bf16, small updates and decoupled weight decay round, and cross-rank bf16 sums lose precision. Leg 1 of the full-FT arm did improve validation **[recorded]**, so this is not a dead run, but it is a convergence-efficiency and reproducibility risk and should be resolved or explicitly accepted with a numerical gate before deeper multi-GPU full-FT work. This is the closest thing to a severe correctness issue found; it is **not** a deadlock or data leak.
2. **`GPUConfig` not passed into `DecisionModel` in `train_multitask.py`.** The script computes `gpu_config = GPUConfig.auto_detect(model_billions)` with the real model size, but constructs `DecisionModel(...)` without `gpu_config=`; the model calls `GPUConfig.auto_detect()` with its default 0.6B assumption **[code-read]**. On the 95.8 GB training GPUs both resolve to bf16 and the same maximum length, and LoRA forces checkpointing anyway, so the target host is unaffected **[code-read]**. On a 32 GB card the model would permit a longer sequence and the script-run metadata would report the model's `gpu_config` rather than the script's. Fix is small and testable.

## 6. Checkpointing and run-state behavior

- **[code-read]** `train_multitask` saves only head parameters (`best_heads.pt`, about 4 MB) and a `training_state.pt` containing optimizer, scheduler, epoch and best loss on rank 0; `save_every_epoch` writes `epoch_NNN.pt`. `--load-heads` loads heads only; no trainer reads `training_state.pt` back, so resume is weights-only and AdamW starts cold (research/56 and 59 `[observed]` in the committed tree).
- **[code-read]** Panel-2 rank 0 writes the full state dict at the end (`weights.pt`), and per-rank validation checkpoints; Adam moments are never saved, so a resumed leg is explicitly recorded as `optimizer_state: fresh`. With 8 ranks, rank 0 writes the 8.8 GB full-FT file while other ranks wait or continue to the barrier; no sharded or asynchronous checkpoint exists.
- **[recorded]** In the full-FT leg, checkpoint cost was 192–230 s for a checkpoint that included 8.8 GB weight write plus full validation and JevBench (first checkpoint about 700 s, outlier). Over a 1,086-step epoch at about 8.2 s/step, four such checkpoints are on the order of 9–10% of step time; the 13-minute inter-file gaps include the validation work, so the pure weight write share is not separately measured.
- **[code-read]** Panel-2 writes per-rank metrics JSONL and has a phase-profile record (tokenise, forward, backward, allreduce, clip, optimizer, unaccounted, per-rank arrival timestamps and arrival spread) for the first N steps when `--phase-profile N` is set. `model/training/observability.py` gives the multitask path a canonical JSONL trace with per-step loss, LR, grad norm, rows, elapsed time and memory peaks, but not phase timings.

## 7. Input pipeline, tokenisation and data locality

- **[code-read]** No `torch.utils.data.DataLoader`, `num_workers`, prefetch queue or shared feature cache exists in these trainers. `train_multitask.py` loads and concatenates all configured JSONL sources into Python lists at start-up on every rank; panel-2 reads the plan bytes into memory once per rank, verifies the sha256 agreement and builds row objects before step 1.
- **[code-read]** Tokenisation runs on the step critical path. Panel-2 calls `encode_prompt` inside `loss_of` for the unchunked path and `chunk_inputs` per chunk; its profile has a `tokenise` accumulator. `DecisionModel` tokenises inside each forward. There is no pre-tokenisation pass, no CPU worker pool and no overlap with GPU compute.
- **[observed]** On the GPU host, the canonical data tree is local disk (16 GB) and run outputs are 66 GB; no shared ml_lab mount is present. On the CPU host, the shared tree is about 260 MB under `data/benchmarks/`, dominated by several JSONL files of 6–43 MB and a 43 MB synthetic directory. A one-time staging copy would be small, but staging policy is owned by the data-governance workstream and was not acted on here.
- **[hypothetical]** If training reads data from a remote mount per step it would add NFS latency and multi-rank read contention; if data are local and loaded once, start-up is the only input cost and per-step input wait is tokenisation plus collation, not disk I/O. The profile must separate these before any prefetch work.

## 8. Throughput and the per-step efficiency findings

### 8.1 Recorded measurements (not re-measured here)

| Configuration | Recorded figure | Status / scope |
| --- | --- | --- |
| Qwen3.5-4B, LoRA last 8 blocks, r16, 7 targets, listwise, 8 items/step, one GPU | 12.5 trainable items/s nominal (range 12.4–12.9); peak 10.0 GiB | **[recorded]** research/29, 20K subset ladder config, single GPU |
| Qwen3-Reranker-4B, judgement LoRA r16 last 8 blocks, 8 rows/step/rank, 8 ranks | 52.62 rows/s (arm C, 166,208 rows, 2,597 steps); 28.4 rows/s (arm A, 19,968 rows, 312 steps) | **[recorded]** research/49; units are judgement rows (one option set each) |
| Judgement warm fixed-row scaling probe | 9.54 rows/s at 1 rank to 74.37 rows/s at 8 ranks (7.8×), per-step near 0.86 s at every world size | **[recorded, unverified]** research/49 says probe output was not retained; per-rank traces absent |
| Full-FT Qwen3-Reranker-4B, 8 ranks, 8 rows/step/rank, 4,096 cap, checkpointing on | Leg 1: 543 steps, 79.2 min wall, 10.32M tokens, 2,331.6 tokens/s in-step; steady step about 8.17 s, about 19,005 tokens/step | **[recorded]** research/51/52; leg 1 is 31.18% of a planned 1,086-step epoch |
| Full-FT memory probe | 4.02B trainable; weights 7.54 GiB; bf16 moments 14.98 GiB; peak 68.18 GiB at 8 rows × 486 tokens, 0.80 s/step; 945-token prefixes OOM; longest row peaks 83.84 GiB with checkpointing at 4,096 cap; 11,576-token row OOM at 93 GiB | **[recorded]** research/50/51, probe output not committed |
| Panel-2 phase profile fields | tokenise, forward, backward, allreduce, clip, optimizer, unaccounted, arrivals and arrival spread | **[code-read]** existing instrumentation; actual per-field values for the recorded runs were not available in this checkout |

### 8.2 Where the time is expected to go (hypotheses to test, not results)

- **Panel-2 full-vocabulary projection.** `chunk_code_logits()` calls the causal LM and receives full-vocabulary logits for every position in the padded sequence, then indexes only the last position's K code logits **[code-read]**. For a 151,936-vocabulary 4B model, materialising `[B, T, V]` in bf16 for 8 rows × 4,096 tokens is about 9.2 GiB of logits per forward and a matmul over all `T` positions, while the loss uses `K` values at one position. `DecisionModel._run_backbone` in the other trainer already passes `logits_to_keep=1` when a vocabulary head exists to avoid exactly this waste **[code-read]**. Reducing to last-position logits is expected to cut both peak memory and forward/backward FLOPs substantially; the size of the gain is **[hypothetical]** until measured on the fixture and then the model.
- **One row per forward / chunking.** The recorded full-FT leg processed one row per forward (8 ranks × 8 rows/step with per-row forwards) **[recorded/code-read]**; newer flags (`--chunk-rows`, `--chunk-tokens`, `--bucket-tokens`, `--balance-rows`) exist to batch rows and deal them by cost, and a bucket cost fit is committed in `model/scripts/bucket_cost_fit.tsv` **[observed]**. Those newer paths are ahead of the recorded leg-1 configuration; their throughput is unmeasured here.
- **Exposed communication.** The all-reduce is timed after backward and before clip/step; it cannot overlap with backward in the current loop **[code-read]**. For LoRA/head runs the reduced tensors are small (MB-scale), so the expected share is small; for 4B full-FT bf16 grads (about 8 GB) the share depends on the 4-pair/2-socket topology and NCCL algorithm and is **[unverified]**.
- **Tokenisation on the step clock.** Panel-2 records a `tokenise` phase per profile step **[code-read]**; its share for the recorded runs was not retained. A CPU-side tokenisation pass or batching tokenisation across a step's rows is low-risk and testable.
- **Data imbalance across ranks.** Strided sharding mixes long and short rows; `--balance-rows` and `--bucket-tokens` address per-step skew, and `--phase-profile` records each rank's arrival time and spread **[code-read]**. Whether skew is material on this node is **[unverified]**.

## 9. DDP vs FSDP2 vs TP vs PP for Krino's actual models

Models in the repository configs **[observed]**: Ettin rerankers 150M/400M; Qwen2.5-1.5B; Qwen3.5-0.8B/2B/4B-Base (GDN hybrid); Qwen3-Reranker-0.6B/4B; Qwen3-Reranker-8B appears in the JevBench eval config. All training configs use `accumulation_steps: 8`, `batch_backbone` defaults to 16 in the multitask script (4 in one 4B config), `max_length` defaults to model/GPU auto-detect, and `rank` 64/128 heads. No current training config trains a model above 4B.

| Strategy | Fit to current code and 8-GPU node | Memory effect per GPU | Expected benefit for this workload | Cost / risk | Recommendation |
| --- | --- | --- | --- | --- | --- |
| Manual DP / DDP-style (current) | Already implemented in two variants (flat averaged grads in `supervised.py` and `train_judgement.py`; 64 MB buckets in panel-2). No DDP wrapper needed unless custom methods are wrapped | None: weights, grads, optimizer and activations replicated | Strong for LoRA/head paths and 0.8–2B full-FT; for 4B full-FT it adds throughput across ranks but does not lower the per-card 83.84 GiB peak | Low code risk; exposed collective and no overlap; needs global-denominator fixes for uneven skipped rows | **Primary path.** Keep and harden DDP for all LoRA/frozen-head runs and for 4B full-FT at the current 4,096 cap if headroom is acceptable |
| FSDP2 (`fully_shard`) | Not present in code. `DecisionModel` calls custom head methods and accepts a frozen backbone plus optional LoRA; panel-2 uses a plain HF causal LM, which is simpler to shard | Shards parameters, gradients and optimizer state: 4B full-FT static drops from about 30 GiB to roughly 4 GiB per GPU on 8 GPUs before all-gather buffers **[hypothetical estimate]**; activation peak for one long row remains | Mainly enables larger microbatch/sequence or removes recomputation for 4B full-FT; limited gain for LoRA/head paths where the frozen backbone already fits and FSDP would add all-gathers for little memory benefit | Medium-high implementation and validation cost; hybrid GDN/custom modules need testing; all-gather/reduce-scatter over 4 NVLink pairs + UPI; needs sharded/optimizer-aware checkpoint handling | **Conditional Phase 3.** Prototype only on Qwen3-Reranker-4B full-FT after Phase 2 baseline; gate on memory/throughput and numerical parity. Do not start with Qwen3.5 GDN |
| Tensor parallelism | Not present; would require per-layer column/row splitting and collectives inside every forward | Splits weights/activations per layer | Unnecessary on 95.8 GB cards for ≤4B; adds latency for modest sequences and cannot help the current full-FT activation peak without joining with sequence/batch choices | High; no Megatron/torch.distributed.tensor stack in repo | **Do not adopt now.** Revisit only if models exceed one-GPU memory even with FSDP2 or if tensor-parallel inference/training becomes a separate requirement |
| Pipeline parallelism | Not present; needs stage splits, microbatches and schedule | Splits layers across GPUs | Poor fit: recorded workloads use 1 row per forward or small batches, so pipeline bubbles and stage balancing would dominate; 4B fits on one GPU | High; changes trainer control flow and checkpoint layout | **Do not adopt now.** Only relevant at larger model/GPU count |

## 10. Is one GPU enough in memory? (based on actual settings)

**[observed]** Card capacity: 95,830 MiB ≈ 93.6 GiB.

| Workload (actual settings) | Static per-GPU memory | Activation/peak evidence | Verdict |
| --- | --- | --- | --- |
| Frozen-head multitask, Qwen3.5-4B or Qwen3-Reranker-4B, heads rank 64/128, optional MLP, optional LoRA | 4B bf16 weights about 7.54 GiB (recorded for the reranker); trainable heads/LoRA are small relative to this; optimizer state only for trainable parameters **[code-read/recorded]** | LoRA 4B listwise ladder peak 10.0 GiB on one GPU (different trainer/config, recorded); multitask max length up to 16,384/32,768 with checkpointing forced for LoRA **[code-read]** | **Sufficient on one GPU.** Multi-GPU is for throughput, not capacity |
| Panel-2 LoRA, Qwen3-Reranker-4B, r16 last 8 blocks, batch 8, 4,096 cap | 7.54 GiB backbone bf16 + a few million fp32 adapter params and Adam state (tens of MB) **[code-read estimate]** | Exact panel-2 LoRA peak with the current full-vocabulary logits path was not recorded in the checkout; the full-vocabulary logits tensor is the largest avoidable term (e.g. 8 × 4,096 × 151,936 × 2 bytes ≈ 9.2 GiB before backward unless chunked/padded smaller) **[code-read/hypothetical]** | **Sufficient on one GPU**, with large headroom after the last-position logits fix; measure before relying on larger batch/sequence |
| Panel-2 full-FT, Qwen3-Reranker-4B, 4,096 cap, gradient checkpointing on, one row per forward | About 30 GiB static: weights 7.54 + grads about 7.54 + bf16 Adam moments 14.98 GiB **[recorded/code-read]** | Observed peak 83.84 GiB at the longest row with checkpointing; 68.18 GiB at 8 rows × 486-token prefixes; 945-token prefixes OOMed before checkpointing; 11,576-token row OOMed at 93 GiB **[recorded]** | **Marginal on one GPU.** About 10 GiB headroom at the 4,096 cap; a longer row or larger forward shape risks OOM. Data-parallel replication does not reduce this peak |
| Panel-2 full-FT at sequence lengths above 4,096, or with batched rows | Same 30 GiB static or more activation if batched | OOM at 945-token prefixes in the probe history; 11,576-token row OOM at 93 GiB **[recorded]** | **Not sufficient on one GPU in the recorded path.** Needs smaller forward shape, last-position logits, more memory (FSDP2/sharding), or a shorter cap |

Important distinction: **DP does not make a too-large per-GPU footprint fit.** With data parallelism each rank still holds the full model, full gradients, full optimizer state and its own activations; adding GPUs only increases aggregate throughput (and global batch). Only parameter/optimizer/activation sharding (FSDP2 or another sharded scheme) or reducing the per-forward shape changes the per-GPU ceiling.

## 11. Phased plan with gates

No phase below authorizes a long training run. Each phase is a small, reviewable change plus a bounded measurement on fixtures. All GPU work waits until the smoke agent has finished and released the GPU host, the operator approves a time window, and the target tree has a clean git status and pinned commit.

### Phase 0 — Preparation and safety (no GPU work)

Actions:

1. Record the smoke-completion signal and release of the GPU host; check GPUs idle before any later launch.
2. Pin a clean worktree/commit and the data plan digest for any measurement; do not copy data to the workstation; stage only with data-governance approval.
3. Extend the CPU test fixtures so the new profiling and equivalence checks can run without the GPU host (`pytest`, plus the compile lane for `importorskip` modules).

Gate G0: smoke completed; host idle; branch/commit pinned; data path agreed; no new artifact in another agent's tree.

### Phase 1 — Single-GPU efficiency and instrumentation (highest expected return)

Actions:

1. **Panel-2 last-position logits:** compute only the last-position hidden state for the vocabulary projection (or use the model's `logits_to_keep=1` where supported) instead of full `[B, T, V]` logits. Keep exact logit/loss/gradient equality on a tiny CPU model as the acceptance test, then compare a 1-GPU fixture step.
2. **Full-FT precision decision:** either add fp32 master weights/optimizer state with bf16 compute, or explicitly document and gate bf16 full-FT. If kept bf16, record that choice in run metadata and acceptance comparators. Prefer fp32 master weights before expanding to multi-GPU full-FT.
3. **Wire `GPUConfig` into `DecisionModel`** in `train_multitask.py` and record its effective values; test with a synthetic low-memory config.
4. **Unified profiling schema:** add per-step phase timing and counters to the multitask/supervised path (the panel-2 fields as the template): input/tokenise wait, forward, backward, all-reduce, clip, optimizer, unaccounted, rank arrival spread, real and padded tokens, samples, skipped rows, peak allocated/reserved/fragmentation, and per-rank vs global throughput. Log on every rank, aggregate only after the step. Include `token_counts` on the multitask path so tokens/s is populated.
5. **Tokenisation and input:** measure the `tokenise` share; if material, batch or pre-tokenise/cache before the step without changing data order or digests.

Gate G1:

- CPU unit tests and the compile lane pass; no GPU-only imports break.
- Panel-2 logits/loss/gradient equality on a tiny model (max absolute difference at tolerance declared in the test), and `py_compile` passes.
- A bounded 1-GPU smoke on the tiny fixture (after G0) shows no OOM and records the full phase schema; throughput on the fixture is non-regressing against the pinned before- tree.
- No new training run uses the full corpus or a full model at this gate.

### Phase 2 — Harden DP and measure 1/2/4/8-GPU scaling

Actions:

1. Fix global-denominator handling for skipped/masked rows and uncertainty weights across ranks (optional new mode or default with equivalence tests): make the step gradient equal the mean over actual globally valid rows, and test it on a two-process CPU gloo launch.
2. Decide whether to stay with the custom all-reduce or add a thin DDP-compatible wrapper. In either case keep one all-reduce per optimizer step and test that accumulation does not trigger per-position collectives.
3. Add/retain bucketing and overlap only if Phase 1 profiling shows all-reduce is a material share; measure before changing NCCL environment or bucket size.
4. Add a small profiler script (not a training framework) that runs the same fixed tiny fixture at world sizes 1, 2, 4, 8 with pair-aware rank placement, collecting the metrics below; call it only in an approved GPU window.

Measurement matrix (strong scaling: fixed global work; and weak/step scaling: fixed per-GPU batch):

- world sizes 1, 2, 4, 8; rank placement 0-1 for 2, 0-3 for 4, 0-7 for 8 (and one cross-socket check if 4-GPU placement allows);
- fixtures: tiny synthetic model (CPU/GPU) for collective and equivalence checks; one real LoRA/head config (e.g. Qwen3.5-4B head/LoRA on the approved subset) for realistic tokens/s; full-FT reranker only if a bounded window and memory cap are approved;
- per configuration record: wall step time, real tokens/s and padded tokens/s (global and per rank), samples/s (global and per rank), GPU utilization %, peak allocated/reserved GiB, fragmentation, input/tokenise wait %, forward %, backward %, all-reduce %, clip/optimizer %, arrival spread across ranks, grad norm, loss, and memory headroom;
- convergence equivalence: fixed global batch and identical global row order across world sizes (vary `world_size` and compensate with accumulation so global rows per step are equal), same seed and LoRA initialisation; compare loss curve, grad norm, and final parameter deltas over a fixed short step count on the tiny model and a short fixture run on the real model, with bf16 tolerances stated before running. Also run a two-process CPU gloo test for unequal skipped rows and all-masked rank(s).

Gate G2:

- Two-process CPU equivalence test passes for fixed global batch and seeds; no hang when one rank has an all-masked window.
- 1/2/4/8 scaling report exists with the metrics above for the tiny fixture and at least one real LoRA/head fixture; the report separates observed values from the pair-aware hypothesis and records the exact commit/data digest.
- Convergence equivalence is within the pre-declared tolerance at equal global batch; any deviation is attributed to a tested cause, not assumed to be bf16 noise.
- Scaling efficiency and communication share are reported rather than assumed; a decision is recorded on whether pair-aware rank placement and bucket sizes are adopted. (Proposed initial planning thresholds, not measurements: keep the current DP path if 8-GPU aggregate throughput improves materially over 4 and 2 and equivalence passes; investigate comm/input if scaling drops sharply past 2 GPUs because the topology splits into 4 NVLink pairs.)
- No full training run launched; peak memory of every run is recorded.

### Phase 3 — Conditional FSDP2 prototype for 4B full-FT only

Entry condition: Phase 2 shows 4B full-FT is limited by per-GPU memory or cannot reach the needed batch/sequence at the 4,096 cap, and the operator approves the change.

Actions:

1. Prototype FSDP2 on the plain Qwen3-Reranker-4B causal LM in panel-2 first, with frozen-module handling and sharded optimizer state; do not start from the custom `DecisionModel` or the GDN hybrid.
2. Keep the DP path intact behind a flag; compare one step and a short run against the DP baseline at equal global batch and seed.
3. Add sharded or rank-partitioned checkpoint save/load, or keep rank-0 full save only if the checkpoint gate shows it is acceptable.

Gate G3:

- FSDP2 step produces loss/grad-norm/parameter deltas within the pre-declared tolerance of the DP baseline on a fixed fixture.
- Per-GPU peak memory drops as expected for the static part; throughput is measured, not inferred; checkpoint write/read round-trip is verified and resume state is honest in metadata.
- If FSDP2 does not beat DP on memory/throughput for the actual config, keep DP and do not adopt FSDP2.

### Phase 4 — Further levers only if the profile justifies them

Async/overlapped checkpointing, communication overlap (DDP hooks or FSDP2 prefetch), prefetch/tokenisation workers, and pair-aware NCCL tuning. Each needs a Phase 1/2 profile showing the targeted term is material and its own equivalence/throughput gate. TP and PP remain deferred.

## 12. Practical implementation backlog

Ordered by expected value / risk; line references are to the current tree.

| Priority | Item | Where | Risk / effort | Acceptance test |
| --- | --- | --- | --- | --- |
| P0 | Last-position logits in panel-2 (`logits_to_keep`/slice before vocabulary projection) | `model/scripts/train_panel2_lora.py` `chunk_code_logits` | Medium / small-medium; changes memory shape and kernel path | Tiny-model logits, loss and gradients equal to full-logits path; 1-GPU memory/throughput before/after on fixture |
| P0 | Full-FT precision policy (fp32 master weights or explicit bf16 acceptance) | `train_panel2_lora.py` model load/optimizer; run metadata | High correctness impact / medium | Optimizer-step match to fp32 reference on tiny model; recorded state dtypes; convergence check on fixed fixture |
| P1 | Pass `gpu_config` into `DecisionModel` from `train_multitask.py` | `model/scripts/train_multitask.py` model construction | Low / tiny | Unit test with synthetic low-memory config asserts max length/checkpointing; metadata shows script values |
| P1 | Unified step profiling + global throughput logging; pass `token_counts` in multitask | `model/training/supervised.py`, `model/scripts/train_multitask.py`, align with panel-2 fields | Low / medium | CPU schema test; bounded 1-GPU fixture trace contains every field and per-rank + global counts |
| P1 | Global denominator for skipped rows / uncertainty weights under DP | `model/training/supervised.py`, `model/scripts/train_judgement.py` | Medium / small-medium | Two-process CPU gloo test: unequal skipped rows and all-masked rank; 2×1 vs 1×2 equivalence |
| P2 | Plan-by-plan equivalence harness at 1/2/4/8 and pair-aware placement/profiling script | New small script under `model/scripts/` (no framework rewrite) | Low / small-medium | Harness runs tiny fixture on CPU/gloo and GPU in approved window; emits report and fails on missing fields |
| P2 | Tokenisation/collation overlap or pre-tokenisation if `tokenise` share is high | `train_panel2_lora.py` / `DecisionModel` callers | Medium / medium | Data digest and order unchanged; deterministic loss match on fixture |
| P2 | Communication bucketing/overlap tuning if all-reduce share is high | `supervised.py` `average_gradients`, panel-2 `reduce_gradients` | Medium / medium | Gradient equality vs baseline on CPU fake/NCCL 2-rank; measured share improvement |
| P3 | Sharded/optimizer-aware checkpoint and resume with Adam + scheduler cursor | Both trainers | Medium / medium | Round-trip resume reproduces next-step loss/params; metadata reports true resume state |
| P3 | Evaluate FSDP2 only for 4B full-FT (plain HF model) | `train_panel2_lora.py` guarded option | High / large | Phase 3 gate above |
| P3 | Document any accepted bf16 full-FT drift and profile/tuning results in the runbook | `model/docs/training-runbook.md`, research note | Low / small | Reviewable doc pinned to commit/run metadata |

## 13. Safe acceptance tests (no large training)

1. **Torch-free / CPU unit tests:** sharding arithmetic, profiling schema serialization, phase-record accounting (sum of phases plus unaccounted equals step wall), logits-slice equivalence on a tiny CPU model, config resolution (`GPUConfig` pass-through), and metadata fields. Run `python -m pytest tests/` plus the compile lane for files skipped by `importorskip`.
2. **Two-process CPU collective tests (gloo or fake collectives):** fixed global batch and seed across world sizes; unequal skipped rows; all-masked rank; uncertainty-weight denominators; panel-2 row-deal/divisor invariance; abort path on one rank failure; digest disagreement. These must fail when the guard is removed (mutation check).
3. **Bounded 1-GPU smoke (only after G0):** tiny CUDA model, a few steps, accumulation equivalence (`world=1, accumulation=2` vs `world=2, accumulation=1` where feasible), checkpoint write, no network/W&B traffic, no dataset download, phase trace emitted.
4. **Bounded 2/4/8-GPU fixture (only after G0 and approval):** tiny model for collectives/equivalence and one short real LoRA/head fixture for realistic tokens/s; fixed global batch, fixed seed, identical row order; compare loss curve, grad norm and final parameter deltas within a pre-declared tolerance; record wall time, tokens/s, samples/s, utilization, memory and comm shares.
5. **Checkpoint/resume test:** save and load with fp32 master/optimizer state; next step matches uninterrupted run within tolerance; rank-0-only save is flagged if still used.
6. **No test may write into another agent's output directory, copy datasets, launch a background job, or use the full corpus/large training.**

## 14. What is deliberately not decided here

- No decision is made about whether to adopt FP32 master weights for full-FT, FSDP2, DDP wrappers, bucket sizes, NCCL environment variables, or data staging; each is gated on a measurement or an operator/governance decision.
- No full training run is proposed until the question, baseline, data plan, recipe, host budget and stop rule are fixed in the terms of the runbook (`research/57-training-inventory-runbook.md`).
- Hostnames and absolute operator paths are intentionally absent; run manifests should record the sanitised host role, commit, data digest and exact command in the operator's own record.
