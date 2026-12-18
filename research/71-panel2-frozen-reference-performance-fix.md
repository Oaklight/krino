# 71 — 0.6B LoRA performance fix: no-grad batched sharded frozen reference and opt-in power-of-two chunk padding

Date: 2026-12-18. **Status:** code and unit tests `已验证` on CPU; bounded 0.6B benchmarks on GPU host `已验证` (non-preregistered measurement only); registered full rerun `未开始` and `阻塞` on PR review/merge and an explicit preregistration amendment for training batching. No full or staged experiment was started; no dataset was modified; aborted baseline evidence is preserved.

## 1. What the aborted baseline showed

The registered full arm from commit `f52676b6a2f6ecf41b9e4c6b7d23bdb7f0cace48` was launched at `2026-12-18T10:21:44Z` and cleanly terminated at `2026-12-18T10:29:14Z` after reaching step 16. Evidence is preserved as `.aborted.log`, `.aborted.txt`, `.times` and partial `metrics_rank0..7.jsonl`; the run is **aborted**, not completed, and produced no weights or shard payload.

Measured symptoms: the 512-row frozen-reference startup took about 5 minutes before first print (`frozen sample loss 1.6897`), and training then ran at about 8.3 s/step (~2.3k real tokens/step across 8 ranks; rank 0 step 1 recorded 391.9 tokens/s and 1.59 samples/s). Root causes in `model/scripts/train_panel2_lora.py`:

1. `frozen_losses` looped over 512 rows on every rank with `loss_of(row)`: per-row tokenisation, grad-enabled forward, and `float(loss)` synchronisation; both the row loop and the attention SDP backend's first-call cost per distinct sequence length were repeated 8 times over the node.
2. The default training path runs one forward+backward per row unless chunk flags are passed; the registered command does not pass chunk flags. The `--chunk-rows`/`--chunk-tokens`/`--bucket-tokens` branch exists but was not enabled, and the first shape a transformer attention backend sees pays a large per-shape setup cost.

A one-GPU micro-profile on the same checkout showed per-shape cold attention setup of about 0.4–0.9 s for new sequence widths and ~0.02 s warm, which is why the serial per-row frozen loop dominated startup even though the arithmetic is small.

## 2. Code changes in this PR

`model/scripts/train_panel2_lora.py`:

- Added `frozen_reference_losses`. The frozen reference now runs under `torch.no_grad()` with per-row losses detached in float64 and no padding: every row is forwarded alone at its own exact token width, the same forward the original per-row loop used, so the reference's numerical convention is preserved. With `world > 1` the sample is sharded as `rows[rank::world]`, per-row losses and per-type sums are accumulated in float64, and one float64 SUM all-reduce produces the global mean and per-type block on every rank. `frozen_sample_row_ids_sha256`, `frozen_sample_rows`, and the printed loss still describe the global first `--frozen-loss-sample` train rows in plan order. The payload records `frozen_reference` with implementation, no padding, exact row width, shard mode, this rank's row count and sample identity.
- Fixed the epoch-end reference reduction: the frozen block returned by the helper is already global on every rank, so the epoch reduce now reduces only the epoch block and copies the frozen block unchanged. The old code reduced the already-global frozen block a second time and divided it by `args.world`, which was ratio-correct when the sample had at least `world` rows (float32 round-trip only) but wrong for `mixed_frozen` when the sample had fewer rows than `world`.
- Added the opt-in `--chunk-pad-power-of-two` flag for the existing `--chunk-rows`/`--chunk-tokens` training path: it pads each chunk's forward width to the next power of two and records the flag in the profile and metrics metadata. It requires chunk flags, refuses incompatible combinations, and leaves the default/registered path unchanged. The existing chunked path already divides each chunk's summed row losses by the step's nominal rows per rank, so moving rows into chunks does not change the gradient definition.
- Existing per-row forward counts changed only where batching the frozen sample legitimately reduces forwards: the three trainer tests that count `FakeModel.forwards` now expect one batched frozen forward (plus no frozen forward on a rank whose shard is empty).

`tests/test_panel2_lora_rows.py`:

- `test_frozen_reference_matches_the_per_row_reference_without_grad` checks the old grad-enabled per-row oracle against the new helper on a tiny real transformer with mixed types under `no_grad`, and checks batch size 1 vs 6 agree.
- `test_frozen_reference_shards_across_ranks_to_the_same_mean` runs a real two-process gloo all-reduce and checks both ranks receive the same global mean and per-type block as world=1.
- `test_frozen_reference_handles_an_empty_local_shard` runs four ranks over two sample rows and checks ranks 2 and 3 contribute zero and the mean survives.
- `test_chunk_pad_power_of_two_changes_padding_not_losses` checks lr 0 losses match the shipped path while padded cost strictly increases, and records the flag in profile and metrics metadata.
- `test_chunk_pad_power_of_two_requires_chunk_flags` checks the refusal.
- `test_chunk_pad_power_of_two_gradients_match_the_serial_path` checks full gradients match the one-row path at `atol=1e-6, rtol=1e-4` on the tiny fp32 fixture.

Host CPU/CUDA-hidden test run on the patched checkout: `pytest tests/test_panel2_lora_rows.py tests/test_matched_rerun.py -q` -> `132 passed`; local `python -m py_compile` on both changed modules passes.

## 3. Bounded 0.6B benchmark (non-preregistered, one job at a time, GPUs 0-3)

Benchmarks ran on the training host with the real `Qwen/Qwen3-Reranker-0.6B` snapshot, canonical plan `e191cd4c…` and eval plan `6388641e…`, bf16 backbone, LoRA rank 16 alpha 32 last 8 blocks on `q_proj,k_proj,v_proj,o_proj`, lr 0, seed 42, two 8-row batches per rank. GPUs 0-3 were verified idle before each run; world=8 ran only after all 8 GPUs were confirmed idle and released by the peer job. These are bounded microbenchmarks using helper calls that mirror trainer code paths, not a preregistered arm; they did not write an experiment output tree.

| world | 512-row frozen reference new | old 16-row per-row (extrapolated 512) | token count 19,392 serial -> batched | serial training step | chunked pow2 training step | speedup | serial global tokens/s | chunked global tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.56 s | 13.91 s (-> ~445 s) | 14.85 -> 2.48 s, 0 mismatch | 4.81 / 4.74 s | 0.79 / 1.27 s | 6.1x / 3.7x | 952 / 326 | 5,819 / 1,216 |
| 2 | 12.36 s | 14.08 s | 15.06 -> 2.60 s | 4.83 / 11.42 s | 0.79 / 1.74 s | 6.1x / 6.6x | 1,264 / 733 | 7,790 / 4,810 |
| 4 | 11.28 s | 14.11 s | 15.15 -> 2.58 s | 8.26 / 11.44 s | 0.79 / 1.39 s | 10.5x / 8.2x | 1,757 / 755 | 18,406 / 6,195 |
| 8 | 13.34 s | 14.01 s | 15.25 -> 2.60 s | 9.94 / 11.45 s | 0.79 / 1.79 s | 12.6x / 6.4x | 2,327 / 2,265 | 29,348 / 14,488 |

Notes: each cell lists step 1 / step 2 time; step 2 has a different batch and less warm shape/allocator state. The frozen 512-row new times include the inevitable first-call setup for the few power-of-two widths, so they are dominated by setup, not per-row work. The old 512-row cost is extrapolated from 16 measured old-path rows (13.9–14.1 s per 16 rows -> 445–451 s for 512), matching the roughly 5-minute startup observed in the aborted baseline; the new path is about 30–40x faster for startup (11–15 s) and uses 8x less duplicated work at world 8. Token counts were identical between serial and batched tokenisation for all 19,392 rows.

Benchmark caveat: these are helper-level times (lr 0, first two 8-row batches per rank, `chunked_step` putting all 8 rows in one padded power-of-two forward; no optimizer trajectory or checkpoint), not an end-to-end trainer run. On a rank-0 dry run of all 303 steps, `--chunk-tokens 4096` yields 481 forwards (1.59/step; 218 steps one, 35 two, 9 three, 39 four, 2 five; 28 single-row chunks; padded/real 2.38), while `--chunk-tokens 32768` with `--chunk-rows 8 --chunk-ratio 1.0 --chunk-pad-power-of-two` yields exactly 303 forwards (one per step, max 8 rows, zero single-row chunks; padded/real 2.74). The amendment therefore recommends budget 32768; before any full launch, an actual trainer-CLI 2-step world=8 bounded check from a clean pinned checkout must verify payload flags, forwards per step 1, padded tokens, peak memory and UTC/GPU-hours, and stop on missing flags, forwards != 1, non-finite loss or loss-rise stop.

## 4. Tolerance and parity

- Tiny fp32 model (`tests`): batched/power-of-two frozen reference and sharded gloo all-reduce match the old per-row oracle to `rel=1e-5, abs=1e-5`; chunked gradients match one-row gradients at `atol=1e-6, rtol=1e-4`.
- Exact-row frozen reference: because every row is forwarded alone at its exact width with no padding, the forward computation is the original per-row forward with autograd disabled; old and new losses must agree bit-for-bit on the real bf16 model. The earlier batched/padded helper candidate was rejected and removed: on the real 0.6B bf16 model its 16-row mean was 1.7828 vs 1.7778 (5.06e-3, 0.28%) and its 512-row mean 1.6985 vs the aborted baseline print 1.6897 (8.8e-3, 0.52%). A single row at its exact unpadded width matched bit-for-bit; a row padded to a larger width shifted code logits by up to 0.125 because the attention kernel's tiling changes with width. Batching the reference is therefore a different numerical method, not a tolerance choice, and is not used for the reference.
- Real 0.6B bf16 training steps (serial vs chunked power-of-two, from the benchmark JSON artifacts): per-step loss relative difference ranges -3.39% (world=4 step 1: 1.145343 -> 1.106478) to +4.81% (world=4 step 1 rank 1: 2.666004 -> 2.794282); grad-norm relative difference ranges -1.11% (world=1 step 1) to +2.57% (world=2 step 2: 5.3542 -> 5.4917); real token counts are equal in every case. The tiny fp32 gradient tolerance (`atol=1e-6, rtol=1e-4`) does not bound this bf16 attention-tiling effect. No tolerance is adopted from the observed max; the batched training path is an explicit separate new method that needs an independent numerical investigation and a preregistered registration before use, and is not mixed with the registered serial baseline.
- The registered command's default training path is unchanged. `--chunk-pad-power-of-two` remains an opt-in flag for the chunked training path, recorded in the profile and metrics metadata; `--chunk-tokens 32768` with `--chunk-rows 8 --chunk-ratio 1.0 --chunk-pad-power-of-two` gives one 8-row forward per step on a rank-0 303-step dry run, but using it requires a separate preregistered method decision and correctness gates, not a tolerance change in this PR.

## 5. Status

Frozen-reference performance fix and tests (exact-row no-grad sharded reference, reduction fix): `已完成`; host CPU tests `133 passed` after the exact-row change; independent verification of the earlier padded-batch commit `5b41c16` reported `132 passed` and found the stale double-division, now fixed and covered by a regression test; training chunk-padding flag: `已完成`, `已验证` for the flag wiring only; real-bf16 numerical investigation of the batched training path and bounded trainer-CLI checks: `进行中`/`未开始` — independent audit owned by coordinator on GPU 0, no GPU job from this session during that window; registered full arm: `未开始`, `阻塞` on the numerical-correctness gate before any full rerun; aborted baseline `lora_lr3e-5_seed42` remains abort evidence only.
