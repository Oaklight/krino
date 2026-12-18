# decision-v1 R1-R3 controlled matrix

Engineering for four controlled arms on the single-forward joint decision model
(`model/docs/decision-v1.md`). Status: **code, tests, a functional smoke and an
H100 latency benchmark exist. No comparative accuracy has been run or may be
claimed yet**: scored comparison is gated on a verified clean-heldout whitelist
(see "Evaluation gate").

The labels here are this matrix's own. They are not the R0-R3 of the "Experiment
plan" in `decision-v1.md` (which sweeps readout, then loss, then abstention).

## Arms

| Arm | Backbone | Candidate head | Loss | Isolates |
|---|---|---|---|---|
| `r1` | frozen Qwen3-0.6B-Base | `Linear(H, 1)` on the candidate's own `[CEND]` state | hard CE | baseline |
| `r2` | frozen | joint MLP over `[CEND]`, `[DECIDE]`, their product (global context) | hard CE | head |
| `r3` | frozen + LoRA (last 8 blocks, q/k/v/o, r16, a32) | same as `r2` | hard CE | LoRA |
| `r2_kl` | frozen | same as `r2` | `KL(teacher ‖ model)` | loss |

Checkpoint is `Qwen/Qwen3-0.6B-Base` (the unsuffixed `Qwen/Qwen3-0.6B` that
`joint_decision_model.DEFAULT_BACKBONE` points at is the post-trained model).
LoRA settings match Track A2's `0.6B` recipe so the two lines stay comparable.

Decisions made here, each recorded in `config.json` and open to review:

* **Marker rows train in every arm.** `[CEND]` and `[DECIDE]` are new tokens
  whose rows are not pretrained. `MarkerEmbedding` makes only those two rows
  trainable (2,048 parameters), so "frozen" means the 28-layer stack and the
  existing vocabulary are frozen. This needs backward through the backbone.
  `train_markers: false` in the config switches it off for an ablation.
* **R1 reads the candidate state only.** The v0 doc sketches the linear row as
  `Linear(3H, 1)` over `[CEND, DECIDE, product]`; that already contains global
  context and would blur the R1 vs R2 contrast. R1 here is `Linear(H, 1)`.
* **No abstention head.** There is no labeled abstain data for decision-v1.
* **Heads run in float32** over states gathered from a bf16 backbone. The v0
  model casts heads to the backbone dtype.
* **Bare backbone.** `AutoModel` (no LM head), reading `last_hidden_state`. The
  v0 path builds `[B, L, vocab]` logits and stores all hidden states; see the
  benchmark below for what that costs.
* **KL vs soft CE.** `soft_kl_loss` has the same gradient as
  `soft_distribution_loss` (they differ by the teacher entropy, a constant).
  The `r2_kl` arm therefore tests *teacher targets vs gold targets*, not KL vs
  CE as a functional form. Teacher probabilities are used as given; per the v0
  doc, Jev/Drex scores are not calibrated, so a real teacher needs a
  calibration decision before this arm means anything.

## What is held fixed across arms

One pinned split (`data/decision_v1_split.py`: stable id-hash split, manifest
with id digests and source file sha256, overlap check on ids and normalised
content), one row order (a function of rows, steps, batch size and seed only;
checked identical across arms in the smoke), the same seed, steps, batch size,
learning rates, `max_length`, and one evaluation routine. Head init depends on
`(seed, head type)`, so `r2`, `r3`, `r2_kl` start from identical heads (their
step-0 loss matched exactly in the smoke: 1.0658).

Evaluation is against the hard gold for every arm and reports accuracy,
chance-corrected accuracy, NLL, ECE (10 bins), and order checks: each item is
rescored with candidates reversed and with a seeded shuffle, probabilities are
mapped back, and argmax-flip rate and total-variation shift are reported. Every
batch, in training and evaluation, asserts that candidate positions are strictly
increasing `[CEND]` tokens followed by `[DECIDE]`.

Each arm writes `config.json`, `train_log.jsonl` (per-step loss, grad norm, row
ids), `checkpoint.pt` (trainable tensors only, with a sha256 in `result.json`)
and `result.json` (metrics, gate, data manifest, git head and dirty flag, library
versions, backbone commit hash).

## Evaluation gate

`gate_eval_data` allows scored evaluation only for (a) the synthetic fixture
(ids must start with `fx-`), flagged `comparative_conclusions_allowed: false`, or
(b) a split whose eval set is exactly a clean whitelist, with no train id in the
whitelist. Anything else trains but skips scored evaluation.
`summarize_joint_r1r3` prints the accuracy table only when every arm is gated
clean with the same whitelist digest, manifest and budget.

The whitelist format (`{"ids": [...]}` or one id per line) is an assumption of
this branch; the leakage audit owns the real file.

## Run

```bash
# functional smoke on a GPU host: synthetic fixture, a few steps, not evidence
python -m model.scripts.run_joint_r1r3 --fixture 96 --steps 4 --batch-size 8 --out-root OUT
python -m model.scripts.summarize_joint_r1r3 OUT
# latency / throughput / memory (single GPU)
python -m model.scripts.bench_joint_r1r3_gpu --output OUT.json
```

Real data: `--data-jsonl F --data-sha256 SHA --clean-whitelist W` (decision-v1
JSONL with hard gold and `metadata.teacher_probs`). No converter from
`TypedQuestion` is written; the item set is still to be decided with the leakage
audit.

## Evidence so far

Tests: `tests/test_joint_r1r3.py` (23 tests, CPU, stub backbone) plus the 43
existing decision-v1 tests. Checks that each guard fails when disabled (mutation
run): marker rows ignored, alignment check off, permutation keeping the old gold
index, gate trusting the fixture, whitelist-leak check off, frozen backbone left
trainable. One mutation survived by design: the second padding mask in
`soft_kl_loss` is redundant (padded teacher entries are zero).

Smoke (real Qwen3-0.6B-Base, bf16, one H100, fixture of 96 items, 4 steps per
arm): all four arms train, checkpoint and evaluate; trainable parameters r1
3,073, r2/r2_kl 3,149,825, r3 4,460,545. Accuracy and loss from 4 steps on
synthetic data mean nothing and are not tabulated.

H100 NVL, bf16, synthetic token tensors, 30 reps after 5 warmup, CUDA events;
`model/experiments/joint_r1r3_h100_latency.json` holds the full grid (75 cells
per variant, every call verified to run the backbone exactly once):

| Variant | B=1, L=2048, N=4: p50 ms | B=32, N=8, L=2048: items/s | B=1 act. GiB | B=32 act. GiB |
|---|---|---|---|---|
| frozen_linear (r1) | 19.7 | 65.6 | 0.27 | 8.63 |
| frozen_joint (r2, r2_kl) | 19.9 | 65.4 | 0.27 | 8.63 |
| lora_joint (r3, unmerged) | 22.7 | 60.6 | 0.27 | 8.63 |
| lora_merged (r3 after merge) | 20.0 | 65.4 | 0.27 | 8.63 |
| legacy_v0 (CausalLM + hidden states) | 27.6 | 45.3 | 0.91 | 29.14 |

Reading: at B=1 latency is flat from 512 to 2,048 tokens and from 4 to 32
candidates (about 20 ms), so it is dominated by per-layer launch overhead, not
FLOPs; throughput saturates near 65 items/s (about 134k tokens/s) at L=2048.
The head choice is below measurement resolution. Unmerged LoRA costs about 14%;
merging removes it. The v0 CausalLM path costs about 39% more latency and 3.4x
the activation memory at both B=1 and B=32. Caveats: random token ids, one GPU,
attention implementation left at the library default, readout path only (no
tokenisation or collation). Against the goal doc's "<100 ms per question at 2K
tokens on one H100" gate the readout path has large headroom; this is not a
claim about end-to-end serving latency.

## Not done / gates

* No comparative accuracy. Blocked on the verified clean-heldout whitelist.
* No real-data item set or converter; no real teacher distribution.
* Single seed; no run-to-run band (Track A's full-FT note puts it near 0.5 pp
  val, so a one-seed arm difference below that is not interpretable).
* No formal P2 and no full training were launched.
* Not compared against Track A2's panel-2 readout (a different architecture on
  the Reranker checkpoint); this matrix does not duplicate it.
