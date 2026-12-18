# Krino Architecture v0: joint single-forward decision model

Status: engineering prototype in worktree `feat/joint-decision-v0`. Not a
formal P2 submission, not trained, not benchmarked on GPU. CPU-only
development and testing.

## What this is

A typed decision model that scores a variable number of candidates against a
shared context in **one causal-LM forward pass**, with no generation and no
per-candidate re-forward. It is a new, explicitly separate code path from the
existing `model.src.decision_model.DecisionModel`'s option-marker readout
(cached prefix + chunked suffix forwards) -- see "Relationship to existing
code" below for why these are not merged.

## Files

| Concern | File |
|---|---|
| `decision-v1` schema + validators | `data/decision_v1.py` |
| Tensor collator | `data/decision_v1_collate.py` |
| Backbone loader, heads, model | `model/src/joint_decision_model.py` |
| Losses | `model/training/decision_v1_losses.py` |
| Batched inference / JSON adapter | `model/src/decision_v1_inference.py` |
| Latency benchmark harness | `model/scripts/bench_decision_v1_latency.py` |
| Tests | `tests/test_decision_v1_*.py`, stub fixtures in `tests/_decision_v1_stub.py` |

## Schema: decision-v1

```json
{
  "id": "q1",
  "context": "shared text every candidate is judged against",
  "candidates": ["candidate text 0", "candidate text 1", "..."],
  "target": {"type": "hard_choice", "index": 0}
  /* or: "target": {"type": "soft_distribution", "probs": [0.2, 0.3, 0.5]} */,
  "abstain": true,
  "metadata": {"teacher": "jev", "provenance": "gold"}
}
```

- `candidates`: list of >= 2 strings. NoUL is the two-candidate special case
  (e.g. `["yes", "no"]`) -- there is no separate bool/score head. Score is
  an ordered-rubric target on the same scorer; see `decision-v1-score.md`.
- `target.type` is `hard_choice` (an index) or `soft_distribution` (a
  probability vector that must sum to 1 within 1e-3 and have the same length
  as `candidates`).
- `abstain` is `true`, `false`, or `null`/absent. `null` means **no label**,
  not "not abstaining" -- it is excluded from the abstention loss and from
  abstention eval, never scored as a negative.
- `metadata` is free-form (teacher name, provenance, etc).

This is a new, separate format from `data.format.TypedQuestion`. `TypedQuestion`
is per-type (noul/choice/score) and drives the existing per-item
`DecisionModel`; `decision-v1` is batch-native and candidate-count-agnostic,
which `TypedQuestion` is not. No converter between the two exists yet.

## Prompt structure and special tokens

One sequence per item:

```
<context tokens> <candidate_0 tokens> [CEND] <candidate_1 tokens> [CEND] ... <candidate_{N-1} tokens> [CEND] [DECIDE]
```

`[CEND]` and `[DECIDE]` are added as **new** tokenizer special tokens (via
`add_special_tokens`) and the model's embedding matrix is resized to match
(`resize_token_embeddings`). `model.src.joint_decision_model.load_joint_backbone`
does this and asserts: neither token resolves to `unk`, and the embedding
matrix's row count equals `len(tokenizer)` after resizing.

This is a deliberate departure from `model.src.marker`'s convention of
reusing an existing token (eos/sep/pad) as the marker. Two new embedding rows
mean two embedding vectors starting at the model's default initialization,
not pretrained on any position -- expect them to need as much fine-tuning as
any newly initialized head, and do not assume zero-shot behavior at these
positions before any training has happened.

## Tensor contract

`data.decision_v1_collate.collate_decision_v1(items, tokenizer, ...)` returns
a `DecisionV1Batch` (B = batch size, L = padded sequence length, Nmax = the
largest candidate count in the batch):

| Field | Shape | Dtype | Meaning |
|---|---|---|---|
| `input_ids` | `[B, L]` | long | right-padded token ids |
| `attention_mask` | `[B, L]` | long | 1 real, 0 pad |
| `candidate_positions` | `[B, Nmax]` | long | index of each candidate's `[CEND]`; 0 at padded slots |
| `candidate_mask` | `[B, Nmax]` | bool | True where a candidate exists |
| `decision_positions` | `[B]` | long | index of `[DECIDE]` |
| `target_probs` | `[B, Nmax]` | float | one-hot (hard) or given distribution (soft); 0 at padded slots |
| `target_mask` | `[B, Nmax]` | bool | same as `candidate_mask` |
| `abstain_labels` | `[B]` | float | 0/1; meaningless where `abstain_mask` is False |
| `abstain_mask` | `[B]` | bool | True only where the item carries a real abstain label |
| `ids` | `list[str]` | -- | item ids, for traceability |

`model.src.joint_decision_model.JointDecisionModel.forward` takes exactly
these five tensors (`input_ids, attention_mask, candidate_positions,
candidate_mask, decision_positions`) and makes **one** call to the backbone,
gathering `[CEND]` and `[DECIDE]` hidden states from that single pass via
`torch.gather`. It returns:

- `cand_logits [B, Nmax]`, `-inf` at padded slots
- `cand_probs [B, Nmax]`, masked softmax (sums to 1 over valid candidates only)
- if abstention is enabled: `abstain_logit [B]`, `abstain_prob [B]` (= q),
  `joint_candidate_probs [B, Nmax]` = `(1-q) * cand_probs`, `joint_abstain_prob [B]` = q

## Losses

`model.training.decision_v1_losses`:

- `hard_choice_loss(cand_logits, target_index)`: plain cross-entropy.
- `soft_distribution_loss(cand_logits, target_probs, target_mask)`: general
  cross-entropy against a (possibly non-one-hot) distribution; reduces
  exactly to `hard_choice_loss` on one-hot targets (tested).
- `abstention_bce_loss(abstain_logit, abstain_labels, abstain_mask)`: BCE
  over labeled rows only. Rows with no abstain label are excluded by
  `abstain_mask`, never treated as a negative -- verified by a test that
  flips an excluded row's placeholder label and checks the loss does not move.
- `decision_v1_loss(outputs, batch, abstain_weight=1.0)`: the trainer-facing
  combination of the two.

## Limitations (read before using any output as a probability)

1. **Not calibrated.** `cand_probs` is a softmax over learned logits, not a
   calibrated probability. No calibration step (temperature scaling, etc.)
   exists yet for this model; see `model/evaluation/calibration.py` for the
   machinery used elsewhere in the repo, not yet wired to this model.
2. **Causal order bias.** The backbone is a causal LM: a candidate's own
   `[CEND]` hidden state is a function of tokens up to and including that
   `[CEND]` only (tested, `test_cend_hidden_state_does_not_see_later_candidate_tokens`),
   but the final candidate *logit* also mixes in the `[DECIDE]` hidden state,
   which is deliberately global -- it has attended to every candidate, in
   whatever order they appeared, so it can support a joint softmax over all
   of them. This means the model is **not permutation-invariant**: candidate
   order (which candidate appears first/last in the prompt) can change the
   logits even when no candidate's own text changed. No position-debiasing
   (e.g. canonicalizing or averaging over candidate orders) is implemented.
3. **Teacher scores are not probabilities.** Per the goal doc, raw Jev-preview
   and Drex-v2.0 scores must not be assumed calibrated; if used as
   `soft_distribution` targets or in `metadata`, treat them as scores to be
   calibrated, not as ground-truth probabilities.
4. **New embedding rows, untrained.** See "Prompt structure" above --
   `[CEND]`/`[DECIDE]` start at default init.
5. **No training run exists yet.** Everything in this document describes
   wiring and unit-tested plumbing, not a trained or evaluated model. No
   accuracy, calibration, or JevBench numbers exist for this architecture.
6. **Latency is CPU-measured only, with small buckets; see below.**

## Relationship to existing code (why this is a new path, not a merge)

`model.src.decision_model.DecisionModel` with `option_marker=True` already
puts context + candidates + per-candidate marker tokens in one sequence, but
reads it with a **cached prefix plus one-or-more chunked suffix forwards**
(see its docstring, `model/src/decision_model.py:95-152`) to bound memory at
long candidate counts, and reuses an *existing* tokenizer token (eos/sep/pad)
as the marker rather than adding new vocabulary. Krino v0 trades that
chunking for a single literal forward call and adds two new special tokens
for an unambiguous candidate/decision boundary. The two are not (yet)
benchmarked against each other; `OptionMarkerHead`/`AttentionHead` primitives
in `model/src/heads.py` were read before writing this module and were not
reused, because the masked-softmax/gather pattern here is a few lines and a
shared abstraction was not worth the coupling at prototype stage. Losses
(`model/training/losses.py`), calibration eval (`model/evaluation/calibration.py`,
`model/evaluation/gate.py`), and the abstention eval harness
(`model/scripts/eval_abstention.py`) are type-agnostic and were left as-is for
future reuse once this model has real predictions to evaluate.

## Benchmark harness

`model/scripts/bench_decision_v1_latency.py` separately times tokenizer
(collation) and forward-pass latency across batch size B, candidate count N,
and context-length buckets, reporting p50/p95 in milliseconds:

```
python -m model.scripts.bench_decision_v1_latency \
  --batch-sizes 1 8 32 --candidate-counts 2 4 8 16 32 --context-lengths 32 128 \
  --reps 5 --dtype float32
```

`--dtype` defaults to `float32`. **Do not run this with `--dtype bfloat16` on
CPU**: measured directly in this worktree, a bfloat16 Qwen3-0.6B forward pass
on CPU did not complete a 6-point grid (B in {1,8}, N in {2,4,8}, reps=3) in
over 40 minutes of wall time -- most CPUs have no native bf16 matmul kernel,
so PyTorch falls back to a slow emulated path. float32 is the only dtype
exercised here.

**No <100ms claim is made anywhere in this repo for this model.** The goal
doc's `< 100 ms per question at 2K tokens on one H100` gate is a GPU target.
Per instruction, only a minimal real-weight smoke run was done in this
worktree -- B=1, N=2, context ~16 words (57 tokens total), reps=1, float32,
`Qwen/Qwen3-0.6B`, CPU -- to confirm the single-forward path executes
end-to-end against real weights, not to characterize latency:

| batch | candidates | seq tokens | tokenizer p50 (ms) | forward p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 2 | 57 | 3.9 | 1443.8 |

Full result: `model/experiments/decision_v1_latency_cpu_smoke.json`. This
single point is **not** a latency characterization (no p95 from repeated
reps, no sweep over B/N/L) and must not be read as evidence toward the <100ms
H100 gate, which needs a dedicated, exclusive GPU run after correctness work
is done (see "Experiment plan" below) -- not a CPU proxy.

## Test coverage

`tests/test_decision_v1_schema.py` -- validator and serialization round trips.
`tests/test_decision_v1_collate.py` -- B>1/variable-N shapes, padding
masking, exact `[CEND]`/`[DECIDE]` position correctness, candidate-order
tracking, missing abstain labels, a clear error when special tokens were
never added.
`tests/test_decision_v1_model.py` -- masked softmax sums to 1, forward
shapes, exactly one backbone call per forward, gradients reach the backbone
and both heads, abstention can be disabled, joint probabilities sum to 1,
NoUL as the two-candidate case, causal no-leakage at the `[CEND]` level, and
no leakage from another row's padding in a batch.
`tests/test_decision_v1_losses.py` -- soft/hard CE agreement, masked-padding
safety (no nan), abstention BCE excludes unlabeled rows.
`tests/test_decision_v1_inference.py` -- JSON adapter round trip, dict and
`DecisionV1Item` inputs, train/eval mode is restored after inference.

All tests use hand-written stub tokenizers/backbones (`tests/_decision_v1_stub.py`),
matching the repo's existing CPU-friendly test convention -- no real model
download required to run them.

## Remaining blockers / explicit non-goals for this worktree

- No training script or config exists yet for this architecture (only the
  loss functions). A `model/scripts/train_decision_v1.py` and
  `model/configs/decision_v1_*.yaml` are future work.
- No calibration, no JevBench evaluation, no accuracy numbers: untrained.
- No GPU run, no formal P2, no prereg amendment -- per instruction, none of
  these were attempted.
- Benchmark numbers in `model/experiments/decision_v1_latency_cpu_smoke.json`
  are a CPU smoke measurement only, not a latency claim.

## Architecture decision matrix (readout, not yet run)

Four readout variants over the same single-forward backbone, for closing the
architecture question before any training. None of these has been run; this
is the decision matrix to run R0-R3 against (see "Experiment plan" below).

| Variant | Backbone | Candidate head | Trainable params | Hypothesis | Risk |
|---|---|---|---|---|---|
| **Native zero-shot** | Qwen3-0.6B, frozen | none -- read `[CEND]`/`[DECIDE]` logit via the LM head's existing vocabulary (e.g. next-token prob of a fixed word at `[DECIDE]`) | 0 | Establishes whether the base model already orders candidates sensibly with no new parameters; the floor every other variant must beat | New `[CEND]`/`[DECIDE]` tokens have untrained embeddings (see Limitations #4), so a *literal* zero-shot read through them is not meaningful -- this variant should reuse `model.src.marker`'s existing-token convention instead of the new tokens, which means it is not quite the same prompt structure as the other three rows. Report this incomparability explicitly, do not average it in. |
| **Frozen backbone + linear head** | Qwen3-0.6B, frozen | `CandidateReadoutHead` with `mlp_hidden=None` reduced to one `nn.Linear(3H, 1)` (no GELU, no hidden layer) | ~O(H) | Tests whether the frozen backbone's `[CEND]`/`[DECIDE]` representations are already linearly separable once the new token embeddings are trained | New-token embeddings must still train (frozen backbone, but token embeddings are an input-side lookup table, separate from "backbone frozen" -- decide explicitly whether embeddings are included in "frozen" before running) |
| **Frozen backbone + joint MLP head (this repo's v0 default)** | Qwen3-0.6B, frozen | `CandidateReadoutHead` as implemented (2-layer MLP) + `AbstentionHead` | ~O(H x mlp_hidden) | The current default; more capacity than linear, same backbone cost | Overfits fastest on a small internal suite; needs the K=256 vs K=4 and held-out-schema gates from the goal doc before trusting it |
| **LoRA-adapted backbone + joint MLP head** | Qwen3-0.6B, LoRA on attention/MLP projections (`model.src.lora` has existing LoRA injection code to reuse, not reimplement) | same as above | ~O(LoRA rank x layers) + head | Tests whether the frozen backbone is the bottleneck, not the head | Changes backbone representations the new-token embeddings must track; more moving parts to isolate in ablation |

Columns to fill in once run: local chance-corrected Intelligence (per the
goal doc's 231-item proxy, NOT board Intelligence), noul/choice/score
reported separately, K=4 vs K=256 delta, ECE.

## Loss alternatives (not yet compared)

| Axis | Option A | Option B | Current default | Open question |
|---|---|---|---|---|
| Candidate loss | Hard CE (`hard_choice_loss`, index target) | Soft CE / soft-KL against a teacher or multi-annotator distribution (`soft_distribution_loss`, already the general form hard CE reduces to) | `soft_distribution_loss` always, fed one-hot targets for hard-choice items | Whether training exclusively through the soft-CE codepath (even for hard labels) has any numerical downside vs a dedicated hard-CE codepath; current tests confirm exact equivalence on one-hot targets (`test_soft_distribution_loss_matches_hard_choice_loss_on_one_hot_targets`), so this is believed moot, not yet proven moot on real gradients at scale |
| Abstention supervision | Supervised-only: BCE over rows with a real label, missing labels excluded (`abstention_bce_loss`, implemented) | Any semi-supervised or weak-label scheme (e.g. inferring abstain from low-confidence candidate distributions) | Supervised-only | Weak-label abstention is explicitly **not implemented** -- the goal doc's "abstention beats the max-prob baseline on risk-coverage" gate needs this head to be evaluated once there is any labeled abstain data; none exists in-repo for decision-v1 yet |
| Teacher distillation | Blend a teacher's soft distribution into `target_probs` at collation time | Train on gold labels only, evaluate against teacher separately | Not implemented -- `target_probs` currently comes only from `item.target`, teacher scores live in `metadata` and are inert | Per the goal doc, Jev-preview/Drex-v2.0 raw scores are not calibrated probabilities, so blending them as soft targets without a calibration step first would bake in that miscalibration; needs a decision before any teacher-distillation run |

## Experiment plan: R0-R3 (design closure, not a formal P2)

Small, controlled, CPU-feasible-scale runs to close the architecture
question above before committing to a training config. None of these is a
formal preregistration; they are scoped specifically to avoid needing one
(small fixed internal fixture, no held-out eval claims, no board submission).
**Not launched** -- this is the plan only, pending approval to run.

- **R0 -- plumbing correctness on a real checkpoint.** Load `Qwen/Qwen3-0.6B`
  via `load_joint_backbone`, run `predict_batch` on a handful (~20) of
  hand-written decision-v1 items spanning noul/choice-like/score-like shapes,
  confirm no NaNs, confirm `cand_probs` sums to 1, confirm abstain_prob in
  [0,1]. Already partially done by the CPU smoke run above; R0 extends it to
  more items and checks output sanity, not timing.
- **R1 -- readout variant sweep (frozen).** Train only the candidate +
  abstention heads (backbone frozen) for the "frozen backbone + linear head"
  and "frozen backbone + joint MLP head" rows of the decision matrix, on a
  small internal fixture (order of hundreds of items, CPU-feasible), fixed
  seed. Compare local chance-corrected accuracy and ECE between the two.
- **R2 -- loss ablation.** Fixed readout (whichever wins R1), compare
  hard-CE-only targets vs soft-distribution targets on items that have both a
  hard label and a (synthetic, for this ablation) soft label, to check the
  soft-CE codepath's behavior on real gradients, not just the unit-test
  equivalence.
- **R3 -- abstention supervision check.** Fixed readout + loss (whichever
  wins R1/R2), train the abstention head on whatever labeled-abstain items
  exist in the internal fixture, report risk-coverage against the max-prob
  baseline per the goal doc's internal gate. If too few labeled-abstain items
  exist to be meaningful, report that directly as the blocker rather than a
  result.
- **Explicitly out of scope for R0-R3:** the LoRA row of the decision matrix
  (needs more compute than a quick CPU sweep justifies before the frozen
  rows are settled), any GPU latency run, any JevBench submission, any
  prereg amendment, any multi-seed variance study. These come after R0-R3
  picks a default.
