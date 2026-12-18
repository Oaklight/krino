# Decision V1: the score task on the unified readout

Status: implemented and unit-tested on CPU fixtures. **No trained or evaluated score result exists for the joint model.** Nothing below is an accuracy, RPS or calibration claim.

## 1. What changed

Decision V1 had choice and NoUL (a two-candidate choice). It had no score. Score now uses the same single readout:

| task | candidates | readout | output |
|---|---|---|---|
| choice | the options | softmax over candidate logits | candidate probabilities |
| NoUL | `["yes", "no"]` | softmax over the two logits | candidate probabilities |
| score | the rubric level descriptions, **in level order** | softmax over the level logits | level probabilities and `expected_level = sum_i i * p_i` |

There is one candidate scorer (`CandidateReadoutHead`). Score adds no regression head, no ordinal head and no parameter. `expected_level` is a function of the same probabilities (`model/src/joint_decision_model.py`).

| layer | change |
|---|---|
| schema `data/decision_v1.py` | New target `{"type": "score", "value": x}` with `0 <= x <= n_levels - 1`. `DecisionV1Item.score(...)`, `is_score`, `score_label_kind`. Existing types and their JSON are unchanged. |
| collator | New optional batch fields `score_mask`, `score_values`, `fractional_mask`, `ce_mask`. Defaults keep an old batch valid. |
| loss | Integer level: the shared cross-entropy (one-hot). Fractional level: squared error of `expected_level` against the label, scaled by `n_levels - 1`. Optional `rps_weight` (default 0). |
| inference | A score record adds `task`, `level_probs`, `expected_level`. A plain dict marks a score item with `"task": "score"`. |
| converter | `convert_row(..., include_score=True)` and `build_decision_v1_real --include-score`. Default off, so the pinned R1-R3 pool is byte-identical. |

## 2. Score semantics

**The rubric is defined by the question.** Level `i` is the `i`-th description. The schema does not say whether a high level is good.

**Level versus fractional (`label_kind`).** The cut is the one in `data/labels.py`: an integer value is a `level`, any other value in range is a `fractional` expected level. The converter calls `label_kind`, so a non-numeric or out-of-range label drops the row (`label_not_in_options`) instead of being clipped.

* A `level` label is a hard class. It trains with the same cross-entropy as a choice gold.
* A `fractional` label is a mean. A mean does not fix a distribution: 1.5 fits 50/50 on levels 1 and 2, and it fits other spreads. The collator therefore writes **no** `target_probs` for it (the row stays all-zero and `ce_mask` is false), and the loss constrains only `expected_level`. The model is free to be uncertain. No two-point or Gaussian target is invented.
* Boundaries: 0 and `n - 1` are valid and are levels. Values outside the range, NaN, inf and bools are rejected at construction.

**Polarity (a high score is not always better).** For a risk rubric such as `["negligible", "low", "high", "critical"]`, level 3 is the worst outcome. The model works in rubric coordinates only: `expected_level` is 3 when the model is sure of "critical", and nothing negates or reverses a level. An optional `metadata["score_polarity"]` (`higher_is_better`, `higher_is_worse`, `unspecified`) records the meaning for reporting. It is validated when present and is never read by the collator, loss or model. The converter copies it only when the row states it and never infers it from the wording. Rows in the current corpus carry no polarity field, so their items carry none. Any report that aggregates `expected_level` across rubrics must group by polarity first; a mean of mixed polarities has no meaning.

**Order.**

* Score: rubric order is the data. `permute_item` raises on a score item. Reversing the level texts is a different rubric, not an augmentation.
* Choice: order carries no meaning and should be shuffled in training. The R1-R3 note measured 66-81% flip rates with fixed training order (H4), and `shuffle_train_candidates` is the existing control. NoUL is a choice and follows the same rule.
* The model is still not permutation-invariant (limitation 2 in `decision-v1.md`). That limitation is unchanged by score.

## 3. Architecture decision record

**Decision.** Score reuses the shared `[CEND]`/`[DECIDE]` candidate scorer and reads an expected level from its softmax. No separate head.

**Question.** Is a fresh score-specific head better than the shared scorer? The owner asked that this be read from the research first and not assumed.

**What the notes support, by claim:**

| claim | evidence | note |
|---|---|---|
| Reading every candidate from one pass at a per-candidate marker beats a pooled readout, and removes the K collapse. | Same 150M weights: 0.3117 pooled vs 0.4848 marker; K=256 0.00 vs 0.66. One seed. | 12-marker-readout-result |
| A freshly trained head on a frozen backbone does not recover the gap to the pretrained readout. | Judgement head B 138/231 vs vocabulary readout A 150/231 (p = 0.058); a random linear head 0.351 vs raw 0.441. | 38-judgement-architecture |
| The mainline moved to a one-forward vocabulary-code readout, not a new head. | 162/231 vs 149/231 frozen, p = 0.0725. | 50-panel2-readout |
| In the joint model a global-context head over a linear one is unsettled. | r2 vs r1: +2.4 and +3.3 pp full set, -3.5 and 0.0 on the cluster-disjoint subset. | decision-v1-r1r3 H1 |
| Adapting the backbone helps; teacher KL does not beat gold CE. | r3 > r2 in 4 of 4 comparisons; KL -1.3 and -4.0 pp. | decision-v1-r1r3 H2, H3 |
| For score, the loss matters less than assumed. | Three full-FT arms: a CE/RPS mix is null; pure RPS lowers RPS by 0.0062 (CI [0.0006, 0.0119]), keeps accuracy flat (-9 rows, p = 0.58) and loses 0.035 kappa. | 53-score-loss-arms |
| Score calibration depends on the arm, not on a score-specific head. | Same backbone and data: score ECE after temperature 0.0250 vs 0.0811. | 12-score-calibration-ceiling |
| A hard score label is a lossy summary. | Teacher argmax and expected level disagree on 44.9% of rows. | 12-score-calibration-ceiling (cites 31) |

**Reasoning.** No note shows that a dedicated head beats a shared readout for any task. Three notes point the other way (12, 38, 50). Score is the one type where the shared head is least tested, so the shared design is supported by the absence of contrary evidence and by the choice and NoUL results, not by a score measurement. The expected level is the contract the typed-decision APIs expose (note 64: ordered levels with per-level probabilities and an expected level).

**Not supported, and not done.**

* A new head for score. Nothing measures it.
* RPS as the default. Note 53 measured one backbone, readout, plan and seed: RPS lowers RPS and costs kappa. It is an opt-in arm (`rps_weight`), off by default.
* A fractional target built from the mean. See section 2.
* Any claim that the joint model reads score well. R1-R3 excluded score rows. The first score number for this model is still to be measured.

**Consequences.**

* The head sees `n_levels` as a candidate count, so a rubric of 2-255 levels works up to the sequence budget of the collator.
* `expected_level` ignores abstention. It is conditional on answering, like `candidate_probs`.
* The fractional loss and the CE have different scales (CE up to `ln n`, the mean term in [0, 1]). `score_weight = 1.0` is a placeholder, not a tuned value.
* Teacher distillation is not defined for score items: they carry no teacher vector, and `--require-teacher` drops them from a training pool.
* The R1-R3 accuracy evaluator uses `gold_index`, which raises on a score item. Score rows need an RPS / expected-level evaluator before they enter an R1-R3 run. Do not pass `--include-score` into that runner until it exists.

## 4. Examples

```python
from data.decision_v1 import DecisionV1Item

# Quality rubric, hard level: trained with cross-entropy on level 2.
DecisionV1Item.score("q1", "Review text ...", ["poor", "fair", "good", "excellent"], 2)

# Quality rubric, fractional expected level 1.5: constrains the mean only.
DecisionV1Item.score("q2", "Review text ...", ["poor", "fair", "good", "excellent"], 1.5)

# Risk rubric: level 3 is the worst. The polarity is a report-time label.
DecisionV1Item.score(
    "q3", "Incident report ...", ["negligible", "low", "high", "critical"], 3,
    metadata={"score_polarity": "higher_is_worse"},
)
```

Inference for a score item returns the level probabilities and the expected level:

```json
{"id": "q3", "candidate_probs": [0.05, 0.1, 0.25, 0.6], "task": "score",
 "level_probs": [0.05, 0.1, 0.25, 0.6], "expected_level": 2.4}
```

## 5. Migration

* Existing `decision-v1` JSONL files load unchanged. `kind` is not a field; a score item is recognised by its target type.
* Existing batches without the four new fields still run through `decision_v1_loss`.
* `soft_distribution_loss` takes an optional `row_mask`; with `None` it is identical to before.
* `convert_row` and `convert_rows` keep their default (score skipped). Pass `include_score=True` to convert score rows.
* Old tooling that matches `target["type"]` against `hard_choice` or `soft_distribution` fails loudly on a score item (`gold_index`, `permute_item` raise), not silently.

## 6. Tests

`tests/test_decision_v1_score.py` covers: schema ranges and boundaries; level versus fractional; round trip and unchanged legacy JSON; permutation (score refuses, choice follows); mixed choice, NoUL, level and fractional batches in one forward; no extra head; expected level in range; integer level equals hard-choice cross-entropy; mean-only fractional loss; all-fractional batch with finite gradients; the expected level moving toward a fractional label under training; rubric order mattering; inference; the converter (default skip, labels, drops, polarity); polarity leaving labels and tensors unchanged; RPS ordering and its off-by-default behaviour. A mutation check (removing the fractional exclusion from `ce_mask`) fails two of these tests.
