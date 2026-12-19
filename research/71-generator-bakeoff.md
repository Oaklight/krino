# 71 — Generator bake-off for V3 data production (five free models)

Date: 2026-12-19. Status: complete for the five enabled models; `inkling` is unavailable and unscored.

## Conclusion

- **Allowed generators.** `inkling-2-small`, `ergo`, `muse-spark-open`, `nemochonk-flash`, `nemochonk-nano`. All five answered every generation request after a gateway outage was retried. No GPT-family model and no Qwen3.8-27B was called.
- **`inkling` is disabled.** It returned HTTP 521 on repeated requests (17 of 96 generation calls failed outright, and every later call hit the circuit breaker). This is an availability fact, not a quality result. It is recorded in `UNAVAILABLE_GENERATORS` and carries no metric here.
- **Best single generator in this test: `inkling-2-small`.** It has the highest final gold-verified rate on choice (0.88), score (0.96) and ties at 1.00 on confounders, and 0.96 on noul where `ergo` and `nemochonk-flash` reach 1.00. It also has the lowest tokens per confirmed item on choice and score. It is now the default of `data/scripts/generate_llm_confounders.py`.
- **`muse-spark-open` is not usable at the 3,000-token cap.** 59 of its 96 generation calls ended with `finish_reason=length` (hidden reasoning used the cap). Its verified rate is 0.29–0.50 on noul, choice and score, and its p50 latency is 45–50 s. A larger cap was not tried, so this says nothing about the model at a larger budget.
- **The gold is the program, so a low verified rate costs yield, not label quality.** An item whose declared label disagrees with the program is dropped. No accepted item has a label the program did not compute.
- **Generators put the gold in position `d` zero times.** Across all verified choice items from the five models, no gold option was `d`. `ergo` prefers `b` (p = 0.002) and `inkling-2-small` prefers `a`/`b` (p = 0.02). Choice options must be shuffled by program after generation.
- **No mixture weight is decided here.** The pre-registered rule produced a proposal (below). The decision stays with the owner.

## Scope and limits

- 24 sources × 4 tasks = 96 prompts, identical for every model. 12 strata (3 domains × short/long source × easy/hard) × 2 repeats; the two repeats use short and long generator instructions. n = 24 per model per task, so a rate moves by 0.04 per item. Differences under about 0.15 are not distinguishable here.
- Source material is public package metadata, time-zone data and Unicode data, rendered to prose. Every fact is machine-checkable. It is real and non-benchmark, but narrow: three domains, factual tables. It does not show how a model does on free prose, judgement, or domain text.
- No benchmark family or derivative was read to build prompts. A coarse 8-gram overlap scan against nine local benchmark files (dev, JevBench, OpenJev, synthetic; names in `metrics.json`) found 0 of 24 sources and 0 hits among generated items. This scan catches verbatim copying only.
- Confounder seeds are noul questions written by a program from the same records; their labels are computed, never judged.
- The independent solver cross-check is at ceiling: solvers agree with the program on 87–100% of verified items per generator (95% pooled per solver). It rules out gross ambiguity and nothing finer. Label ambiguity is therefore only weakly measured here (hedge-word rate and solver agreement). Solvers were the other four models in round-robin; per-solver counts are in `metrics.json`.
- Generation used temperature 0.7, so a rerun gives different text. The raw call log is the reproducibility artifact, not the sampling.
- A gateway outage interrupted the first pass; calls that failed with 521/502 were retried and are not counted against any model. A solver-assignment change after `inkling` was removed left stale failed records in the log; analysis ignores them.
- "Free" is taken from the owner directive. The gateway reports no pricing or free flag.
- Two directive spellings do not exist on the gateway: `inking-2-small` is `inkling-2-small`, and `nemohonk-flash`/`nemohonk-nano` are `nemochonk-flash`/`nemochonk-nano`. I assumed typos. The allowlist rejects the directive spellings and names the gateway ID.

## Method

1. List models from the gateway; send one 300–600 token request per model.
2. Build the frozen prompt set (`results/generator_bakeoff/prompts.jsonl`). Each prompt carries the source text, the records as JSON and field names.
3. Each model writes a question plus a **check expression** in a restricted Python subset (`data/generator_bakeoff/dsl.py`: no attributes, imports or unlisted calls, size caps). The program runs the check over the records. That value is the gold. The declared label must equal it, and a check that ignores `records` is rejected.
4. Choice items need exactly one option equal to the program value. Score items need a value in [0, 1] within 0.005 of the declared score. Confounders reuse the existing production prompt and parser; their seed label is computed from the records.
5. A failed parse or unevaluable check gets one repair call. Transport errors are retried up to 3 times.
6. A different model answers each verified item from the source text only. Agreement with the program is the cross-check.
7. Metrics are computed from `prompts.jsonl` and `calls.jsonl` alone (`python -m data.generator_bakeoff.run analyze`).

Rate limits: 6 concurrent requests in total, 2 per model, 0.25 s spacing per model, a circuit breaker after 6 consecutive failures, and a 2.5M completion-token cap (about 0.9M used in the first pass and 0.16M in the retry).

## Results

All rates are fractions of the 24 prompts per task unless stated. "Confirmed yield" is verified items that the solver also reproduced, divided by prompts.

#### noul

**Parse, gold verification, repair, cross-check**

| model | strict JSON | first-pass verified | final verified | repair tried | repair fixed | solver agrees | confirmed yield |
|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 1.00 | 0.88 | 0.96 | 0.12 | 0.67 | 1.00 | 0.96 |
| `ergo` | 1.00 | 0.92 | 1.00 | 0.08 | 1.00 | 1.00 | 1.00 |
| `muse-spark-open` | 0.29 | 0.29 | 0.50 | 0.71 | 0.29 | 1.00 | 0.50 |
| `nemochonk-flash` | 1.00 | 0.92 | 1.00 | 0.08 | 1.00 | 1.00 | 0.92 |
| `nemochonk-nano` | 0.92 | 0.75 | 0.92 | 0.21 | 0.80 | 1.00 | 0.83 |

**Cost, speed, quality signals**

| model | p50 s | truncated | tokens / confirmed item | distinct-2 | cross-model sim. | hedged | field-name leak | gold in question | verified easy | verified hard |
|---|---|---|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 6.6 | 0.00 | 1257 | 0.72 | 0.048 | 0.04 | 0.00 | — | 1.00 | 0.92 |
| `ergo` | 4.5 | 0.00 | 1336 | 0.72 | 0.094 | 0.04 | 0.00 | — | 1.00 | 1.00 |
| `muse-spark-open` | 45.0 | 0.71 | 9624 | 0.94 | 0.019 | 0.00 | 0.00 | — | 0.75 | 0.25 |
| `nemochonk-flash` | 6.0 | 0.00 | 1144 | 0.66 | 0.099 | 0.08 | 0.04 | — | 1.00 | 1.00 |
| `nemochonk-nano` | 4.1 | 0.08 | 1816 | 0.74 | 0.086 | 0.04 | 0.00 | — | 1.00 | 0.83 |

#### choice

**Parse, gold verification, repair, cross-check**

| model | strict JSON | first-pass verified | final verified | repair tried | repair fixed | solver agrees | confirmed yield |
|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 0.83 | 0.67 | 0.88 | 0.33 | 0.62 | 1.00 | 0.88 |
| `ergo` | 0.71 | 0.58 | 0.75 | 0.42 | 0.40 | 1.00 | 0.75 |
| `muse-spark-open` | 0.12 | 0.12 | 0.29 | 0.88 | 0.19 | 1.00 | 0.29 |
| `nemochonk-flash` | 0.83 | 0.62 | 0.75 | 0.38 | 0.56 | 1.00 | 0.75 |
| `nemochonk-nano` | 0.71 | 0.58 | 0.67 | 0.42 | 0.20 | 1.00 | 0.67 |

**Cost, speed, quality signals**

| model | p50 s | truncated | tokens / confirmed item | distinct-2 | cross-model sim. | hedged | field-name leak | gold in question | verified easy | verified hard |
|---|---|---|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 13.3 | 0.17 | 2630 | 0.74 | 0.074 | 0.17 | 0.12 | 0.00 | 1.00 | 0.75 |
| `ergo` | 17.4 | 0.29 | 3932 | 0.80 | 0.050 | 0.20 | 0.00 | 0.00 | 1.00 | 0.50 |
| `muse-spark-open` | 49.7 | 0.88 | 18668 | 0.81 | 0.023 | 0.00 | 0.14 | 0.00 | 0.50 | 0.08 |
| `nemochonk-flash` | 8.0 | 0.17 | 3015 | 0.73 | 0.066 | 0.25 | 0.08 | 0.04 | 1.00 | 0.50 |
| `nemochonk-nano` | 8.1 | 0.29 | 4313 | 0.69 | 0.076 | 0.05 | 0.00 | 0.00 | 1.00 | 0.33 |

#### score

**Parse, gold verification, repair, cross-check**

| model | strict JSON | first-pass verified | final verified | repair tried | repair fixed | solver agrees | confirmed yield |
|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 0.96 | 0.83 | 0.96 | 0.17 | 0.75 | 1.00 | 0.96 |
| `ergo` | 0.83 | 0.50 | 0.83 | 0.50 | 0.67 | 1.00 | 0.83 |
| `muse-spark-open` | 0.12 | 0.08 | 0.29 | 0.92 | 0.23 | 1.00 | 0.29 |
| `nemochonk-flash` | 1.00 | 0.67 | 0.75 | 0.33 | 0.25 | 1.00 | 0.71 |
| `nemochonk-nano` | 0.79 | 0.67 | 0.88 | 0.33 | 0.62 | 0.95 | 0.79 |

**Cost, speed, quality signals**

| model | p50 s | truncated | tokens / confirmed item | distinct-2 | cross-model sim. | hedged | field-name leak | gold in question | verified easy | verified hard |
|---|---|---|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 11.9 | 0.04 | 2061 | 0.60 | 0.058 | 0.00 | 0.00 | 0.17 | 1.00 | 0.92 |
| `ergo` | 5.6 | 0.17 | 3626 | 0.58 | 0.079 | 0.00 | 0.05 | 0.18 | 1.00 | 0.67 |
| `muse-spark-open` | 49.0 | 0.88 | 18547 | 0.62 | 0.010 | 0.00 | 0.00 | 0.00 | 0.50 | 0.08 |
| `nemochonk-flash` | 7.3 | 0.00 | 2393 | 0.53 | 0.086 | 0.04 | 0.00 | 0.12 | 1.00 | 0.50 |
| `nemochonk-nano` | 5.8 | 0.21 | 2958 | 0.55 | 0.087 | 0.09 | 0.09 | 0.22 | 1.00 | 0.75 |

#### confounders

**Parse, options, cross-check**

| model | exactly 3 | 5-15 words | restates true/false | relevance | max overlap | solver agrees | solver picks non-gold | p50 s | tokens / confirmed |
|---|---|---|---|---|---|---|---|---|---|
| `inkling-2-small` | 1.00 | 1.00 | 0.04 | 0.40 | 0.17 | 1.00 | 0.00 | 5.8 | 856 |
| `ergo` | 1.00 | 1.00 | 0.17 | 0.48 | 0.21 | 0.91 | 0.09 | 17.5 | 1581 |
| `muse-spark-open` | 1.00 | 1.00 | 0.08 | 0.39 | 0.17 | 0.88 | 0.12 | 18.9 | 1276 |
| `nemochonk-flash` | 1.00 | 1.00 | 0.12 | 0.43 | 0.16 | 0.95 | 0.05 | 4.3 | 981 |
| `nemochonk-nano` | 1.00 | 1.00 | 0.00 | 0.41 | 0.19 | 0.95 | 0.05 | 2.8 | 966 |

**Position bias.** Gold position among `a b c d` for verified choice items, and gold-is-longest rate (chance 0.25).

| model | a | b | c | d | chi-square p vs uniform | gold longest |
|---|---|---|---|---|---|---|
| `inkling-2-small` | 9 | 8 | 4 | 0 | 0.022 | 0.57 |
| `ergo` | 3 | 11 | 4 | 0 | 0.002 | 0.72 |
| `muse-spark-open` | 3 | 2 | 2 | 0 | — | 0.57 |
| `nemochonk-flash` | 5 | 5 | 8 | 0 | 0.062 | 0.60 |
| `nemochonk-nano` | 6 | 4 | 6 | 0 | 0.112 | 0.50 |

**Noul label balance among verified items (fraction true)**

| model | true fraction |
|---|---|
| `inkling-2-small` | 0.74 |
| `ergo` | 0.71 |
| `muse-spark-open` | 0.92 |
| `nemochonk-flash` | 0.67 |
| `nemochonk-nano` | 0.59 |

| task | weights from the pre-registered rule | ineligible (gate failed) |
|---|---|---|
| choice | `inkling-2-small` 1.0 | `ergo`, `muse-spark-open`, `nemochonk-flash`, `nemochonk-nano` |
| confounders | `ergo` 0.19, `inkling-2-small` 0.219, `muse-spark-open` 0.2, `nemochonk-flash` 0.2, `nemochonk-nano` 0.19 | none |
| noul | `ergo` 0.27, `inkling-2-small` 0.258, `nemochonk-flash` 0.247, `nemochonk-nano` 0.225 | `muse-spark-open` |
| score | `ergo` 0.323, `inkling-2-small` 0.371, `nemochonk-nano` 0.306 | `muse-spark-open`, `nemochonk-flash` |

## Routing proposal from the pre-registered rule

The rule was written into `data/generator_bakeoff/metrics.py` before the full run: eligible if final verified rate ≥ 0.80 and solver agreement ≥ 0.80; weight proportional to confirmed yield; cap 0.40.

Two cautions. First, for choice the rule leaves one eligible model, so the 0.40 cap cannot bind and the weight is 1.0. That is a consequence of a strict gate on n = 24, not a recommendation to use one generator. Second, because gold is computed, a model below the gate (`ergo`, `nemochonk-flash` on choice at 0.75) loses yield but does not add wrong labels. Including them for diversity is a reasonable post-hoc option; it was not pre-registered and is not validated here.

Per-task observations the owner can use:

- **noul:** `ergo`, `nemochonk-flash`, `inkling-2-small` are within one item of each other. `ergo` has the lowest p50 latency (4.5 s); `nemochonk-flash` the fewest tokens per confirmed item. True-label fraction among verified items is 0.59–0.74 for four models and 0.92 for `muse-spark-open`; balance by program (flip or negate the check) before training.
- **choice:** `inkling-2-small` leads; the others verify 0.67–0.75. Hard-tier choice verification is 0.33–0.75 for those four against 1.00 on easy.
- **score:** `inkling-2-small` leads (0.96). Four models put the numeric gold in the question text in 12–22% of items; filter on `gold_in_question`.
- **confounders:** all five pass parse and length checks. `ergo` restates true/false in 17% of items (others 0–13%) and its solver-pick-non-gold rate is 9% (`muse-spark-open` 13%). The legacy prompt truncates the state to 800 characters, so long-source prompts lose their tail; this was left unchanged for reproducibility.

## Cross-generator holdout (protocol, not a decision)

- Hold out whole generators, not random rows: pick one generator per task whose items never enter training, and report holdout metrics only on its items. Rotate leave-one-generator-out across at least two rounds to see whether any generator's items are easier.
- `cross_model_similarity_mean` is 0.01–0.10 on question trigrams, so generators write different surface text for the same source; whether that carries to model behaviour is untested.
- Which generator to hold out first is the owner's call. This test has no evidence that favours one.

## Changes made

- `data/generator_allowlist.py`: fail-closed allowlist, `UNAVAILABLE_GENERATORS` (`inkling`), explicit rejection of directive spellings, GPT and Qwen3.8 patterns.
- `data/scripts/generate_llm_confounders.py`: `--model` is checked before any file or request; default is `inkling-2-small`; endpoint and key come from `LLM_BASE_URL`/`LLM_API_KEY` (no default endpoint, no secrets logged); completion cap 3,000 (the legacy 300 returned empty content for a reasoning model); old rows keep `"model"` unchanged and resume logs a census of existing rows from other models instead of mixing silently; new rows add `generator_policy`. The legacy default is kept as `LEGACY_DEFAULT_MODEL` for provenance only, and the prompt and parser are byte-identical.
- No existing data, pinned V2 artifact or canonical P2 file was touched. Nothing was pushed.

## Reproduce

```
python -m data.generator_bakeoff.run build-prompts --out results/generator_bakeoff
python -m data.generator_bakeoff.run run --env-file <env with LLM_BASE_URL, LLM_API_KEY> --out results/generator_bakeoff
python -m data.generator_bakeoff.run analyze --out results/generator_bakeoff --reference-dir <benchmarks dir>
python -m pytest tests/test_generator_bakeoff.py tests/test_generator_allowlist.py
```

Artifacts: `results/generator_bakeoff/{prompts.jsonl,manifest.json,calls.jsonl,metrics.json}`. `calls.jsonl` stores content, token usage, latency and errors per call. It stores no reasoning text, endpoint or key.

## Open items

- `inkling` availability: re-enable by moving it back to `ALLOWED_GENERATORS` after a successful request.
- `muse-spark-open` at a larger completion cap: untested.
- Label ambiguity needs a harder independent check (a stronger solver or human audit); the solver here saturates.
- Domain coverage: free prose, multi-hop and judgement material are not covered.

## Addendum: option shuffle (2026-12-19)

The position finding above is fixed in code by `data/option_shuffle.py` (tests: `tests/test_option_shuffle.py`).

- Options are put in a canonical order by a seeded hash of their text, then arranged by a per-row seed, so the output does not depend on the order the generator wrote. In `balanced` mode the gold position comes from a block-randomised schedule over the batch (counts differ by at most 1); the other options are in uniform random order. In `uniform` mode a row shuffled alone equals the same row in a batch.
- Positional ids (`a b c d`, `option_0`…, `1`…) are re-issued by new position and the label follows the gold text. Semantic ids stay with their text. `teacher_probs` (flat, per-teacher, or position lists) is remapped by the same permutation. Noul and score rows are returned unchanged.
- Each row gains a `shuffle` block (master seed, row seed, mode, original and permuted order, permutation, id map, gold index before and after, hash of the original criteria). `unshuffle_row` restores the original row exactly.
- Rows whose text depends on order ("none of the above", "option b") are refused, not shuffled.
- Real-data check (`results/option_shuffle/realdata_gate.json`): the 80 verified choice items from this bake-off had gold keys a 78, b 90, c 72, d 0 as written. After the shuffle the 45 selected rows have gold positions 11 / 11 / 11 / 12, the gate passes, and unshuffling returns every generator row unchanged. This used the production stage's code path on bake-off output, not the production agent's own rows.
- Production gap found: shuffling before the quota cut left the selected 45 rows at a 13 / 11 / 9 / 12 split. `results/option_shuffle/production_integration.patch` moves the shuffle after quota selection and drops order-dependent rows first.

## Addendum: sharded scale-out run (2026-12-19)

Runner: `data/generator_bakeoff/scale.py` and `scale_cli.py` (tests: `tests/test_generator_scale.py`, 24 tests, four mutation checks caught). Artifacts: `results/v3_scale/` (plan, per-shard status, ledger summary, finalize manifest). Ledgers and rows stay on the CPU host and are not committed.

- **Prompts:** 2400 new prompts (ids prefixed `x`, disjoint from the 216 + top-up prompts of the 100-row stage), 8 deterministic hash shards, one directory and one single-writer ledger per shard. Domain mix pkg 55% / Unicode 40% / zone 5%, chosen because the zone table has only about 330 distinct records.
- **Ramp (aggregate workers):** 16, 32, 64, then 128 after a restart of all eight shards. The restart resumed from the ledgers with no duplicate keys and 0 bytes of tail repaired.
- **Achieved:** aggregate 1.3 req/s at 16 workers, 2.4 at 32, 3.5 at 64 and 5.7 at 128 (30 s windows). The whole run took about 45 minutes for 5190 HTTP attempts (about 1.9 req/s mean; the tail is slow because `inkling-2-small` has a 22 s p50) and 5.4M completion tokens.
- **Backpressure by model (from the ledgers):** `inkling-2-small` 82 HTTP 429 plus 5 other errors in 1481 attempts (5.9%), p50 22 s; `ergo` 62 HTTP 502/521 in 1421 (4.4%), p50 6.5 s, p95 71 s; `nemochonk-flash` 0.3%; `nemochonk-nano` 0.1%. Every failed attempt was retried with backoff; the limiter halved the affected model's slots and no model was declared unavailable. Per-provider splits are not observable from the client: the gateway routes `ergo` and `inkling-2-small` across two backing providers by weight.
- **Accepted rows (production gates, 10x quotas):** 998 of 2400 prompts: choice 448, noul 300, score 250; 1388 passed the per-item gates; about 22 rows per minute over the whole run. Choice gold positions {'d': 112, 'b': 112, 'c': 112, 'a': 112} (exact balance, shuffle gate ok, 0 order-dependent rows dropped), noul true fraction 0.5, leakage scan 0 hits in 998 rows against 8 reference files.
- **Rejections (1012):** hedged_question 142, check_failed 268, gold_in_question 102, gold_strictly_longest 78, schema:no_json_object 125, score_near_level_boundary 138, field_name_leak 79, near_duplicate_question 73, solver_unparsed 5, gold_not_verified 1, solver_disagrees 1.
- **Not run: 5000 and 20000.** A plan-only dry run for 5000 rows needs 11,200 prompts and would draw about 34,000 package records, 26,600 Unicode records and 3,300 zone records beyond the pools, roughly 7x reuse per record. Three public-data domains are the binding limit, not the gateway. Those runs need new source domains first; the same runner and `plan` command apply unchanged.
