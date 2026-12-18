# Abstention contract options, L19/L21/L22 and the formal-P2 gate — 2026-12-18

**Status:** partly done. Quantification, row review, ledger entries (L36–L49) and tests are committed. Every recommendation below needs owner approval; no canonical data, plan, preregistration or whitelist was changed.
**Builds on:** `research/74-canonical-v2-leakage-remediation-review.md`.
**Machine-readable:** `research/74-abstention-options-evidence.json`, `research/74-p2-sensitivity-subset-plan-a20k.json.gz`, ledger `research/74-leakage-remediation-ledger.json`.

## 1. Recommendation

1. **Change nothing pinned.** Do not remove rows from `plan_a20k` or the evaluation plan, and do not amend the P2 plan pins. Both removal options cost more than they buy (section 2).
2. **Retire the abstention instrument v1 for models trained on these plans.** It breaks its own exclusion contract on 42% of both plans. Report no abstention number from it for the P2 lineage. The only clean slice is the 454-row cluster-disjoint whitelist, which is exploratory and underpowered.
3. **Do not reselect from existing data.** Reselection cannot reach the instrument's 8,000-row floor and does not make the rows content-clean (section 3). A usable 8,000-row instrument needs new pairs or a future plan that enforces the contract when it is built.
4. **Accept L19 as boilerplate; keep heldout and dev_800 unchanged** and record the two heldout near-duplicates (section 4).
5. **P2: keep the registered primary population and pre-declare two sensitivity analyses** before any P2 result is read (section 5).

## 2. Option A: exclusion (drop training rows)

| plan (usable rows) | option | dropped | retained | noul | choice | score | sources |
|---|---|---:|---:|---:|---:|---:|---:|
| `plan_a20k` (19,392) | A0: drop the 1,071 evaluation ids | 1,071 | 18,321 (94.5%) | 5,259 | 9,492 | 3,570 | 31 |
| `plan_a20k` | A1: drop all rows in the 1,744 clusters | 8,162 | 11,230 (57.9%) | 2,489 | 5,801 | 2,940 | 21 |
| evaluation-plan train (69,644) | A0 | 3,868 | 65,776 (94.5%) | 19,395 | 33,353 | 13,028 | 31 |
| evaluation-plan train | A1 | 29,469 | 40,175 (57.7%) | 9,167 | 20,367 | 10,641 | 21 |

- A0 satisfies the letter of "no evaluation id in training" but leaves the sibling rows of the same clusters, which the contract also forbids.
- A1 satisfies the contract and removes 58% of the plan's noul rows (5,934 to 2,489) and ten sources. That is a different training set, not a patch.
- Both change the plan hash that `model/configs/exp_0p6b_matched_lora.json` names. The P2 arms would need a new preregistration.

## 3. Option B: reselection (keep the plans)

`scripts/abstention_contract_options.py` reruns the instrument's own pair selection with the plans' training clusters added to the held-out clusters.

| scenario | eligible existing pairs | rows | clusters | constructible donors (upper bound) | meets 8,000-row floor |
|---|---:|---:|---:|---:|---|
| B0: held-out clusters only (canonical v2) | 4,973 | 9,798 | 1,556 | 8,148 | yes, but 5,800 pairs need construction |
| B1: also avoid `plan_a20k` clusters | 623 | 1,223 | 488 | 612 | no |
| B2: also avoid both plans' clusters | 279 | 548 | 186 | 381 | no |

Best case with every constructible donor used is about 1,235 pairs (B1), roughly 2,500 rows, far below the floor. Cluster-disjoint is also not content-disjoint. The reselected rows still repeat training states:

| reselected set | rows | state repeats vs `plan_a20k` | vs eval-plan train | rows flagged by either method (both plans) | clean rows left |
|---|---:|---:|---:|---:|---:|
| B1 | 1,223 | 40 | 528 | 572 | 651 |
| B2 | 548 | 19 | 73 | 73 | 475 |

The B2 yield (475) is close to the cluster-disjoint whitelist of today's instrument (454). Reselection adds no usable power over the whitelist.

## 4. L19, L21, L22 (`scripts/review_flagged_rows.py`)

- **L19.** The 10-word phrase "entities controlling controlled by or under common control with the" occurs in no canonical row. The three shared shingles come from 9, 79 and 8 different rows (ContractNLI and synthetic). The longest contiguous run the item shares with any of them is 9 words, in an item of 1,928 words. This is licence boilerplate. Proposed: close L19 as not contamination. Owner sign-off open.
- **L21 (heldout_6400, 44 flagged rows).** 33 are short template stems, 5 are apigen rows that share a 1,025-word policy preamble with a different question and label, 4 are partial overlaps (MedNLI sibling hypotheses, one LogiQA, one table paraphrased by a synthetic row), 2 are near-identical sst2 sentences with the same label. Only those 2 are answer-visible duplicates (0.03% of 6,424). Proposed: keep `heldout_6400` unchanged and note the 2 rows. Dropping them would need a new named manifest, which is an owner choice.
- **L22 (dev_800, 7 flagged rows).** 3 apigen preamble rows, 3 short stems, 1 tabfact table paraphrased by a synthetic row. None is answer-visible. Proposed: keep.

Category rules are in the evidence file (`flagged_review.rules`). They are heuristics over the best match, not a verdict on each row.

## 5. Formal-P2 gate

The preregistration (`model/configs/exp_0p6b_matched_lora.json`) trains on `plan_a20k` and scores the primary endpoint on the 9,923 non-synthetic val rows plus JevBench (231). The abstention instrument is not part of P2, so the contract violation does not block P2. The primary population does fail the zero-tolerance gate against the only training set the arms consume:

| check, 9,923 val rows vs `plan_a20k` | rows |
|---|---:|
| exact hits (either method) | 16 |
| near-duplicate, exact char-5 Jaccard (gate) | 1,025 |
| near-duplicate, word 4-gram (independent) | 915 |
| flagged by any rule | 1,052 (10.6%) |
| of which apigen next-action rows (shared policy preamble) | 710 |
| JevBench, all rules, both plans | 0 |

Most flagged rows share a long preamble, not an answer. The 16 exact hits are the unambiguous ones.

Proposed gate for a formal P2 report, to be pre-declared before any result is read:

1. Primary result on the registered 9,923 rows, unchanged, with the gate verdict (FAIL, counts above) printed beside it.
2. Sensitivity A: val rows with no exact hit against `plan_a20k` (9,907).
3. Sensitivity B: rows clean under both methods with flagged clusters dropped (6,835).
4. The primary contrast counts as leakage-robust only if its sign agrees in A and B. Otherwise report it as leakage-qualified. Never replace the primary by a subset.

The subset ids are in `research/74-p2-sensitivity-subset-plan-a20k.json.gz` (exploratory label inside). A prereg amendment before unblinding is cheap. After unblinding it would be a post-hoc analysis. A peer session reports no arm has trained on real data yet; I did not verify that.

## 6. Owner decisions (irreversible or pin-changing)

| decision | recommendation |
|---|---|
| Amend plans by A0 or A1 | no |
| Retire abstention instrument v1 for this plan lineage | yes |
| Build a new abstention instrument (new pairs) or enforce the contract in the next plan builder | owner's call; no existing-data path reaches the floor |
| Close L19 as boilerplate | yes |
| Keep `heldout_6400` and `dev_800` unchanged, note 2 sst2 rows | yes |
| Pre-declare the P2 sensitivity analyses (prereg amendment) | yes, before any result is read |

## 7. Verification

| check | result |
|---|---|
| option A/B quantification | verified: host run on canonical v2 and both plans; arithmetic checked by `tests/test_leakage_ledger.py` (dropped + retained = usable, qtype sums) |
| reselected rows | verified: hardened gate (exact char-5 Jaccard) plus independent check on B1 and B2 rows |
| L19 / L21 / L22 | verified as measurements; the classification is a heuristic and the adjudication is unconfirmed until sign-off |
| tests | verified: `python3 -m pytest tests/`, 1995 passed, 63 skipped |
| earlier whitelists | unchanged: decompressed sha256 `87abb093…` and `f182424a…` asserted in `tests/test_leakage_ledger.py` |
| opus-alias second opinion | skipped: no alias mapping in this session's config |

Commands (placeholders for host paths):

```bash
python3 scripts/abstention_contract_options.py --config <gate-config.json> --selection research/237-abstention-eval-selection.json --heldout <heldout_6400.json> --out options.json --emit-rows B1=rows_b1.jsonl --emit-rows B2=rows_b2.jsonl
python3 scripts/review_flagged_rows.py --config <gate-config.json> --gate gate_exact.json --independent indep.json --pool-gate pool_gate.json --out review.json --subset-out p2_subset.json.gz
python3 scripts/summarize_options_evidence.py --options options.json --review review.json --gate-b gate_b.json --indep-b indep_b.json --out evidence.json
```
