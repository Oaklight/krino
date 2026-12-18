# Canonical v2 leakage remediation review — 2026-12-18

**Status:** partly done. Tooling, tests, an independent re-check, an exploratory clean-set whitelist and a ledger are committed. No raw dataset, canonical file or plan was edited. The remediation itself needs owner approval (section 7).
**Reviews:** `research/73-canonical-v2-leakage-audit.md` (commit `e0b7dec`).
**Machine-readable:** `research/74-leakage-remediation-ledger.json` (35 entries), `research/74-leakage-remediation-evidence.json`, `research/74-clean-eval-whitelist-row.json.gz`, `research/74-clean-eval-whitelist-cluster-disjoint.json.gz`.

## 1. Answer

The audit's central finding holds. The active scored sets `abstention_eval_11262`, `evalplan_val`, `evalplan_external` and the 28 source test files overlap the active training plans, exactly and by near-duplicate. The audit's exact ID and state counts reproduce to the unit with a second implementation. Three audit statements need correction:

1. **JevBench shingle failure is a counting artefact.** The audit's "15" and "54" shared shingles are occurrence counts: a shingle that sits in many training rows counted once per row. Distinct shared shingles peak at 2 against both active plans, below the rule's 3. JevBench has zero contaminated items against the active plans.
2. **"Identical" and "label conflict" counts were inflated by a fallback key.** The audit gate falls back to a state+options key when the full question differs. Noul rows have no options, so the fallback matched on state alone. On the full question the abstention figures are 1,077 identical and 4 conflicts against `plan_a20k` (audit: 1,128 and 71), and `evalplan_val` has 0 identical (audit: 9). State repeats are unchanged and are the figure to use.
3. **Near-duplicate counts were MinHash estimates labelled "verified".** With exact char-5 Jaccard the counts fall by up to 26% (section 4) and the leakage class stays.

New findings: the abstention instrument's own exclusion contract is violated by both training plans (section 3), and `authored144` is a member of the canonical pool (section 5).

## 2. Method and scope

- **Method A:** the audit gate, hardened in this change (section 6), rerun with exact char-5 Jaccard on the audit's hash-pinned signatures.
- **Method B:** `scripts/leakage_independent_check.py`. NFKC and SHA-1 exact keys; near-duplicates by an exact prefix-filter join on word 4-gram Jaccard ≥ 0.5. It shares no matching code with method A, and the join has no false negatives for its threshold.
- Inputs are the audit's pins: canonical v2 `c4c07861…`, plan `e191cd4c…`, evaluation plan `6388641e…`, heldout manifest `aeb3c43b…`. The model configs in `model/configs/exp_0p6b_matched_lora.json` pin the same plan and evaluation-plan hashes.
- Compute ran on the CPU host with read-only access to the data. Outputs sit in a new directory there and are pinned by sha256 in the evidence file.
- Scope: both methods compare against the two active plans (`plan_a20k` usable rows, evaluation-plan train usable rows). Masked `answerable=false` rows are not training rows.
- Not covered: overlap with base-model pretraining data; the 100 historical duplicates were not re-traced (the audit's trace is internally consistent, its 28-file totals match its own per-source rows).

## 3. Abstention evaluation

| fact | value | source |
|---|---:|---|
| eval rows / ids equal to the instrument's selection | 11,262 / yes | sha256 of ids matches `research/237-abstention-eval-selection.json` |
| eval ids in canonical v2 split `train` / `test` / absent | 9,829 / 570 / 863 | `scripts/check_abstention_cluster_contract.py` |
| ID hits in `plan_a20k` / evaluation-plan train | 1,071 / 3,868 | methods A and B agree |
| state repeats vs `plan_a20k` / evaluation-plan train | 1,899 / 6,544 | methods A and B agree |
| `plan_a20k` usable rows inside the 1,744 excluded clusters | 8,162 of 19,392 (42%) | `scripts/check_abstention_cluster_contract.py` |
| evaluation-plan train usable rows inside them | 29,469 of 69,644 (42%) | same |

The selection artifact says "Every record in a listed cluster is excluded from training". Both plans break that contract on 42% of their rows. The audit called the file "mixed train/test"; 87% of its rows are canonical `train` rows. The cause is plan construction that did not apply the exclusion list. Whether the plans predate the instrument is unconfirmed.

## 4. Evaluation-plan val/external and source tests

| set (rows) | exact: id / state vs plan | state vs eval-plan train | near, exact char-5 (rows exposed vs plan / train) | audit estimate rows |
|---|---:|---:|---:|---:|
| `evalplan_val` (41,232) | 0 / 136 | 440 | 2,140 / 2,676 | 2,230 / 2,794 |
| `evalplan_val_nonsynthetic` (9,923) | 0 / 16 | 45 | 1,025 / 1,153 | 1,095 / 1,225 |
| `evalplan_external` (16,688) | 0 / 71 | 157 | 497 / 559 | 603 / 673 |
| 28 source test files (262,468) | 0 / 50 | 106 | 902 / 1,654 | 1,052 / 1,859 |

Source tests: 13 identical, 2 conflicts, 50 state repeats against `plan_a20k` (31 / 3 / 106 against evaluation-plan train). Method B reproduces all of them. The union of exact hits is the minimum a scoring-side fix has to remove: 440 val rows, 45 non-synthetic val rows, 157 external rows, 106 source rows, 6,544 abstention rows (computed from the audit JSON).

## 5. Sets that are clean, and the limits of "clean"

| set | exact vs plans | char-5 near (exact Jaccard) | word-4-gram join (method B) | verdict |
|---|---|---|---|---|
| `jevbench_public_231` | 0 | 0 | 0 | clean vs active plans; also 0 exact / 0 word-near vs the 227,861-row non-heldout canonical pool |
| `authored_holdout_255` | 0 | 0 | 0 | clean vs plans and pool |
| `authored144_144` | 0 | 0 | 0 | clean vs plans only; **37 of 144 ids are canonical-pool rows** (52 state repeats vs the pool) |
| `dev_800` (828) | 0 | 0 | 7 rows flagged | not verified clean at word level |
| `heldout_6400` (6,424) | 0 | 0 | 44 rows flagged vs eval-plan train | not verified clean at word level |

- **JevBench.** Against the full non-heldout canonical pool one item, `hard-opus-c-long_policy-05`, reaches 3 distinct shared shingles. They are three overlapping 8-grams of one 10-word definition ("entities controlling, controlled by or under common control with the") that recurs in ContractNLI NDAs. Containment is 0.16% of 1,919 shingles. The proposed adjudication is licence boilerplate, not contamination. Owner sign-off is open (ledger L19). The gate's rule still counts overlapping shingles of one phrase separately; a longest-shared-run statistic would be a better rule and is not implemented.
- **heldout and dev_800 word-level flags.** Samples are a shared airline-policy preamble, an sst5/sst2 sentence pair, a table paraphrased by a synthetic row, MedNLI pairs that share a premise, template stems ("What is the opposite of X?") and one banking paraphrase. The audit's zero holds for its definition (char-5 ≥ 0.7). Do not claim these two sets near-duplicate clean without owner review of the flagged rows (L21, L22).
- **STS-B.** The raw source test split has 1,379 `stsb-test-*` rows, all label 0.0. Canonical v2 holds 175 zero labels (159 train, 16 in its `test` split, none test-prefix). The sentinel finding reproduces.

## 6. Gate review

Defects found and fixed in `scripts/check_v2_leakage_gate.py`, each with a regression test in `tests/test_v2_leakage_gate.py`. Each fix was mutation-checked: reverting it fails exactly one test.

| defect | fix |
|---|---|
| JevBench rule summed shingle occurrences over training rows | distinct shared shingles gate; occurrences reported separately; per-item containment and sample training ids |
| `require_exact_jaccard=false` produced counts named `verified_*` | refused unless `allow_estimate_basis`; result records `basis` |
| a `canonical_ids` manifest dropped unknown ids silently | `GateError` on any unknown id |
| an empty eval set (wrong split name) passed trivially | `GateError`; optional `expected_rows` pin |
| group and template hits were measured, never gated | gate when `max_group_hits` / `max_template_hits` is set (off by default, since source tests share groups with train by design) |
| near-duplicate exposed eval ids were discarded | `eval_ids_exposed` kept per eval/train pair |

Open gate limit: the criteria-only fallback key (cause of correction 2) is still in the gate. Method B keys on the full question. I left the gate key unchanged because changing it moves counts the audit published. Say so in any CI use: gate "identical" counts include state-level matches for noul rows.

## 7. Remediation proposal (smallest safe; none applied)

Everything below needs owner approval, because it changes a pinned plan, a pinned evaluation population, or a pre-registration.

1. **Scoring-side exclusion first (no data change).** Score `evalplan_val`, `evalplan_external`, the source tests and the abstention eval on populations that drop the exact-hit rows (section 4). This removes 440 / 157 / 106 / 6,544 rows and does not touch any plan.
2. **Abstention contract.** Either remove the 8,162 rows of `plan_a20k` (and the matching evaluation-plan rows) that sit in the instrument's 1,744 clusters, which pins a new plan hash, or re-select the instrument from clusters the plans do not touch. The first is 42% of the plan, so it is not small. The second keeps the plans and shrinks the instrument. The cluster-disjoint whitelist leaves 454 rows (of 11,262) under today's selection, so re-selection needs new source clusters.
3. **Re-split val/external by cluster and template at the planner,** so synthetic families do not straddle train and val. Pins new plan hashes.
4. **Fence the raw `stsb` test split** in the legacy source-eval path.
5. **CI.** Run the hardened gate with exact Jaccard, `expected_rows` pins, and `max_group_hits=0` / `max_template_hits=0` on the sets that are meant to be group-disjoint (JevBench, dev, authored, heldout, abstention).

## 8. Exploratory clean evaluation, kept apart from formal P2

`research/74-clean-eval-whitelist-*.json.gz` list evaluation ids that are clean under both methods, minus whole `(source, group)` clusters that hold any flagged row. The cluster-disjoint version also drops rows whose cluster holds any training row. Both versions were re-run through method B on only their own ids: zero flags (`recheck` PASS, evidence file).

| set | rows | row whitelist | cluster-disjoint |
|---|---:|---:|---:|
| `jevbench_public_231` | 231 | 231 | 231 |
| `authored_holdout_255` / `authored144_144` | 255 / 144 | 255 / 144 | 255 / 144 |
| `dev_800` | 828 | 751 | 751 |
| `heldout_6400` | 6,424 | 5,482 | 5,482 |
| `abstention_eval_11262` | 11,262 | 723 | 454 |
| `evalplan_val` | 41,232 | 34,620 | 6,523 |
| `evalplan_val_nonsynthetic` | 9,923 | 6,532 | 1,267 |
| `evalplan_external` | 16,688 | 12,014 | 9,219 |
| 28 source test files | 262,468 | 173,399 | 85,723 |

Rules for use:

- The whitelist is a post-hoc filtered subset. It is **exploratory** and labelled so inside the file. It does not replace a pre-registered P2 population. A P2 result computed on a whitelist subset is a separate, labelled report.
- Clean means: no overlap found by methods A and B against the two active plans. It does not mean free of pretraining overlap, and the cluster propagation is a conservative choice, not a measured leakage rate.
- The subset changes the mix (it drops synthetic families and whole clusters). Compare arms only inside one whitelist.
- Do not call JevBench "clean" in a claim without the scope in section 5.

## 9. Verification record

| check | method | scope | result |
|---|---|---|---|
| exact reproduction | independent method B | 9 eval sets + 28 source files × 2 plans | verified: ID and state counts equal the audit's |
| near-duplicate, exact char-5 | hardened gate, 625 s | same | verified: state-pair counts up to 26% below the estimate (L10) |
| JevBench distinct shingles | hardened gate | 2 plans + 227,861-row pool | verified: max 2 / 3 distinct |
| whitelist recheck | method B on whitelisted ids only | both whitelists | verified: zero residual flags |
| tests | `python -m pytest tests/test_v2_leakage_gate.py tests/test_leakage_independent_check.py tests/test_leakage_ledger.py` | fixtures + committed artifacts | verified: 42 passed |
| mutation checks | revert each fix | gate (5), join prefix (1), ledger (2) | verified: each fails its test |
| STS-B | `scripts/check_stsb_sentinels.py` | raw file + canonical v2 | verified |
| opus-alias second opinion | — | — | skipped: this session's config has no Opus alias mapping (no `ANTHROPIC_DEFAULT_OPUS_MODEL` in the environment or the active settings), so no model was delegated to; judgments here are the author's |

Commands (paths are placeholders; host paths stay out of the repo):

```bash
python3 scripts/check_v2_leakage_gate.py --config <gate-config.json> --json gate_exact.json --workers 32
python3 scripts/leakage_independent_check.py check --config <gate-config.json> --out indep.json --workers 20
python3 scripts/leakage_independent_check.py whitelist --config <gate-config.json> --gate-result gate_exact.json --check-result indep.json [--cluster-disjoint] --out whitelist.json
python3 scripts/leakage_independent_check.py recheck --config <gate-config.json> --whitelist whitelist.json --workers 24 --out recheck.json
python3 scripts/check_abstention_cluster_contract.py --config <gate-config.json> --selection research/237-abstention-eval-selection.json --out contract.json
python3 scripts/summarize_leakage_evidence.py --gate gate_exact.json --independent indep.json --whitelist row=whitelist.json --recheck row=recheck.json --out evidence.json
```

The gate config adds `expected_rows` to each eval set and `near_dup.precomputed_signatures` (hash-pinned) to reuse the audit's signatures.

## 10. Unresolved

- Owner approval for every item in section 7 (ledger entries with `approval_required: true`).
- Owner sign-off on the JevBench boilerplate adjudication (L19).
- Owner review of the 44 heldout and 7 dev_800 flagged rows (L21, L22).
- Whether the plans predate the abstention instrument (cause of section 3): unconfirmed.
- Whether `authored144` should stay in the canonical training pool (L23).
