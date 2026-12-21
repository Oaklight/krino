# V3 research-only audit v2: V2-derived overlaps and within-train near duplicates (2026-12-20)

Evidence class: `research_only`, exploratory only. No data is admitted, and nothing here is formal admission or publication evidence. Canonical V2 global leakage stays FAIL, V2 stays quarantined, formal P2 stays blocked.

This report supersedes the near-pair counts of `v3-research-only-leakage-audit-v1.md` only where stated under Errata. The v1 numbers were re-run with the corrected script and did not change.

## Result

| Item | Result | Evidence |
|---|---|---|
| R1 train vs V2-derived pools (abstention_eval 11,262 rows, refs_external_val 58,708 rows) | **FAIL** | 258 exact + 244 near distinct-state pairs |
| R1 eval vs V2-derived pools | **FAIL** | 9 exact + 8 near, all against refs_external_val |
| S2R4 train (synthetic subset of R1) vs V2-derived pools | **FAIL** | 41 exact + 84 near |
| strict5 original and repaired vs V2-derived pools | **FAIL** | 4 exact + 0 near, all against abstention_eval |
| Gate in `all` mode on R1 (7 checks) | **FAIL** | provenance 7,772; exact_overlap 235; near_duplicate 243; the other four checks pass. Report `f7aa6dd1400e6b106a1c73bb64f87c2b2ff47426f52009403e14c54586755acb` |
| Within-train near duplicates, R1 train | **FAIL** (informational) | 2205 pairs, 230 across clusters |
| Within-train near duplicates, strict5 original and repaired | PASS (no cross-cluster pair) | 23 pairs, all inside one cluster |
| Independent R1/strict5 pairs against independent refs | PASS | unchanged from v1 (0 exact, 0 near for repaired strict5 and R1) |
| Independent computation vs gate | PASS | see Verification |

Exploratory-only verdict: R1 and strict5 are FAIL against the V2-derived pools, so they must not be treated as independent of V2. The V2-derived pools are never independent references, so this FAIL does not replace the independent-refs PASS of v1. It records that the synthetic rows share states with V2 rows.

## Method

`model/scripts/v3_salvage_audit/independent_near_audit.py` (sha256 `6e2822a216677645bd892a87c2e65f41a79dce2695e97589bf77bf41fd639c76`), stdlib only. It does not import the gate. It uses the same normalisation (NFC, casefold, non-word to space) and character 5-gram Jaccard at 0.7. Within-train mode compares distinct train states pairwise with a length window and a process pool, and counts a pair as same-cluster when the two states share any `cluster_id`. Exit status: 0 for both runs.

## V2-derived pools (distinct-state pairs, pools not deduplicated against each other)

| Train side | V2-derived pool | train states | pool states | exact | near |
|---|---|---|---|---|---|
| R1_train | abstention_eval_v2 | 11523 | 8991 | 115 | 70 |
| R1_train | refs_external_val_v2 | 11523 | 26403 | 143 | 174 |
| R1_eval | abstention_eval_v2 | 191 | 8991 | 0 | 0 |
| R1_eval | refs_external_val_v2 | 191 | 26403 | 9 | 8 |
| S2R4_train | abstention_eval_v2 | 3751 | 8991 | 0 | 6 |
| S2R4_train | refs_external_val_v2 | 3751 | 26403 | 41 | 78 |
| strict5_original | abstention_eval_v2 | 425 | 8991 | 4 | 0 |
| strict5_original | refs_external_val_v2 | 425 | 26403 | 0 | 0 |
| strict5_repaired | abstention_eval_v2 | 408 | 8991 | 4 | 0 |
| strict5_repaired | refs_external_val_v2 | 408 | 26403 | 0 | 0 |

## Within-train near duplicates

| Set | rows / distinct states | near pairs | same cluster | cross cluster |
|---|---|---|---|---|
| R1_train | 63978 / 11523 | 2205 | 1975 | 230 |
| S2R4_train | 21635 / 3751 | 1251 | 1038 | 213 |
| strict5_original | 1212 / 425 | 23 | 23 | 0 |
| strict5_repaired | 1150 / 408 | 23 | 23 | 0 |
| R1_eval | 1061 / 191 | 53 | 49 | 4 |

R1 cross-cluster pairs by source family: synthetic/synthetic: 213, tabfact/tabfact: 9, stsb/stsb: 5, quality/quality: 3. The 213 synthetic cross-cluster pairs equal the S2R4 train count (the synthetic subset). The other 17 cross-cluster pairs are inside benchmark-derived families. Same-cluster pairs are expected: paraphrase, counterfactual and shuffle variants of one group. Cross-cluster pairs mean two groups hold near-identical text, so a cluster split can still put them on both sides if they sit in different splits.

## Verification against source artifacts

| Check | Independent | Gate | Match |
|---|---|---|---|
| R1 all-refs exact pairs (gate's pool dedupe replicated) | 235 | 235 | yes |
| R1 all-refs near pairs | 243 | 243 | yes, same pair list (0 only-gate, 0 only-independent) |
| R1 within-train near pairs | 2205 | 2205 (gate `near_pairs`, undirected) | yes |
| S2R4 train vs V2-derived: exact / near | 41 / 84 | 41 / 84 (earlier gate all-refs run on S2R4) | yes |

The per-pool counts in the V2-derived table differ from the gate's 235 and 243 because the table does not deduplicate the pools against each other or against dev_800/authored, and because it lists R1 eval separately. The reconciliation run rebuilt the gate's exact row sets, and then the two implementations agree pair for pair.

## Errata

My first run of this audit gave 166 near pairs against the gate's 243. The script skipped any other-pool state that equals a train state, so near pairs against a different train state were lost (77 pairs). The fix excludes only the equal-text pair. The v1 counts were re-run with the fix and did not change (strict5 original 17 exact + 2 near; repaired strict5 and R1: 0 and 0). The v1 committed script had this bug.

## Artifacts (sha256)

| Artifact | sha256 |
|---|---|
| V2-derived and within-train output | `6f6c366219724435386538624600d4096b4e49e4460a5dcc92ae09ab5a5f2e29` |
| independent-refs re-run output | `cf4324bddad0a615feed04b2d55775bd8f9e4ff6d46e6a0bfa65a84e17e02b46` |
| gate `all` mode on R1 | file `cabd33082c4c39b19fdca9dc9438b3bcf99f673f1edf3d6ca11950637c62211b`, report `f7aa6dd1400e6b106a1c73bb64f87c2b2ff47426f52009403e14c54586755acb` |
| reconciliation log | `a51d28dbae2f7aedcb5847eaf6ab0dbf0469b1a3064e75bebd3a2836e47196b6` |
| seal `OUTPUTS_p0e.sha256` (script copy, configs, outputs, gate run, reconciliation script and log) | `82a04c62ae087bc3ad4eb9a21c52d8489fedbddf3a70634835c1109b2fc13d88` |

Inputs are the same files as in v1: R1 train `b48757b5c4c9609f84f354f3958d4955eac2cd5f3c464f26a00e9c81f9edf176`, R1 eval `8e9fdf891c3901017c2d3fc8d544ecf9a0ecca500fb4c3f82e1bbf446c9d128d`. The two V2-derived pool files are listed with their hashes in the output JSON. The reconciliation script is host-side and sealed, but not committed, because it holds operator paths.

## Limits

- The V2-derived pools are circular references and prove only overlap with V2.
- Licence and generator terms are not covered.
- This audit launched no training, changed no data and did not touch the ingest worktree.
