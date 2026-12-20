# V2 salvage audit drivers (read-only on V2)

Audit drivers used for the independent V2 forensic re-screen and the gate runs on V2-salvage candidates and on the integrated V3-only batch. They are drivers, not library code: they import `data.v3` (production's migration screen) and `data.intake` from a checkout that has them, so pass that checkout with `--repo` (or as the first argument). None of them writes inside the V2 corpus, a ledger or a dataset directory; every output goes to the directory you name.

There are no unit tests for these drivers. The counterfactual driver is validated by reproduction: scenario `A0_RUN2_REPRO` must give the same quarantine and reject counts as the run it replays (only the licence axis differs when generator terms are left unresolved). The gate behaviour they call is covered by `tests/test_v3_leakage_gate.py` and `tests/test_v3_hash_audit.py`.

| Driver | Purpose |
|---|---|
| `label_breakdown.py LEDGER CORPUS` | `invalid_label` rows by reason, source, provenance and label type |
| `counterfactual_rescreen.py --scenario A0..A3` | re-run production's `screen()` with one rule changed (references, benchmark rules, label repair) |
| `shingle_attribution.py` | per-reference 8-gram attribution of rows still protected; separates common-phrase hits (document frequency >= 20) from item content |
| `seed_lineage_check.py` | how much seeded-synthetic state text matches benchmark rows present in V2 |
| `build_salvage_batch.py` | assemble a tagged salvage batch from two scenario ledgers (strict and exploratory); nothing is admitted |
| `gate_repair.py` | drop train rows the independent gate would flag, plus same-state siblings; every dropped row is kept with its reason |
| `gate_salvage_batch.py` | independent gate on that batch (`--mode independent` uses only independent references; `--mode all` adds the V2-derived pools) |
| `gate_candidate_set.py` | independent gate on a train/eval file pair from another session; pins both file sha256 values first |
| `batch_manifest.py` | final manifest with counts, hashes and the gate report |
| `gate_integrated_v3only.py` | independent gate on a V3-generated-only train/dev batch |

Reference rules these drivers encode:

- JevBench, dev_800, authored_holdout and authored144 are independent references.
- `abstention_eval` (donors are V2 train rows) and the external-validation file (every id is a V2 id) are V2-derived. They are used only as an informational second run, never as the reason to block a V2 row.
- V2's own official heldout ids and its non-train rows stay protected, by item hash.
- A pool is deduplicated against other pools only, never against batch rows, so a state shared with a batch row still reaches `exact_overlap`.
