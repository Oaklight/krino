# Experiment Gap Matrix

| Gap | Status | Owner / Next Step |
|---|---|---|
| Position bias quantification (note 317) | ⏳ awaiting peer files | Ingest from `krino-wt-position-bias`; add table to §6 |
| Latency matrix full sweep (note 318) | ⏳ awaiting peer files | Ingest from `krino-wt-latency-matrix` |
| Teacher soft labels coverage (note 78) | ⏳ partial (1,135 score rows lack Jev label) | V3 production worktree |
| V3 130K plan reproducibility | Blocked — plans off-repo, not in `data/hf.lock` | Publish plan artifact or freeze |
| Score ECE / calibration | Provisional — needs blind eval | Run `research/39`, `53` arms on frozen held-out |
| Abstention eval | Only confirmed positive arm | Expand `research/237-*`, `30-*` |
| v2 split divergence (GPU vs CPU) | Needs owner decision | Reconcile `768c4e53…` vs `c4c07861…` |

All gaps derived from `research/67-coverage-gaps.json` and `research/54-dataset-inventory.md`.
