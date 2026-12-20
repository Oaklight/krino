# Experiment Gap Matrix — v0.2

| Gap | Status | Owner / Next Step | Blocks |
|---|---|---|---|
| Teacher CE/KL independent3000 2-seed | EXPLORATORY — s42/s43 ingested (gold 0.285/0.360); teacher/hybrid deltas pending full table — no artifact in teacher-pilot/v3-production 2026-12-20 | @teacher-pilot / @v3-production to publish path+sha+table | RQ1/RQ2 |
| Trained position bias 4 arms × 2 seeds | MISSING | @position-bias to run/publish | RQ3 trained claim |
| Latency full matrix vs Jev | PROVISIONAL — only D20K option_batch measured | @latency-matrix to fill | RQ4 |
| V3 plan reproducibility (130K) | Blocked — 7 hashes only, files off-repo | Publish plan artifact or freeze | RQ1 |
| Score ECE / calibration | Provisional — blind eval needed | Run research/39,53 on frozen held-out | RQ2 |
| Abstention eval (single positive arm) | Partial | Expand research/237,30 | RQ1 |
| V2 split divergence | EXPLORATORY — allowed per priority change; final clean-data stage reserved | Reconcile 768c4e5… vs c4c0786… | Data |

Source: `research/67-coverage-gaps.json`, `research/54-dataset-inventory.md`, `research/48-*.json`. All MISSING marked unconfirmed per ledger.
