# Experiment Gap Matrix — v0.3 (2026-12-21)

Companion: `paper/evidence-index.md`, `paper/evidence-ledger.md`, `research/325-p2-evidence-closeout-2026-12-21.md`, `research/324-zero-shot-closeout-2026-12-21.md`.

| Gap / open item | Status | Owner / next step | Blocks |
|---|---|---|---|
| V2 leakage gate | FAIL — unchanged; no V2 data admitted | owner | V2-derived formal claims |
| V3 strict 22,696 (S2R4) admission | pending owner licence decision; accepted 0 | owner | formal V3 training |
| Zero-shot baseline | closed documentation (notes 33/34/35/315/324); noul default-yes per-index check open | follow-up only if needed | none for baseline reference |
| Trained position bias 4 arms × 2 seeds | measured but exploratory smoke: all 32/32 gate cells FAIL, 24/24 hard/long STOP | larger leakage-gated run before formal claim | RQ3 trained claim |
| Latency full matrix vs Jev | D20K 2.44× verified; 321/322 scaling + 318/319 archived branch partial; end-to-end pairwise arm open | latency owner | RQ2 resource-scaling claim (no separate RQ4) |
| Teacher 2-seed independent 3000 arms | exploratory, V2 lineage; note 78 artifact on teacher branch (`869b0d7`) | verify committed artifact + clean lineage | RQ1/RQ2 teacher claim |
| P2 formal 0.6B matched LoRA | preregistered, not launched; preflight/smoke verified; launch-time idle/no-peer, amended prereg merge and all-8-GPU window open | P2 owner; no relaunch here | formal P2 result |
| P2 W&B/training logs and checkpoints | RunLogger local source of truth; W&B optional `未开始`; host logs/checkpoints off-repo `未确认` | record provenance JSON/checkpoint hashes when a formal run launches | P2 audit trail |
| V3 plan reproducibility (130K) | plan files off-repo; hashes pinned only | publish plan artifact or freeze | RQ1 |
| Score ECE / calibration | provisional; blind eval needed | run notes 39/53 on frozen held-out | RQ2 calibration |
| Abstention eval (single positive arm) | partial | expand notes 237/30 | RQ1 |
| V2 split divergence | documented (`768c4e5…` vs `c4c07861…`); heldout pin updated | reconcile before any reuse | data |
