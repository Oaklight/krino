# Evidence Ledger — v0.3

Detailed claim-to-evidence matrix: [`paper/evidence-index.md`](evidence-index.md) (2026-12-21). This ledger is the short index; numbers, denominators, provenance and limits are in the matrix and linked notes.

| Claim | Evidence | Status |
|---|---|---|
| Jev primitives & latency 70–500 ms (vendor claim) | `research/00-overview.md`, `research/01-api-testing.md` | vendor claim, not our measurement |
| Canonical v1 243,366 (113,594 / 100,257 / 29,515) | `research/54-dataset-inventory.md`, `research/54-dataset-inventory.json`; sha256 `8eb3b2a4…` / rebuild `63b0f62b…` | verified; #377 591-row split drift documented |
| Held-out 6,424 ids sha `492ee0af…` | `model/experiments/canonical/heldout_6400.json` | verified |
| V2 per-row 9,081 removed → 234,285 (227,861 train) | `research/48-near-duplicate-remediation.md`, pin `c4c07861…`; `research/81` | verified forensic result; **V2 leakage gate FAIL, never waived** |
| V2 near-dup exposure: 20 cluster-only sub-threshold mates | `research/61-lora-retrospective-audit.md`, `research/79-v2-license-verdicts.md` | verified forensic result |
| V3 strict/exploratory tiers: S2R4 22,696; S4R5 65,039; R1 63,978 research-only; accepted 0 | `research/81-consolidation-and-experiment-index-2026-12-20.md`, `data/v3/evidence/*`, `research/v3-research-only-leakage-audit-v1.md`, `-v2.md` | verified gates; pending owner licence decision |
| Zero-shot 19-benchmark 16-entry averages 55.3 / 53.5 / 53.1 | `research/33-zero-shot-logit-baselines.md`, `model/experiments/logit_*.json` | verified zero-shot reference |
| Zero-shot JevBench 0.6B-Base: continuation 108/231, judgement 102/231, p=0.6241 | `research/315-qwen3-0p6b-base-zeroshot.md`, `research/324-zero-shot-closeout-2026-12-21.md`, `model/experiments/jevbench_*_qwen3_0p6b_base.json` | verified; committed copies redacted, hashes in note 324 |
| Zero-shot readout matrix 12 cells, anchor 0.641 vs 0.628 | `research/35-jevbench-readout-matrix.md`, `research/34-jevbench-zero-shot-logit.md` | verified reference |
| RQ2 architecture scaling 48 cells / 72 paired contrasts on V2-derived exploratory rows | `research/321-rq2-architecture-scaling.md`, `results/rq2_arch_scaling.json` sha `cb527e7e…`; independent verify | verified exploratory; not V3 input |
| RQ2 K sweep 72 new cells, K=8/64/128; cand-tree K=256 p50 1,099.9/1,119.9 ms (note 326; 322 slot-only 655.8 ms superseded) | `research/322-rq2-k-sweep-8-64-128.md`, `results/v2_exploratory/*` | exploratory |
| RQ2 high-K K=512 + repeat seeds 44/45 + order battery | `research/328-rq2-highk-repeat-order-2026-12-21.md`, `results/rq2_highk_20261221/*`, code `cb2267a` | exploratory; manifest UNVERIFIED; panel-2 K=512 refused; full-100 tree K=512 seeds 42-45 completed and gate FAIL; Panel-2 K=512 capacity-refused; K=256 repeat 8/8 completed; K=64 lf4 length intervention 16/16 completed, no gate rescued; round-2 20/20 complete (order seed1 no gate rescue; K256 lf4 worsens Tree flip); round-3 K304 complete 16/16 rc=0 (8 lf1 ok actual K=304 all gate FAIL; 8 lf4 pool_exhausted refused); round-4 K304 order-seed-1 and panel2_codeshuf completed 12/12 rc=0 (raw re-collected: 98 cells/84 unique ok/8,563 rows/150 paired; 8 old aliases removed); panel2_codeshuf worsens acc |
| P0-C candidate-isolated states × scalar/set head: exploratory diagnostic; isolated improves order agreement, not accuracy; epochs selected by test NLL | `research/413-p0c-isolated-set-factorial-results.md`, `results/p0c_isolated_set/*` | raw metric/CI arithmetic verified (139 test rows × seeds 42/43); val-only checkpoint selection not demonstrated; not validated result; no formal claim |
| P0-B permutation-augmentation seed45/46: negative at matched updates and equal forwards; 52/52 paired contrasts per seed raw-verified | `results/rq3_perm_analysis.json`, `results/rq3_perm_equal_analysis.json`, `experiments/rq3_p0b_independent_audit_2026-12-22.json`, `research/348-rq3-p0b-negative-review.md` | exploratory V2-derived; forward exposure and update count confounded in opposite directions; no formal claim; flip metric is all-q_type, not choice-only (see audit) |
| Position bias hard gate: all frozen 0.6B arms STOP; trained 32/32 FAIL; hard/long 24/24 STOP | `research/317-position-bias-hard-gate.md`, `317a`, `317b`, `results/position_bias/` | harness verified; trained arms exploratory smoke |
| 0.6B LM-head pilot: frozen arms 33–52%, no gain; trained proposal not started | `research/316-0p6b-lm-head-readout-pilot.md`, `results/lmhead/` | verified frozen pilot |
| D20K throughput 6.6→15.43 items/s (2.44×) | `research/13-throughput-levers.md`, `research/14-efficiency.md` | verified; full end-to-end matrix open |
| 318/319 latency trained table (archived branch) | `experiment/latency-length-matrix@8e373fa`, reports `research/318-*`, `319-*` on that branch | archived evidence; 319 quality `未确认` |
| Teacher pilot 240 rows (free Drex vs Jev): choice not separable; noul −0.113 | `research/76-jev-vs-drex-teacher-pilot.md`, `research/77-drex-deployments-correction-and-pairwise.md`, `results/teacher_pilot/`, `results/teacher_pairwise/` | pilot verified small-n; commercial run not authorized |
| Teacher/gold 2-seed arms (2,519 val): gold 0.285/0.360, teacher 0.459/0.475, hybrid 0.467/0.463 | `experiment/teacher-jev-drex-pilot@869b0d7` note 78 and `results/teacher_arms/` | exploratory, V2 lineage |
| P2 formal 0.6B LoRA: preregistered, not launched; preflight/smoke verified | `research/68`, `research/70`, `research/323`, `model/configs/exp_0p6b_matched_lora.json` sha `76972d1b…` | registered/blocked; no formal result |
| V3-only train/dev manifest v3-data-1.0.0 (1,098 rows) | `research/78`, `results/v3_production/V3_TRAIN_DEV_MANIFEST.v1.json` | verified gate; licence unresolved; not admitted |

Verify: `sha256sum` on the named JSONs; `git show <commit> --stat`; `python -m pytest tests/ -q`; `python -m pytest tests/test_experiment_index.py -q`.
