# Evidence Ledger

Each claim → file:line or file hash. [PROVISIONAL] = peer worktree not yet ingested.

| Claim | Evidence |
|---|---|
| Jev primitives & latency | `research/00-overview.md`, `research/01-api-testing.md` |
| Canonical v1 243,366 breakdown | `research/54-dataset-inventory.md`, `research/54-dataset-inventory.json` |
| HF revision c87b59e… 280 files | `research/54-dataset-inventory.md` §1 |
| v1 published vs rebuilt sha diff 591 rows | `research/54-dataset-inventory.md`, issue #377 |
| Held-out 6,424 ids sha 492ee0af… | `model/experiments/canonical/heldout_6400.json` |
| v2 234,285 kept / 227,861 train | `research/48-near-duplicate-remove-manifest.json`, `research/54-dataset-inventory.md` |
| Coverage gaps (synthetic 65%, etc.) | `research/67-coverage-gaps.json` |
| 0.6B / 4B training runs | commits c36a70e, 5673004 |
| Position bias note 317 | [PROVISIONAL] `~/projects/krino-wt-position-bias/research/46-position-probes.md` etc. |
| Latency note 318 | [PROVISIONAL] `~/projects/krino-wt-latency-matrix/results/latency/` |
| Teacher/V3 note 78 | [PROVISIONAL] `~/projects/krino-wt-teacher-pilot/`, `~/projects/krino-wt-v3-production/` |

Verification: `sha256sum` of cited JSONs; `git show <commit> --stat`.
