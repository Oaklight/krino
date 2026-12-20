# Evidence Ledger — v0.2

| Claim | Evidence | Status |
|---|---|---|
| Jev primitives & latency 70–500ms | `research/00-overview.md`, `research/01-api-testing.md` | verified |
| Canonical v1 243,366 (113594/100257/29515) | `research/54-dataset-inventory.md`, `research/54-dataset-inventory.json` (sha 8eb3b2a4… / 63b0f62b…) | verified |
| Held-out 6424 ids sha 492ee0af… | `model/experiments/canonical/heldout_6400.json` | verified |
| V2 per-row 9081 removed → 234285 (227861 train) | `research/48-near-duplicate-remove-manifest.json` (sha 3ca8c3cd…), `research/73-*.md` in krino-wt-leakage | verified |
| V2 exploratory A/B counts | `research/48-near-duplicate-remove-manifest.md` table | verified |
| V2 materialisation split divergence | `research/54-dataset-inventory.md`, `research/67-coverage-gaps.md` | verified |
| Position bias numbers | `research/46-position-probes.md` lineage (#357) in position-bias worktree | verified |
| Latency 6.6→15.43 items/s 2.44× | `research/13-throughput-levers.md` | verified |
| HF oaklight/krino-data@c87b59e… 280 files / lock 273 | `research/54-dataset-inventory.md` §1 | verified |
| 0.6B/4B runs | commits c36a70e, 5673004 | verified |
| Teacher CE/KL independent3000 2-seed | [MISSING] no artifact found in teacher-pilot/v3-production at 2026-12-20 | unconfirmed |
| Trained 4-arms×2-seeds position | [MISSING] no artifact | unconfirmed |

Verify: `sha256sum` on JSONs; `git show <commit> --stat`; `git -C <peer> log --oneline -5`.
