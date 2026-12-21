# 326 — Archive push, RQ2/322 integration and final branch/worktree state (2026-12-21)

Status: `已完成`. Main was updated to include the vetted RQ2 report 321 and the companion K-sweep report/results 322; the archive branch was pushed; redundant remote/local branches and clean inactive worktrees were closed only after reachability checks. No data were admitted; V2 leakage gate stays `FAIL`.

## RQ2 and 322 integration

- `experiment/paired-per-item-probe` (`cef03af`, including its 320/322 commits) and `experiment/position-bias-hard-gates` (`36efeef`, including 317/321) were merged into `integration/rq2-20261221` over `main` at `fa4b47f`; the only text conflict was `research/README.md`, resolved as the union of index rows.
- One integration test needed a fix: `tests/test_position_bias_train.py::test_failed_check_or_missing_verifier_refused` had assumed the v3 verifier module was absent; main now provides it, so the test simulates the missing module with `sys.modules[..., "leakage_gate"] = None` and keeps the fail-closed assertion.
- `python -m pytest tests/ -q` on the merged tree: **2664 passed, 63 skipped, exit 0**.
- Main fast-forwarded `fa4b47f` → `3140236` and was pushed to `origin/main`.
- Zero-shot closeout artifacts were copied from `96d3bf1` into main with the home path redacted by `scripts/redact_provenance.py`; `--check` clean. Note 324 records original/committed hashes. P2 closeout is note 325; note 323 is reserved for the active position-bias branch's new pre-registration.
- `paper/evidence-index.md` is the unified scientific evidence matrix; `experiments/manifest.json` is the machine-checked experiment index (`tests/test_experiment_index.py`).

## Archive branch

- `archive/experiments-2026-12-20` was updated with `experiment/paired-per-item-probe@cef03af`, `experiment/position-bias-hard-gates@842e419`, and the RQ2 integration merge; the cumulative manifest lists 188 unique archived tips, all verified ancestors of the archive head.
- Pushed to `origin`: `origin/archive/experiments-2026-12-20` = `f80d595`.
- Before cleanup, 126 local/remote refs were checked: 0 unreachable from `origin/main` (`3140236`) or the pushed archive branch.

## Cleanup executed after reachability

- Worktrees: 24 clean inactive worktrees removed (including zero-shot `krino-wt-zeroshot`, P2 `krino-wt-69`, `krino-wt-0p6b-lmhead`, and the temporary RQ2 integration tree), after confirming no tmux session, no dirty files and reachability. 12 worktrees remain: main, archive, four active tmux sessions (position-bias, latency-matrix, v3-ingest, v3-registry), and the six dirty/protected worktrees (`krino-wt-71`, `krino-wt-evidence-audit`, `krino-wt-paired-probe`, two agent worktrees with changes, plus one clean agent worktree).
- Local branches: 12 remain — main, archive, the branches attached to the 10 remaining non-main/archive worktrees. Zero-shot and P2 branches were closed only after their tips were recorded on the pushed archive.
- Remote branches: 90 redundant `origin` heads deleted in three verified chunks; `origin` now holds only `main`, `gh-pages`, `archive/experiments-2026-12-20`. No force push was used.
- No dirty or active worktree was deleted, no unique commit was discarded (archive holds every tip), and no dataset or manifest was modified.

## Remaining open items

- Active RQ2/RQ3/RQ1 work: position-bias session's `842e419` (learning-strategy pre-registration) remains on its branch and is preserved; latency session's 318/319 remains active; ingest/registry worktrees remain active.
- P2 formal launch gates, V2 licence decision, zero-shot noul default-yes check and teacher artifact verification stay as listed in `paper/evidence-index.md` §5.
