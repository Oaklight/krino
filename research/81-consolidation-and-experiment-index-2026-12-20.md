# Consolidation and experiment index, 2026-12-20

Scope: integration of the V3 branches into `main`, a project-wide branch disposition, and the experiment archive. Written by the integration coordinator. Main was fast-forwarded to the integration head and pushed to `origin/main`; the archive branch is local.

## V3 integration

Integrated branch tips, merged into `integration/v3-consolidation-20261220` on top of `main` at `5ae11a5`:

| branch | tip | content |
|---|---|---|
| `feat/v3-batch-registry` | `fcb7c63` | V3 recipes v3.0-v3.3, registry, tiling/allocation, batch lifecycle, S2R4/S4R5/R1 reports, strict5 repair |
| `feat/v3-batch-evaluation` | `16bf5ed` | independent leakage gate, full-row provenance audit, near-duplicate audit, research-use tier table |
| `feat/v3-ingestion-audit` | `490e776`, then `4e50fe9` | V2 row-level migration, intake pipeline, train_only profile, research-use licence tiers |
| `experiment/v3-lambda10-production` | `6d748c0` | production stage, V2 migration fix, V3-only train/dev manifest v3-data-1.0.0, teacher routing |
| `experiment/v3-free-generator-bakeoff` | `3ca8de8` | generator bake-off, allowlist, sharded runner, option shuffle |

Conflict resolution for the production merge: 33 add/add conflicts on files independently created on both sides. The owner-branch version was kept for each (registry, evaluation, intake, bake-off docs/tests); production-only modules (`data/v3/gates.py`, `gateway.py`, `gen_stage.py`, `generators.py`, `integrate.py`, `matched_gold.py`, `migrate_v2.py`, `option_shuffle.py`, `teacher_label.py`, `teacher_select.py`, `results/v3_production/*`, `probing/scripts/drex_*.py`, `tests/test_v3_*.py`, `tests/test_drex_*.py`) were kept. Production's manifest files were not edited.

Preserved constraints:

- Canonical V2 leakage gate stays FAIL (`data/v3/recipe.v3.1.json`-`v3.3.json` record `leakage_gate_status: FAIL`).
- No provisional or exploratory row is admitted: `results/v3_production/V3_TRAIN_DEV_MANIFEST.v1.json` keeps its licence_status (generator terms unconfirmed) and production manifest gates; the registry R1_research_only batch records `releasable: 0` and is not admitted.
- `experiment/v3-gold-only` (`d132fe6`) is not merged; it is archived and its commits remain reachable from the archive branch.

Checks run on the integration tree (exact head before this commit):

- `python -m pytest tests/ -q` -> 2531 passed, 63 skipped, exit 0 (run after merging `4e50fe9`, before adding this report).
- Recipe pins `data/v3/recipe.v3.0.sha256`-`v3.3.sha256` match their JSON files.
- V3 production manifests parse as JSON and keep their original file hashes (not rewritten).


## Project-wide experiment curation

Existing numbered reports in `research/` are the durable research write-ups (R1/R2/R3, architecture, latency, zero-shot, teacher, gold, position bias, V2 audit). Key topic entry points:

- Architecture and readout: `research/09-architecture-exploration.md`, `research/10-architecture-sweep-r2.md`, `research/12-marker-readout-result.md`, `research/38-judgement-architecture.md`, `research/49-judgement-readout-arm.md`, `research/50-panel2-readout.md`, `research/51-fullft-admission-score.md`.
- Position bias, option count and order: `research/15-option-order-and-count.md`, `research/40-panel2-order-arms.md`, `research/46-position-probes.md`; live RQ2 worktrees are preserved (below).
- Latency and efficiency: `research/14-efficiency.md`, `research/14-jev-highk-probe.md`, `research/29-lora-throughput-244.md`, `research/13-throughput-levers.md`; artifacts under `results/latency/`, `results/gate/`.
- Zero-shot and JevBench: `research/33-zero-shot-logit-baselines.md`, `research/34-jevbench-zero-shot-logit.md`, `research/35-jevbench-readout-matrix.md`, `research/36-reranker-size-ladder.md`, `research/24-v3-closeout.md`.
- Teacher and gold experiments: `research/68-0p6b-matched-controlled-rerun.md`, `research/69-fsdp2-full-ft-prototype.md`, `research/76-jev-vs-drex-teacher-pilot.md`, `research/77-drex-deployments-correction-and-pairwise.md`; artifacts `results/teacher_pilot/`, `results/teacher_pairwise/`.
- V2 audit, canonical corpus and licences: `research/16-corpus-leakage-audit.md`, `research/25-corpus-inventory.md`, `research/29-corpus-data-card.md`, `research/30-canonical-source-licences.md`, `research/30-abstention-eval-instrument.md`, `research/48-near-duplicate-remediation.md`, `research/54-dataset-inventory.md`, `research/55-dataset-lineage-reconstruction.md`, `research/66-canonical-freeze-and-data-governance.md`.
- V3 data: `research/71-v3-intake-audit.md`, `research/71-generator-bakeoff.md`, `research/78-v3-production-stage100.md`, `research/79-v2-license-verdicts.md`, `research/v3-research-only-leakage-audit-v1.md`, `research/v3-research-only-leakage-audit-v2.md`, `data/v3/evidence/*.md`; artifacts `results/v3_production/`, `results/v3_scale/`, `results/generator_bakeoff/`, `results/option_shuffle/`.

Historical snapshots not merged into main are preserved on `archive/experiments-2026-12-20` (head `4a2f3c1`): every unmerged local and `origin` branch tip is an ancestor of that branch through `-s ours` merge commits, and `research/80-experiment-archive-manifest-2026-12-20.md` on the archive branch lists every ref, tip sha, date and subject. `origin/gh-pages` (site deployment) is deliberately excluded from archive and cleanup. All branch tips below were verified reachable from main (integrated) or from the archive branch before any branch deletion.

### Branch disposition table

| kind | ref | tip | date | classification | worktree / note |
|---|---|---|---|---|---|
| local | `audit/v2-leakage-remediation` | `c250064` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-leakage |
| local | `backup-236-dc8e3af` | `dc8e3af` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `backup-data-freeze` | `4fca27c` | 2026-12-18 | archived (archive/experiments-2026-12-20) |  |
| local | `backup/local-main-pre-reconcile` | `d352748` | 2026-12-18 | archived (archive/experiments-2026-12-20) |  |
| local | `backup/pre-split-7a20b22` | `2a4dc17` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `bench/choice-mode-latency` | `1a6affe` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `chore/vendor-yaml` | `4f5c96d` | 2026-11-03 | archived (archive/experiments-2026-12-20) |  |
| local | `data/canonical-artifact` | `316476d` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `data/canonical-label-kinds` | `ba1c8b9` | 2026-11-06 | merged into main (integration) |  |
| local | `data/dev-800` | `4f79494` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `data/issue-156-score-generation` | `cf9f16b` | 2026-11-07 | merged into main (integration) |  |
| local | `data/issue-156-score-round2` | `f1e012e` | 2026-11-07 | merged into main (integration) |  |
| local | `data/issue-207-tool-call-decisions-3-4` | `62e7fef` | 2026-11-04 | archived (archive/experiments-2026-12-20) |  |
| local | `data/issue-235-dedup-contamination-audit` | `6e81935` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `data/issue-237-abstention-eval` | `93807e9` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `data/issue-247-ability-labels` | `2979dc8` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `data/issue-48-near-duplicate-remediation` | `2e583a5` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `data/storage-audit-reconcile` | `4fca27c` | 2026-12-18 | archived (archive/experiments-2026-12-20) |  |
| local | `data/teacher-smoke` | `9db9623` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-74 |
| local | `data/zerank-2` | `f781f81` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `docs-arch-fix2` | `9784378` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/13-shape-correction` | `ab876fa` | 2026-11-17 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/51-projection-correction` | `72ad4a0` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/architecture-figure-v4` | `d98ac3a` | 2026-11-07 | merged into main (integration) |  |
| local | `docs/dataset-coverage-audit-2026-12-17` | `24918c8` | 2026-12-17 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/fsdp2-4b-results` | `ac58485` | 2026-12-18 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/fullft-note` | `3a64a4a` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/jevbench-status-dashboard` | `f7de699` | 2026-11-15 | merged into main (integration) |  |
| local | `docs/judgement-readout-report` | `3f50017` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/krino-handoff-evidence-audit` | `cf1d7a3` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-evidence-audit; dirty worktree (preserve) |
| local | `docs/long-list-readouts-figure` | `d894050` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/machine-roles` | `e307afa` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/note53-scoreloss` | `82543bb` | 2026-11-17 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/panel2-readout-note` | `2050c39` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `docs/storage-compute-boundary` | `3155e89` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-73 |
| local | `docs/track-a-engineering-regression` | `65e3690` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-trackA-note |
| local | `exp/2507-band` | `d141a9c` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `exp/base-conditioned` | `e94716b` | 2026-11-07 | merged into main (integration) |  |
| local | `exp/run-base-conditioned` | `ebf0133` | 2026-11-07 | archived (archive/experiments-2026-12-20) |  |
| local | `experiment/0p6b-lm-head-readout` | `914d56c` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-0p6b-lmhead |
| local | `experiment/0p6b-matched-lora` | `64eb244` | 2026-12-18 | merged into main (integration) |  |
| local | `experiment/0p6b-stage1-results` | `2f95f18` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-69 |
| local | `experiment/arch-explore-readout` | `adf811d` | 2026-11-02 | archived (archive/experiments-2026-12-20) |  |
| local | `experiment/joint-r1-r3` | `b82b527` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-r1r3 |
| local | `experiment/latency-length-matrix` | `8e373fa` | 2026-12-20 | archived (archive/experiments-2026-12-20) | worktree krino-wt-latency-matrix; ACTIVE tmux session (preserve) |
| local | `experiment/paired-per-item-probe` | `443250b` | 2026-12-20 | archived (archive/experiments-2026-12-20) | worktree krino-wt-paired-probe |
| local | `experiment/position-bias-hard-gates` | `103ea0f` | 2026-12-20 | archived (archive/experiments-2026-12-20) | worktree krino-wt-position-bias; ACTIVE tmux session (preserve) |
| local | `experiment/qwen3-0p6b-base-zeroshot` | `96d3bf1` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-zeroshot |
| local | `experiment/teacher-jev-drex-pilot` | `869b0d7` | 2026-12-19 | archived (archive/experiments-2026-12-20) | worktree krino-wt-teacher-pilot |
| local | `experiment/track-a-engineering` | `0e03af0` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-trackA |
| local | `experiment/track-a2-exploratory-lora` | `01d7545` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-trackA2 |
| local | `experiment/v3-free-generator-bakeoff` | `3ca8de8` | 2026-12-19 | merged into main (integration) | worktree krino-wt-generator-bakeoff |
| local | `experiment/v3-gold-only` | `d132fe6` | 2026-12-19 | archived (archive/experiments-2026-12-20) | worktree krino-wt-gold-only |
| local | `experiment/v3-lambda10-production` | `6d748c0` | 2026-12-20 | merged into main (integration) | worktree krino-wt-v3-production |
| local | `feat/307-reranker-ladder` | `f4ee195` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/324-judgement-arms` | `b0c7ee4` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/338-panel2-calibration` | `facbbe5` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/blend-record-source` | `fc808ea` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/canonical-support` | `cc6e05e` | 2026-11-07 | merged into main (integration) |  |
| local | `feat/cross-encoder-head` | `3281f52` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/dev-set-targets` | `7f7d4cc` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/eval-dev-switch` | `5a72d0a` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/holdout-c` | `e594de0` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/jevbench-base-probs` | `ed55e96` | 2026-11-07 | merged into main (integration) |  |
| local | `feat/jevbench-judgement-readout` | `b1ffdea` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/joint-decision-v0` | `3cc6717` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-joint-v0 |
| local | `feat/logit-prov-followup` | `8023d1f` | 2026-11-07 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/logit-provenance` | `b3607cf` | 2026-11-07 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/lora-kl-v4-trainers` | `5529751` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/page-panel2` | `731fc29` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/panel2-equal-steps` | `3155378` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/panel2-full-finetune` | `7b40550` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/panel2-plan-digest-pin` | `109f780` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/qwen35-loader` | `93b4bb6` | 2026-11-04 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/scan-233` | `a3209f0` | 2026-11-07 | merged into main (integration) |  |
| local | `feat/score-first-eval-bridge` | `eee3623` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/score-loss-rps` | `df32899` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/split-seed-decoupling` | `b869c73` | 2026-11-07 | archived (archive/experiments-2026-12-20) |  |
| local | `feat/throughput-244` | `9299a70` | 2026-11-07 | merged into main (integration) |  |
| local | `feat/unified-joint-architecture-gate` | `90f7f5b` | 2026-12-19 | archived (archive/experiments-2026-12-20) | worktree krino-wt-architecture-gate |
| local | `feat/v3-batch-evaluation` | `16bf5ed` | 2026-12-20 | merged into main (integration) | worktree krino-wt-v3-eval |
| local | `feat/v3-batch-registry` | `fcb7c63` | 2026-12-20 | merged into main (integration) | worktree krino-wt-v3-registry; ACTIVE tmux session (preserve) |
| local | `feat/v3-ingestion-audit` | `4e50fe9` | 2026-12-20 | merged into main (integration) | worktree krino-wt-v3-ingest; ACTIVE tmux session (preserve) |
| local | `feat/v4-listwise-gate` | `29f4563` | 2026-11-05 | merged into main (integration) |  |
| local | `feat/v4-pairwise` | `bfcac0e` | 2026-11-05 | merged into main (integration) |  |
| local | `feature/251-noul-listwise` | `b8f52c3` | 2026-11-07 | merged into main (integration) |  |
| local | `feature/326-dev-panel2` | `b68f266` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/326-panel2-zeroshot` | `7275e22` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/329-readout-capacity` | `b0e0ed1` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/335-wave1-panel2` | `8381250` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/336-337-panel2-orders-reads` | `816f9ec` | 2026-11-15 | merged into main (integration) |  |
| local | `feature/336-prompt-order` | `d827bec` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/337-multi-layer` | `5cd0a87` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/337-multi-layer-rebase` | `2a5d528` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/340-set-head` | `aa7f2dc` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/341-attention-mass` | `43d746d` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/342-cascade` | `380993a` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/347-panel2-tie-protocol` | `b73a03a` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/blocking-frontier` | `8c78074` | 2026-11-10 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/bucketed-forwards` | `267848d` | 2026-11-17 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/canonical-option-order` | `c4870a5` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/code-space-strings` | `f3f7c34` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/code-strings` | `7e0493b` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/code-tiers` | `3ad3208` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/data-supply-reporting` | `a338d50` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/eval-score-metrics-rework` | `97fab7d` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/fit-pairs-provenance` | `508c766` | 2026-11-17 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/issue-236-decision-index` | `f5f34ac` | 2026-11-06 | merged into main (integration) |  |
| local | `feature/issue-237-unanswerable` | `fcbd0d0` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/issue-245-adapter-folding` | `7d6d4c1` | 2026-11-06 | merged into main (integration) |  |
| local | `feature/marker-ablation` | `f7ec100` | 2026-11-10 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/marker-encoder-readout` | `8f3e4cc` | 2026-11-04 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/option-marker-readout` | `6a76d8f` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/panel2-listwise-trainer` | `31df6ba` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/position-probe` | `dff334a` | 2026-11-10 | archived (archive/experiments-2026-12-20) |  |
| local | `feature/step-type-mix` | `9fa1b08` | 2026-11-17 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/256-items` | `5aa91f7` | 2026-11-07 | merged into main (integration) |  |
| local | `fix/269-torch-seed` | `abb324e` | 2026-11-07 | merged into main (integration) |  |
| local | `fix/310-readout-record` | `48d1700` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/calibration-reporting` | `d9cdb15` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/choice-balanced-caps` | `828592e` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/ci-stacked-pr-trigger` | `e73c205` | 2026-11-07 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/decision-v1-unified-score` | `963c414` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-p0-score |
| local | `fix/distributed-sync` | `2558356` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/fsdp2-frozen-reference-sharding` | `e680172` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-trackA-fix |
| local | `fix/judgement-code-commit-ancestry` | `b5fd6ba` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/k-augment-long-option-memory` | `c2ebe32` | 2026-10-30 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/load-heads-silent-mismatch` | `2861f90` | 2026-11-03 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/mem-peak-sampling` | `06c075e` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/noul-polarity` | `ef287dd` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/noul-val-scoring` | `f3bff30` | 2026-11-07 | merged into main (integration) |  |
| local | `fix/panel2-collective-guards` | `b2ab374` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/panel2-materialize-sys-path` | `f184ea2` | 2026-12-18 | merged into main (integration) |  |
| local | `fix/panel2-prompt-order-labels` | `bbe71a5` | 2026-11-15 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/per-scale-temperature` | `b812ffc` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/prereg-commit-sha` | `363baff` | 2026-11-07 | merged into main (integration) |  |
| local | `fix/split-checked-cache` | `858a585` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `fix/stsb-withheld-labels` | `cd4db39` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `followup/payload-labels` | `7b3edb0` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `integration/p1-audit-20261218` | `fa92885` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-75 |
| local | `integration/v3-consolidation-20261220` | `176dea5` | 2026-12-20 | integration branch | worktree krino-wt-v3-integration |
| local | `native-blend-rebase` | `f1d3d69` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `perf/panel2-frozen-reference` | `0e03af0` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-71; dirty worktree (preserve) |
| local | `policy/canonical-v2-active` | `f1f4c1a` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree krino-wt-72 |
| local | `pr359` | `8c78074` | 2026-11-10 | archived (archive/experiments-2026-12-20) |  |
| local | `pr360` | `dff334a` | 2026-11-10 | archived (archive/experiments-2026-12-20) |  |
| local | `pr396` | `7950a66` | 2026-11-16 | archived (archive/experiments-2026-12-20) |  |
| local | `probe/state-length-padding` | `9d1ecd2` | 2026-10-30 | archived (archive/experiments-2026-12-20) |  |
| local | `record/base-conditioned-failure` | `e90ec40` | 2026-11-07 | merged into main (integration) |  |
| local | `research/229-data-card` | `2511910` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `research/234-corpus-inventory` | `994a49b` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `research/307-reranker-ladder-dev` | `5f9fdae` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `research/31-experiment-register` | `8579ed0` | 2026-11-06 | merged into main (integration) |  |
| local | `research/37-margin-scale` | `cef1578` | 2026-11-08 | archived (archive/experiments-2026-12-20) |  |
| local | `research/59-decision-model-landscape-2026-12` | `7209572` | 2026-12-17 | archived (archive/experiments-2026-12-20) |  |
| local | `research/60-multigpu-training-plan` | `7a12a55` | 2026-12-17 | archived (archive/experiments-2026-12-20) |  |
| local | `research/61-lora-retrospective-audit` | `fff8b45` | 2026-12-17 | archived (archive/experiments-2026-12-20) |  |
| local | `research/benchmark-leakage-audit` | `32ba0e1` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/cross-encoder-note` | `7618f3f` | 2026-10-30 | archived (archive/experiments-2026-12-20) |  |
| local | `research/jevbench-long-state` | `15945fd` | 2026-10-30 | archived (archive/experiments-2026-12-20) |  |
| local | `research/jevbench-readout-matrix` | `4d265bd` | 2026-11-07 | merged into main (integration) |  |
| local | `research/judgement-matrix-288` | `4d265bd` | 2026-11-07 | merged into main (integration) |  |
| local | `research/krino-paper-writing` | `5ae11a5` | 2026-12-20 | merged into main (integration) | worktree krino-wt-paper-writing |
| local | `research/native-head-blend` | `d16f189` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/option-order-and-count` | `19cc5e7` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/public-tier-power` | `18d3933` | 2026-10-30 | archived (archive/experiments-2026-12-20) |  |
| local | `research/routed-calibration` | `06cb1d2` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/routed-calibration-review2` | `98dc5c2` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/schedule-and-readout` | `2c622e3` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/score-calibration-ceiling` | `363f000` | 2026-10-28 | archived (archive/experiments-2026-12-20) |  |
| local | `research/score-vote-prior` | `d24c82c` | 2026-10-29 | archived (archive/experiments-2026-12-20) |  |
| local | `research/v3-data-feasibility` | `5673004` | 2026-12-18 | merged into main (integration) | worktree krino-wt-v3-feasibility |
| local | `test/issue-257-mutation-checks` | `a690089` | 2026-11-06 | archived (archive/experiments-2026-12-20) |  |
| local | `tmp/check-ladder` | `d6cf04f` | 2026-11-09 | archived (archive/experiments-2026-12-20) |  |
| local | `tmp/corpus-profile` | `ff6dfeb` | 2026-11-15 | merged into main (integration) |  |
| local | `training/fsdp2-full-ft` | `edc0dde` | 2026-12-18 | archived (archive/experiments-2026-12-20) |  |
| local | `worktree-agent-a2a5bbcdeb79f038c` | `e0b7dec` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-a2a5bbcdeb79f038c; dirty worktree (preserve) |
| local | `worktree-agent-a495b84aef16897b2` | `d27095a` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-a495b84aef16897b2 |
| local | `worktree-agent-a7c18cab03f82e210` | `5673004` | 2026-12-18 | merged into main (integration) | worktree agent-a7c18cab03f82e210; dirty worktree (preserve) |
| local | `worktree-agent-a8680898e7907ffa5` | `9e1c8a8` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-a8680898e7907ffa5 |
| local | `worktree-agent-a94e7e66dcd086730` | `e701736` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-a94e7e66dcd086730 |
| local | `worktree-agent-ad6bd11161f3c3585` | `a4fb084` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-ad6bd11161f3c3585 |
| local | `worktree-agent-af23450277a39aa5f` | `58e8d4a` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-af23450277a39aa5f |
| local | `worktree-agent-af4261fec8bfec485` | `2cbc0c2` | 2026-12-18 | archived (archive/experiments-2026-12-20) | worktree agent-af4261fec8bfec485 |
| remote | `backup-236-dc8e3af` | `42661d3` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `backup/pre-split-7a20b22` | `2a4dc17` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `bench/choice-mode-latency` | `edfee15` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `chore/vendor-yaml` | `4f5c96d` | 2026-11-03 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `data/canonical-artifact` | `86fc1fe` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `data/canonical-label-kinds` | `ba1c8b9` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `data/dev-800` | `4f79494` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `data/issue-156-score-generation` | `cf9f16b` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `data/issue-156-score-round2` | `f1e012e` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `data/issue-207-tool-call-decisions-3-4` | `ddbb487` | 2026-11-04 | merged into main (integration) | remote ref |
| remote | `data/issue-235-dedup-contamination-audit` | `982673d` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `data/issue-237-abstention-eval` | `93807e9` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `data/issue-247-ability-labels` | `21f58cb` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `data/issue-48-near-duplicate-remediation` | `2e583a5` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `data/zerank-2` | `f781f81` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `dependabot/npm_and_yarn/web/npm_and_yarn-37caa6180f` | `6bf5ee7` | 2026-12-18 | merged into main (integration) | remote ref |
| remote | `docs-arch-fix2` | `8aff8ed` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `docs/architecture-figure-render-fix` | `ea85557` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `docs/architecture-figure-v4` | `d98ac3a` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `docs/fsdp2-4b-results` | `ac58485` | 2026-12-18 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `docs/jevbench-status-dashboard` | `6e07a66` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `docs/long-list-readouts-figure` | `d894050` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `docs/machine-roles` | `e307afa` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `docs/readout-taxonomy-figure` | `55ce28d` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `exp/2507-band` | `d141a9c` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `exp/base-conditioned` | `94ac179` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `exp/run-base-conditioned` | `ebf0133` | 2026-11-07 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `experiment/0p6b-matched-lora` | `64eb244` | 2026-12-18 | merged into main (integration) | remote ref |
| remote | `experiment/0p6b-stage1-results` | `2f95f18` | 2026-12-18 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `experiment/arch-explore-readout` | `9496fd2` | 2026-11-02 | merged into main (integration) | remote ref |
| remote | `feat/307-reranker-ladder` | `f4ee195` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/324-judgement-arms` | `b0c7ee4` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/338-panel2-calibration` | `facbbe5` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/blend-record-source` | `da58642` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/canonical-support` | `38578a6` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `feat/cross-encoder-head` | `3deecae` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/dev-set-targets` | `7f7d4cc` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/eval-dev-switch` | `5a72d0a` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/holdout-c` | `329f21c` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `feat/jevbench-base-probs` | `ed55e96` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `feat/jevbench-judgement-readout` | `b1ffdea` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/logit-provenance` | `b3607cf` | 2026-11-07 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/lora-kl-v4-trainers` | `1dfa91c` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/page-panel2` | `731fc29` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/panel2-plan-digest-pin` | `109f780` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/qwen35-loader` | `35b2e83` | 2026-11-04 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/scan-233` | `a3209f0` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `feat/score-first-eval-bridge` | `7f1eabb` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/split-seed-decoupling` | `b869c73` | 2026-11-07 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/throughput-244` | `9299a70` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `feat/v4-heads-register` | `5090921` | 2026-11-05 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feat/v4-listwise-gate` | `29f4563` | 2026-11-05 | merged into main (integration) | remote ref |
| remote | `feat/v4-pairwise` | `bfcac0e` | 2026-11-05 | merged into main (integration) | remote ref |
| remote | `feature/251-noul-listwise` | `b8f52c3` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `feature/326-dev-panel2` | `2d300fd` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/326-panel2-zeroshot` | `7275e22` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/329-readout-capacity` | `b0e0ed1` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/335-wave1-panel2` | `8381250` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/336-337-panel2-orders-reads` | `66ee26b` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/336-prompt-order` | `1fd3e77` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/337-multi-layer` | `5cd0a87` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/340-set-head` | `aa7f2dc` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/341-attention-mass` | `43d746d` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/342-cascade` | `380993a` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/blocking-frontier` | `8c78074` | 2026-11-10 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/canonical-option-order` | `c4870a5` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/code-space-strings` | `f3f7c34` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/code-strings` | `7e0493b` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/code-tiers` | `3ad3208` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/data-supply-reporting` | `755be25` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/eval-score-metrics-rework` | `a406a7e` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/issue-236-decision-index` | `5aa91f7` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `feature/issue-237-unanswerable` | `fcbd0d0` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/issue-245-adapter-folding` | `7d6d4c1` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `feature/marker-ablation` | `f7ec100` | 2026-11-10 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `feature/marker-encoder-readout` | `41549d3` | 2026-11-04 | merged into main (integration) | remote ref |
| remote | `feature/option-marker-readout` | `db77694` | 2026-10-28 | merged into main (integration) | remote ref |
| remote | `feature/position-probe` | `dff334a` | 2026-11-10 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/269-torch-seed` | `abb324e` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `fix/310-readout-record` | `48d1700` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/calibration-reporting` | `45810ee` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/choice-balanced-caps` | `d556c2a` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/ci-stacked-pr-trigger` | `e73c205` | 2026-11-07 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/distributed-sync` | `3d3703b` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/jevbench-noul-polarity` | `2f90d34` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/judgement-code-commit-ancestry` | `b5fd6ba` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/k-augment-long-option-memory` | `bfeb219` | 2026-10-30 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/load-heads-silent-mismatch` | `2861f90` | 2026-11-03 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/mem-peak-sampling` | `68d02f2` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/noul-polarity` | `ef287dd` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/noul-val-scoring` | `f3bff30` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `fix/panel2-materialize-sys-path` | `f184ea2` | 2026-12-18 | merged into main (integration) | remote ref |
| remote | `fix/panel2-prompt-order-labels` | `bbe71a5` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/per-scale-temperature` | `8090959` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/prereg-commit-sha` | `363baff` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `fix/split-checked-cache` | `058756a` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/stsb-withheld-labels` | `9062de9` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `fix/type-distribution-reporting` | `d623557` | 2026-10-28 | merged into main (integration) | remote ref |
| remote | `gh-pages` | `9c7a4d5` | 2026-12-18 | deployment branch, preserved | excluded from archive and cleanup |
| remote | `main` | `5673004` | 2026-12-18 | merged into main (integration) | remote ref |
| remote | `native-blend-rebase` | `74969f9` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `probe/state-length-padding` | `33c2ee1` | 2026-10-30 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `record/base-conditioned-failure` | `e90ec40` | 2026-11-07 | merged into main (integration) | remote ref |
| remote | `research/229-data-card` | `bb44153` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `research/234-corpus-inventory` | `994a49b` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/307-reranker-ladder-dev` | `5f9fdae` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/31-experiment-register` | `8579ed0` | 2026-11-06 | merged into main (integration) | remote ref |
| remote | `research/37-margin-scale` | `cef1578` | 2026-11-08 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/benchmark-leakage-audit` | `17acac7` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/cross-encoder-note` | `88b0664` | 2026-10-30 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/jevbench-long-state` | `eff8986` | 2026-10-30 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/native-head-blend` | `4f45096` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/option-order-and-count` | `da4504c` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/public-tier-power` | `a0b8317` | 2026-10-30 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/routed-calibration` | `336c365` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/routed-calibration-review2` | `5421f9e` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/schedule-and-readout` | `2e3dba2` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/score-calibration-ceiling` | `2eb18a3` | 2026-10-28 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `research/score-vote-prior` | `e9040f2` | 2026-10-29 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `test/issue-257-mutation-checks` | `a690089` | 2026-11-06 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `tmp/check-ladder` | `d6cf04f` | 2026-11-09 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `training/fsdp2-full-ft` | `edc0dde` | 2026-12-18 | archived (archive/experiments-2026-12-20) | remote ref |
| remote | `worktree-issue-299-judgement` | `dcd8e10` | 2026-11-15 | archived (archive/experiments-2026-12-20) | remote ref |

### Active sessions and worktrees (preserved, not touched)

- tmux sessions: `krino-v3-registry` (feat/v3-batch-registry), `krino-v3-ingest` (feat/v3-ingestion-audit, has uncommitted files preserved), `krino-train-architecture` (experiment/position-bias-hard-gates), `krino-train-latency` (experiment/latency-length-matrix).
- Dirty worktrees preserved as found: `krino-wt-71` (perf/panel2-frozen-reference), `krino-wt-evidence-audit` (docs/krino-handoff-evidence-audit), `krino-wt-v3-ingest`, and the two `.claude/worktrees/agent-*` entries with local changes.
- No branch with an attached worktree or dirty tree is deleted. No repository data, manifest or result file is modified.

## Actions executed after verification

- `main` fast-forwarded from `5ae11a5` to the integration head (this report's commit) and pushed to `origin/main` (remote was unchanged at `5673004` before the push).
- Worktrees removed only when clean, merged into main, and with no active session: generator-bakeoff, paper-writing, v3-eval, v3-feasibility, v3-production, v3-integration. One missing scratchpad worktree record was pruned.
- Local branches: 185 before cleanup, 35 after. Every deleted branch tip was verified reachable from `main` or from `archive/experiments-2026-12-20` first. The 35 kept branches are `main`, the archive branch, and branches attached to the 33 preserved worktrees (active sessions, unmerged, or dirty).
- Remote branches: 30 merged tips deleted from `origin`; 92 remote heads remain (unmerged unique tips, preserved worktrees/active sessions, `gh-pages`, `main`). Remote unique tips were not deleted because the archive branch is kept local and was not pushed.
- Archive branch `archive/experiments-2026-12-20` (head at the manifest commit) holds every unmerged local and remote tip reachable; no branch data was discarded.
