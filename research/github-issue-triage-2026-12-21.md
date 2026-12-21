# GitHub open-issue triage — 2026-12-21

Scope: read-only evidence audit of all 38 open issues in `Oaklight/krino` against `main` at `9e62c5d`, archived branches, current code/tests/results and the RQ1/RQ2/RQ3 semantic contract. No compute was used and no scheduled RQ1/RQ2/RQ3/calibration work was interrupted. Old issues are treated as unverified historical leads, not active blockers or scientific authority.

**Disposition (executed):** closed 3 objectively completed issues (#236, #299, #362); 27 live issues marked `deferred`/needs-revalidation and kept open with factual status where triage notes were useful; 8 epics kept open untouched. Final open count after actions: **35** (from 38).

## Rules applied

- `VERIFY THEN CLOSE`: acceptance is met by committed code/docs/results and (where applicable) tests; close with a factual evidence comment.
- `DEFER`: valid but non-blocking historical lead, not started, partially implemented, or needing revalidation against current Marker/Panel-2 paths. Keep open; label `deferred`; do not treat as active blocker.
- `EPIC`: tracking issue; keep open until its acceptance and children are met.
- Note: `#251` and `#254` target the old `model/scripts/train_listwise.py` path. Current Marker/Panel-2 work uses `model/scripts/train_panel2_lora.py` and the Panel-2/Marker readout/evidence paths; these issues are not active blockers for the scheduled RQ1/RQ2/RQ3 work.

## Table (every one of the 38 open issues)

| # | Title | Class | Current evidence / exact state on main `9e62c5d` | Dependencies / owner | Priority / action |
|---:|---|---|---|---|---|
| 19 | Epic: Decision model replication | EPIC | Tracking epic; no acceptance record to close | pointer to #73/#106/#230/#231 | keep open |
| 59 | Future: compact decision model (<10M params) | DEFER | Architecture research idea; already `deferred`; no implementation/result | model/research | keep open, deferred |
| 60 | Future: hybrid encoder-decoder decision model | DEFER | Architecture research idea; already `deferred`; no implementation/result | model/research | keep open, deferred |
| 73 | Epic: Training pipeline — supervised → multi-task → calibration → PEFT | EPIC | Tracking epic; children partly landed (#68/#70/#299) but epic acceptance not met | training owner | keep open |
| 74 | Literature review: LLM routing models and transferable calibration strategies | DEFER | No dedicated committed routing/calibration review located; `research/64-decision-model-landscape-2026-12.md` covers adjacent landscape only | research owner; revalidate | keep open, deferred |
| 76 | CLM-8B: open-source System One model with contrastive training | DEFER | No dedicated committed artifact located; old research lead | research owner | keep open, deferred |
| 97 | Data mixing: task/source ratio optimization | DEFER | `data/sampler.py` has type_ratios/synthetic_ratio baseline; no committed optimization experiment/result | data/training owner | keep open, deferred |
| 106 | Epic: Data pipeline — synthetic generation, augmentation, and mixing | EPIC | Tracking epic | data owner | keep open |
| 151 | Add bounded educational-quality score loader (FineWeb-Edu / DCLM) | DEFER | No FineWeb-Edu/DCLM loader in `data/sources.py` or `data/`; not started | data owner | keep open, deferred |
| 152 | Wire Open-Jev's CC0 score items into the score pool | DEFER | No Open-Jev score loader found; authored144 is a separate project-authored path | data owner | keep open, deferred |
| 153 | Add ASAP 2.0 essay scores | DEFER | No ASAP 2.0 loader found | data owner | keep open, deferred |
| 154 | Add DICES five-point safety severity | DEFER | No DICES loader found | data owner | keep open, deferred |
| 155 | Add TREC-COVID graded relevance | DEFER | No TREC-COVID loader found | data owner | keep open, deferred |
| 156 | Generate score questions over existing states and label with Jev | DEFER | Generator implemented in `data/score_generation.py` + `scripts/generate_score_questions.py` (commit `cc7e5cf`/`5a847c2`), tests `test_score_generation*.py` pass; pilot notes `research/31`/`32`; held-out agreement acceptance criterion not confirmed in report | data owner; revalidate before close | keep open, deferred |
| 161 | 8B LoRA run grows to 89 GiB and OOMs on fifth epoch | DEFER | Per-epoch `max_memory_allocated`/`reserved` logging exists (`model/training/memory.py`, `supervised.py:1409-1456`); no committed 10-epoch 8B finishing run proves plateau; old path inactive | training owner | keep open, deferred |
| 207 | Epic: Training tasks and dataset crafting | EPIC | Tracking epic | training/data | keep open |
| 229 | Epic: Canonical corpus and label verification | EPIC | Tracking epic; V2 gate remains FAIL and data decisions open | data owner | keep open |
| 230 | Epic: Backbone adaptation ladder — LoRA, then RL, then full SFT | EPIC | Tracking epic; historical LoRA results and P2 registered gate open | training owner | keep open |
| 231 | Epic: Benchmark expansion — Decision Index, held-out tracking, disclosure | EPIC | Tracking epic; #236 reconnaissance/spec is complete but epic children remain | model/research | keep open |
| 232 | Epic: Answerable head and unanswerable data | EPIC | Tracking epic; #237 partial | model/data | keep open |
| 236 | Decision Index reconnaissance and matched held-out spec | VERIFY THEN CLOSE (closed) | `69b17ed` added `research/26-decision-index-recon.md`, `research/27-matched-heldout-spec.md`; `27cc806`/`e047ddc` recorded licences in `research/28-decision-index-suite-licences.md`; acceptance is written finding + spec | complete | **closed with evidence comment** |
| 237 | Unanswerable synthesis and answerable head integration | DEFER | `model/scripts/build_unanswerable_pairs.py`, `tests/test_abstention_eval.py`, `test_answerable_head.py`, `research/30-abstention-eval-instrument.md` (5,800 pairs / 11,262 rows) exist; ≥30,000-row target unmet (`research/55`); answerable-head formal integration not complete | model/data; revalidate | keep open, deferred |
| 245 | Adapter inference: keep the 89 ms path with LoRA merged | DEFER | `research/26-adapter-folding.md`, `results/gate/adapter_fold*.json`, `tests/test_adapter_fold.py`, commits `9fd61d8`/`35213cd`: every targeted module folds, latency 89.1/88.8 ms, flips 1/231 and 4/231 top-2 ties. Comment kept open for trained-adapter parity; 89 ms baseline is superseded by later 133 ms baseline | model owner; needs-revalidation | keep open, deferred |
| 251 | Listwise trainer excludes noul | DEFER | Current `model/scripts/train_listwise.py:67` has `TRAINED_TYPES = ("noul","choice","score")`; #264 path and `tests/test_listwise_scripts.py` exist, but noul arm was not promoted (see issue comments); ownership/full-corpus decision unresolved; old listwise path, not current Marker/Panel-2 path | training owner; revalidate | keep open, deferred |
| 254 | Listwise trainer has no answerable mask | DEFER | `train_listwise.py` still uses `unanswerable_excluded()` (lines 71-99, 665) i.e. exclusion, not the requested mask; `model/scripts/train_judgement.py` masks `answerable=False` rows with tests; old listwise path not active RQ2/RQ3 blocker | training owner; revalidate | keep open, deferred |
| 273 | Hybrid backbone selects fused CUDA kernel by package presence | DEFER | No device guard in `model/src/backbone.py`/`architecture_policy.py`; kernel selection is in external transformers path; CPU torch CI installs no kernels; old environment bug, needs revalidation on current `transformers==5.21.0` setup | model owner | keep open, deferred |
| 276 | Residual-arm register status field has 31 values | DEFER | `model/experiments/residual/manifest.jsonl`: 129 rows, 32 distinct `status` values; proposed vocabulary migration not applied | research/owner | keep open, deferred |
| 281 | Provenance block records no licence | DEFER | `model/evaluation/run_provenance.py` has no licence parameter; logit eval scripts have no `--licence`; small non-blocking reproducibility follow-up | model owner | keep open, deferred |
| 282 | `code_commit` resolved at write time | DEFER | `run_provenance.py::build_run_provenance` still calls `resolve_code_commit(root, code_commit)` at write time; no module-level import-time commit or `source_hash`; no active experiment stopped | model owner | keep open, deferred |
| 288 | JevBench original tier: 24 items constant across continuation readouts | DEFER | Constant-cell table in `research/34` / `research/35` and `model/experiments/logit_prov/README.md`; judgement readout analysis in issue comments; native-readout follow-up cells still not committed | model/research | keep open (needs native follow-up) |
| 299 | Feed canonical corpus to judgement objective | VERIFY THEN CLOSE (closed) | Commit `ce2859f` (#370) adds `model/scripts/train_judgement.py`, `model/scripts/train_judgement_head.py`, `model/src/judgement_objective.py`, `model/src/judgement_readout.py`, `tests/test_judgement_trainer.py`, `tests/test_judgement_gate.py`, `tests/test_judgement_objective.py`; row-normalised loss, positive-base-rate scale/bias, prefix cache and `answerable=False` masking documented in module; targeted tests `43 passed, 4 skipped` | complete | **closed with evidence comment** |
| 306 | Wider reranker sweep (bge-minicpm, Qwen3-VL, jina) | DEFER | Explicitly deferred in issue comment; no wider-reranker result files on main | model/research | keep open, deferred (already labeled) |
| 324 | Judgement architecture: causal vs bidirectional + trained yes/no | DEFER | `research/38-judgement-architecture.md`, commits `d72ca1b`/`798350b`: A/B/J-R1/J-R2 recorded; B vs A null on JevBench and dev; adaptation arms C-F have no committed result | model/research; revalidate | keep open, deferred |
| 350 | Panel 2 silently drops items >26 options | DEFER | `model/evaluation/panel2.py::CODES` and `model/evaluation/panel2_states.py::EXTENDED_CODES` are now identical 84-symbol tuples (test `test_panel2_states.py` asserts 84); `eval_jevbench_panel2.py` records `option_count_out_of_code_range` as unscorable; duplication remains and no per-reason aggregate counter; no silent drop for ≤84 options | model owner | keep open, deferred (partial fix) |
| 361 | v3 residual run name/metadata disagree | DEFER | `model/experiments/residual/noul_marker_d20k_s42/jevbench.json` records `option_marker:false`, `readout:"last"`, `lora_rank:16` while `manifest.jsonl` row registers `--option-marker --noul-marker --rank 32`; directory still present and unused by active work (see #362/earlier comment); trap remains | owner/archivist | keep open, deferred |
| 362 | Marker-token ablation: six trained heads | VERIFY THEN CLOSE (closed) | Commit `d40d61b` (#372), `research/44-marker-token-ablation.md`, `results/marker_ablation/m151645.json`…`m151664.json`; six arms reported, all five non-default markers unresolved, default `<|im_end|>` stays; `tests/test_marker_token.py` + `test_option_marker.py` pass (`43 passed, 4 skipped` runner) | complete | **closed with evidence comment** |
| 377 | Canonical corpus rebuild: 591 abstention rows split drift | DEFER | `data/canonical_freeze_manifest.json` pins published v1 `8eb3b2a4…` and records rebuilt `63b0f62b…` rejected/absent; `research/54/63/66` document 591-row split-only drift; choice of split variant is an open data-governance decision, no code defect | owner/data | keep open, deferred |
| 398 | Batching payload/test follow-ups from #397/#400/#404 | DEFER | `train_panel2_lora.py` has `--phase-profile`, `chunking_this_rank` and chunk accounting; `tests/test_panel2_lora_rows.py` still contains `real_tokens_per_step` and chunking tests around lines 1911/2631; seven low-priority payload/test follow-ups not all evidenced in one commit | training owner | keep open, deferred |

## Calibration gaps audit (cross-issue)

No open issue in the 38 is a dedicated calibration tracker; the gaps appear in evidence and epics:
1. Score ECE/calibration on the frozen held-out remains provisional: `paper/evidence-index.md` §1/§5 and `paper/gap-matrix.md` ("Score ECE / calibration — provisional; blind eval needed"); `research/53-score-loss-arms.md` reports three arms with RPS improvement only for C, no final calibrated score claim.
2. Position-bias trained arms are exploratory smoke (`research/317a`/`317b`; 32/32 FAIL, 24/24 STOP); no clean-data calibration claim.
3. Zero-shot readout differences (`research/33/34/35/315/324`) limit calibration comparisons; 0.6B noul judgement per-index check remains open.
4. Teacher/gold 2-seed evidence is V2-lineage exploratory (note 78/325); no clean-data calibration result.
5. P2 formal registered 0.6B LoRA is unlaunched (`research/68/70/325`); calibration endpoints are specified but not measured.
No GPU run or recalibration was started by this triage. Recommended owner follow-up: one dedicated calibration tracking issue, referencing the above, only if it does not interrupt RQ1/RQ2/RQ3 scheduled work.

## Verification commands run

- `python -m pytest tests/test_judgement_trainer.py tests/test_judgement_gate.py tests/test_judgement_objective.py tests/test_score_generation.py tests/test_score_generation_wiring.py tests/test_marker_token.py tests/test_option_marker.py -q` -> `43 passed, 4 skipped`, exit 0.
- `python -m pytest tests/test_judgement_plan_source_split.py tests/test_marker_checkpoint.py tests/test_marker_hybrid_cache.py tests/test_abstention_eval.py -q` -> `15 passed, 4 skipped`, exit 0.
- Evidence paths and commits above checked against `main` at `9e62c5d`.
