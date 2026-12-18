# Dataset lineage reconstruction — 2026-12-17

**Status:** 已完成 for the reconstruction below; no dataset was generated or
modified. **Issues:** #50, #68, #70, #158, #203, #207, #229, #232, #234, #237,
#298, #299, #377. **PRs:** none yet.

Machine-readable copy: `research/55-dataset-lineage.json`. Inventory and
fingerprints: `research/54-dataset-inventory.md` / `.json`.

Scope: reconstruct why each dataset family was created, which research question
and training run used it, and what was actually validated. Owner control labels
follow the research lead's ledger `research-audit/00-executive-map.md` in the
`krino-paper` repository (2026-12-17). Host names, hardware and absolute paths
are omitted.

## 1. Owner-control frame

The owner correction of 2026-12-17 records that Krino began as a black-box
investigation of Jev, moved to a replication attempt, and then paused because of
limited owner bandwidth; many later plans and experiments were agent-led beyond
direct oversight. The recorded owner windows are:

| window | direction | status |
|---|---|---|
| 2026-09-18 | original Jev mechanism/probing question | `USER-DIRECTED` (per owner correction; no verbatim prompt in repo) |
| 2026-09-19 onward | pivot to replication and 19-benchmark suite; later multi-task, synthetic, v3/v4 | `AGENT-PROPOSED` dataset/work choices; pivot not owner-ratified in the repo |
| 2026-10-28..10-30 | five-clause replication goal set by user; report/HTML/figure requests 2026-10-29 | `USER-DIRECTED` goal; specific dataset/arm choices `AGENT-PROPOSED` |
| 2026-11-02..11-23 | v3 residual, canonical v1/v2, tool-call, abstention, v4 plans/full-FT | `AGENT-PROPOSED`; no owner instruction recorded after 2026-10-30 |
| 2026-12-17 | control-recovery correction and audit | `USER-DIRECTED` |

Notes that assert owner approval for the research-use-only licence policy
(`research/30`), the per-row near-duplicate rule option C (`research/48`) and
the gate policy (`research/37`) are `CLAIMED-OWNER`, not confirmed by an
owner-authored record. They are marked that way below, not silently accepted.

### 1.1 Mapping to the research lead's four questions

- **RQ1 (observable Jev):** datasets are evaluation/probe inputs only (JevBench
  public 231, `corpus_full` in the high-K probe); the lineage adds no probing
  dataset and says nothing about Jev internals.
- **RQ2 (replication attempts):** benchmark loaders, residual/target corpora,
  synthetic corpus, apigen/long-context/typed-decisions, canonical v1/v2 and
  v3 plans. All were created for replication/decision-shape goals; none
  produced a clear JevBench gain over zero-shot readouts.
- **RQ3 (why training does not improve):** residual scaling/band/teacher ablations,
  synthetic benchmark-only ablation, ability-coverage and near-duplicate
  audits, and the score pilots are the relevant evidence; most are negative or
  diagnostic, not positive training datasets.
- **RQ4 (reproducibility):** `research/54` covers artifact identity; this note
  records the lineage gaps (run-to-data links, off-repo plans, v1 split drift)
  and the owner-control distinction.

## 2. Lineage at a glance

| dataset family | created (issue / date) | why (question) | control | main runs / use | validated? |
|---|---|---|---|---|---|
| benchmark loader registry (34 keys incl. 3 score-supply sources) | #20..#43, #158 (2026-09-19..10-28) | can trained heads beat zero-shot across 19/26 benchmarks? | `AGENT-PROPOSED` choices; goal `USER-DIRECTED` 10-28 | Phase A, `train_multitask` (`r2_reranker*.yaml`), `arch_*` sweep, epoch-10 schedule | in-distribution evidence; transfer **negative**; 3 score sources **unvalidated** |
| `corpus_full` (195,706) | #29/#97 (2026-09..10) | candidate parent pool for sampling/audit | `AGENT-PROPOSED` | never trained | measured only (audit/probe) |
| `residual_train_5000/20000` + `_jev` + band subsets | #207, `801a806` (11-03) | does a zero-gated residual head reach JevBench cc>=0.50, with more data/band/teacher? | `AGENT-PROPOSED` | residual manifest: B1/B2, D20K, band20k_u50, marker ablation #362, v4 legacy arms | **negative/null**; one abstention sub-arm confirmed |
| `label_target_30k` + `_jev` + noul variants | #207, `801a806`/`db66ac0` (11-03/04) | second 30K target + label-repair ablations | `AGENT-PROPOSED` | teacher30k, noul_union_marker/pooled; canonical target component | **negative** (`teacher30k` killed; `noul_union_marker` rejected); agree/mix50 unrun |
| synthetic corpus (23 domains, 230 files) | #50/#52 (09-21), #68/#70/#75, #138 | fill gaps in noul/score/contrastive/long-context/sequential data | `AGENT-PROPOSED` | multi-task configs, residual 20K, canonical v1/v2, benchmark-only ablation | **used at scale; no positive JevBench transfer**; benchmark-only null |
| apigen tool-call (5 files, 16,081) | #207, `db66ac0`/`ddbb487` (11-04) | cover Routing/SDE/policy/next-action shapes | `AGENT-PROPOSED` (note claims approval; unconfirmed) | canonical v1/v2, v4 plans, score pilots | coverage built; **v2 removes 6,580 (41%)**; no isolated gain |
| long-context + reasoning adapters (1,670 + mmlu_pro 9,965 + race_short 498) | #207, `db66ac0`/`15d40b3` (11-04) | JevBench hard tier is long-context K 6..20 | `AGENT-PROPOSED` | canonical v1/v2, score pilots, plans | included; **no hard-tier gain**; rubric issues in pilots |
| `typed_decisions` (8,000) | Phase A loader; #207 promoted (11-04) | multi-task cross-benchmark generalisation; permissive typed source | `AGENT-PROPOSED` | `r2_reranker4b.yaml`, multi-task, canonical, v4 val | included; **weak** v4 val 0.4878; label-string defects |
| abstention sets (3,000/set + paired splits + 5,800-pair instrument) | #232/#237 (11-06/07), `050feef` | answerable head and constructed unanswerable evaluation | `AGENT-PROPOSED` | residual `abstention20k` arm; v4 plans mask rows; instrument baseline | **one arm confirmed (3 seeds)**; instrument baseline only; 30K target unmet |
| canonical v1 (243,366) / v2 (234,285) | #229/#234/#235/#247 (11-06), #48 (11-15) | define "train on full data"; decontaminate; map abilities; near-dup policy | `AGENT-PROPOSED`; licence/option-C policy `CLAIMED-OWNER` | v4 judgement arm, v3 plans, coverage/audit | **contamination 0; held-out clean**; training did not improve JevBench; v1 split drift #377 |
| held-out (6,424), `dev_800` (828), `authored_holdout` (255), authored144 | #203 (10-30), #236, #298, ffdaab5 | higher-power dev/held-out instruments for 2-3 pp effects | `AGENT-PROPOSED` (#203 built "without waiting for author") | held-out exclusion in plans; dev_800 in eval/probe scripts | held-out ids reproduce; dev_800 used; **authored_holdout 255 unscored** |
| v3 cap-6 plans (a20k 20,000; full 130,701) | #370/#381 (11-15), ce2859f/116429a | one plan of record for v4 panel-2/full-FT/score-loss arms | `AGENT-PROPOSED` | a20k: p2_fullft_lr*, p2_armA/B/C, p2_lora2_fa83a43f_*; full leg 1: p2_fullft_full_lr1e-5_leg1 (1..543) | **partial**: a20k measured, full leg 2 skipped; plans off-repo |
| score-question generation pilot/round 2 | #156 open (10-28..11-06) | generate score questions over existing states instead of sourcing | `AGENT-PROPOSED` | **no training run** | pilot quality measured; "still not training data" |
| K-augment / score-form transforms | #130/#204 (10) | option-count robustness and score-form conversion | `AGENT-PROPOSED` | flag exists; **every headline run used fraction 0** | not validated |

## 3. Lineage records

### 3.1 Benchmark loader pool (`data/pipeline.py`)

Created across Phase A (#20/#25/#29/#34/#39/#40/#43) and expanded for
multi-task and score supply (#56/#57/#67-#70/#75/#95/#97/#106/#158). The three
score-supply sources (HelpSteer, WMT-DA, UltraFeedback) were added by `4b88091`
(2026-10-28, #158) to relieve score starvation; the score-balanced config's
score pool rose 39,357 to 114,340. Used by `train_multitask.py` configs
(`r2_reranker0.6b_choicebalanced.yaml`, `r2_reranker0.6b_scorebalanced.yaml`,
`r2_reranker4b.yaml`, `r2_reranker4b_bb4.yaml`), the round-2 `arch_*` sweep and
the epoch-10 schedule arm. Validated: in-distribution sweeps and readout
comparisons; transfer is weak (heads on the 26-task corpus 0.325-0.429 raw /
0.045-0.192 cc vs raw base 0.6407 on JevBench, research/11; epoch-10 reaches
69.24% in-distribution with JevBench flat near 0.506, research/17). Pre-#138
results carry up to 2.1% synthetic near-duplicate eval exposure (research/10).
No committed run shows the three new score sources improving accuracy.

### 3.2 `corpus_full` (195,706)

Parent candidate pool for sampling and corpus audit; never trained directly.
It was used by the residual builder, the `research/11` corpus audit and the
high-K probe (`research/14`).

### 3.3 Residual 5K/20K, band subsets and teacher labels

`801a806` (2026-11-03) added `build_residual_split.py`, `band_selection.py` and
`select_label_target.py`. `build_residual_split.py` grows the original 5,000
rows to 20,000 stratified by type/source; `label_corpus.py` adds Jev soft
targets; band subsets select by base `p(gold)`. The research question is the v3
residual line (`research/11`, `research/24`): can a zero-gated residual head on
frozen Qwen3-Reranker-4B reach JevBench cc >= 0.50, and do more data, band
selection or Jev labels help? Run links are in
`model/experiments/residual/manifest.jsonl`: B1/B2 (5K), D20K/D20K_bucketed
(20K), band20k_u50 (`band_up0.5`, 8,968 rows), length diagnostics, the six-head
marker-token ablation (`research/44`), v4 legacy listwise/pairwise arms, scan
arms and the three full-arm seeds. Validated: B1 killed; B2 +1.44 pp within seed
band confirmed at seeds 43/44; D20K delta 0.0000; band20k_u50 killed (0.4549);
v4 arms inconclusive; marker token unresolved; all stay at cc 0.43-0.46 below
the 0.50 bar. No positive scaling or band effect.

### 3.4 Target-30K and noul label-repair variants

Selected from `band_full_u50` by `select_label_target.py`, excluding residual
ids, stratified noul .32 / choice .60 / score .08; labelled with Jev in
`label_target_30k_jev`. The six variants (`_noul_agree`, `_noul_agree_mix50`,
`_noul_mix50`, `_noul_union_agree_mix50`, `_noul_union_mix50`, plus the
unlabelled base) exist to test dropping/mixing/unioning noul labels. Used by
`residual_teacher30k` (killed, cc 0.4300), `noul_union_marker` (rejected, cc
0.3926 vs 0.4318), `noul_union_pooled` (measured readout twin) and the canonical
v1/v2 `target_30k` component. No committed run uses the `_agree` or `_mix50`
variants. Jev agreement is 74.4% overall (noul 78.4%, choice 75.0%, score 54.2%
exact / 93.7% within one level).

### 3.5 Synthetic corpus (23 domains, 230 files)

Built by `d11c9f5` (2026-09-21) for #50/#52: 50K items with Jev soft labels and
contrastive/paraphrase/negation variants; expanded by #68 (reasoning-seeded
domains: MMLU, CSQA, LogiQA, ANLI), #70/#75 (long-context + sequential domains),
#104 (noul-to-choice augmentation sidecars), #120/#138 (cluster split) and #140
(duplicate `_family_idx` fix). It is the largest corpus share and feeds the
multi-task configs, residual 20K (1,141 ids) and canonical v1/v2. Validated:
the benchmark-only ablation in `research/50` (synthetic removed; 12,290 rows,
two epochs) reaches 157/231 at both 3e-5 and 1e-4 and does not beat the frozen
panel-2 average 159.0, so the synthetic share is not the cause of the transfer
gap. Coverage audit (`research/247`) calls the corpus a reading-comprehension
corpus (70% of Classification is heuristic-labelled synthetic free-form); 1,135
items have no jev soft label; the augmented label sidecars do not join loader
ids (`research/25`). Synthetic counts differ across notes (154,091 assembled in
`research/25`; 154,369 by-source in v1 per `research/48`/`247`); v2 keeps
152,807 synthetic-source rows and removes 1,562 near-duplicates.

### 3.6 APIGen tool-call files (16,081)

Created in #207 Workstream D (`db66ac0`, `ddbb487`, 2026-11-04): choice 1,937,
action 1,980, policy compliance 803, argument 6,575, next-action 4,786. The
purpose was to cover Routing, Structured Data Extraction, policy compliance and
after-result decisions missing from the 26-benchmark corpus. In canonical v1
they dominate Routing (19,033 records, mostly apigen) and SDE (6,586; 6,575 one
file). No dedicated training arm reports a tool-call gain. `research/48` shows
the five files share one template; v2 removes 6,580 of 16,081 (41%) as
near-duplicates of held-out rows, cutting Routing 24.4% and SDE 20.7%. The
score pilots found the policy/action scales flat (research/31/32).

### 3.7 Long-context and reasoning adapters

`data/long_context_choice.py` (commits `db66ac0`, `15d40b3`) converts HotpotQA
(423), MuSiQue (476), LongBench (426), 2Wiki (345), MMLU-Pro (9,965) and RACE
(498 over 144 passages) into choice items. The stated motivation in the module
and notes is JevBench's long-context hard tier (K 6-20, ~3.7K tokens in
research/11). They feed canonical v1/v2 and the score pilots. Validated:
coverage measured; v2 removes almost none (4 mmlu_pro, 0 others); no isolated
hard-tier gain; the score pilot/round2 found MMLU-Pro and LongBench rubric
disagreement / level concentration (LongBench level 2 = 96% in round2). MMLU-Pro
is short-context reasoning despite living under `long_context/`.

### 3.8 `typed_decisions` (8,000)

A permissive community dataset converted to `TypedQuestion` and promoted to a
first-class primary under #207. Included in `r2_reranker4b.yaml`, multi-task
runs, canonical v1/v2 and v4 validation. Validated weak: v4 val accuracy 0.4878
on 1,476 rows (research/49), below overall 0.6675; 665 ids removed as
duplicates against the 20K/30K in canonical v1; 124/70 string bool labels and
85/108 numeric string labels require coercion (research/25).

### 3.9 Abstention corpora and instrument

`build_abstention_sets.py` constructs 3,000 items per set from residual/target
donors (none_of_these, out_of_scope, insufficient; `answerable=false`; teacher
targets stripped); `build_unanswerable_pairs.py` builds paired edits
(support_removed, entity_corrupted); `build_abstention_eval.py` (`050feef`,
#237/#262) selects a 5,800-pair instrument (11,262 rows) with held-out clusters
removed. Used by the residual `abstention20k` arm (20K Jev + 2,549 abstention
negatives, eval base ids excluded; `confirm_abstention20k` seeds 43/44) — the
one confirmed positive: model AURC 0.4978/0.4611/0.4948 vs max-prob
0.6315/0.5872/0.6401 (`research/24`). The 5,800-pair instrument is constructed
and pre-registered, but only the frozen max-prob baseline ran (AURC 0.5447,
AUROC 0.5285); no trained answerable head line exists (`research/30`). The
#237 target of >=30,000 unanswerable rows was not reached (3,000/set + 513
constructed pairs). v4 plans retain masked rows; the judgement trainer added
the mask (#254); `research/51` drops 639 val rows as `answerable:false`.

### 3.10 Canonical v1 and v2

Canonical v1 (243,366) is the union of target-30K, residual-20K, typed-decisions,
synthetic, apigen, abstention, mmlu_pro, long-context and race-short with id
dedup and provenance tiers, built by `scripts/build_canonical_corpus.py`; v2
(234,285; 227,861 training) applies the per-row near-duplicate rule against the
frozen held-out (`research/48`). They were created to make "train on the full
data" well-defined, test JevBench contamination, map ability coverage (#247) and
feed the v4 judgement/panel-2 arms. Validated: exact JevBench contamination 0;
near-duplicate v2 removes 9,081 rows (3.7%) with zero direct held-out exposure;
v1 split labels drift on 591 abstention rows (#377); v2 identity is the kept-id
hash `85096d0e…`, not a committed file, and two byte-different v2 files exist
(same ids; 565 rows differ in `split`: GPU `768c4e53…` rebuilt split vs CPU
`c4c07861…` published split). Training results: judgement full-corpus
arm C regressed (135/231 vs frozen 149; p=0.0161); 20k subset 150/231; v4
panel-2/full-FT improve benchmark val (0.5696 -> 0.5822 at 3e-5, -> 0.6833 at
1e-5) while JevBench averaged stays 157.0-165.5 against frozen 159.0; score-loss
B is null and C moves RPS only (no exact trigger). No canonical-trained arm
shows a clear JevBench gain outside noise.

### 3.11 Held-out, dev_800, authored holdout

Held-out 6,424 ids / 928 clusters (`ffdaab5`) excludes whole `(source, group)`
clusters in every plan, the abstention instrument and the v2 near-dup rule.
`dev_800` (#298, 828 rows) was built from held-out plus authored_holdout to
resolve effects JevBench 231 cannot. Authored_holdout (255 items, #203) was
built to resolve a 10 pp claim and is recorded by the research lead as built
"without waiting for the author"; it has not been scored. Validated: held-out
ids reproduce (`492ee0af…`) but its recorded `corpus_sha256` 07600293 is the
pre-#260 artifact, not current v1 8eb3b2a4 (`research/47`); dev_800 is used by
panel-2/judgement development (`research/38`: B vs A +2.71 pp, p=0.121 on 812
rows, below floor and sign-disagreeing with JevBench); JevBench original has 24
constant-answer items (#288).

### 3.12 Training plans (v3 cap-6)

`ce2859f`/`116429a` (#370/#381, 2026-11-15) built one length-ordered,
option-permuted, template-capped plan from canonical v2. Seven plan hashes and
two polarity-key-equivalence pairs are in `research/50-plans.json`; plan files
and `PROVENANCE.json` are not committed. The research lead's read-only host
check (cited in their ledger) maps run directories to plans:
`p2_fullft_lr{1e-5,1e-5_w,2e-5,5e-5}`, `p2_armA_rescore`, `p2_armB`, `p2_armC`
and `p2_lora2_fa83a43f_*` name the v3 a20k plan `fa83a43f…` (eval full
`f369be84…`); `p2_fullft_full_lr1e-5_leg1` names full cap-6 `f369be84…` steps
1..543 of 1,086; `p2_fullft_score_soft_lr1e-5` contains only `PROVENANCE.json`
and no outputs. Validated: a20k 303-step arms measured; full cap-6 not
completed (leg 2 skipped); score-soft arms unrun.

### 3.13 Score-question generation pilot (#156)

Pilot (2,000 accepted from 2,064 calls, 63 degenerate rejected) and round 2
(`research/31`, `32`) generated score questions over canonical v1 states with
Jev labels and evidence-backed rubrics. Round 2 added a level-0 cap and
redesigned rubrics; its conclusion is "still not training data" because the
failures are structural in reasoning and apigen families. `#156` remains open;
no training run consumes these rows (the soft-target arm in `research/53` was
held/never ran and its host directory is empty). This line is measurement of
yield/quality only.

### 3.14 K-augmentation and score-form transforms

`data/k_augment.py` and `data/score_form.py` (issues #130/#204) are
training-time transforms, not committed dataset files. `research/17` records
that every headline run trained with `--k-augment-fraction 0`, so the lever was
never applied; the matched 4B option-count curve (0.977 -> 0.850 over K=4..80)
looks much better than the older 0.6B sweep the module's docstring describes.
No benchmark result was found for score-form conversion. Neither is validated.

## 4. What was actually validated

Confirmed or positive evidence:

- `abstention20k` arm across seeds 43/44: AURC 0.4978/0.4611/0.4948 vs
  max-prob 0.6315/0.5872/0.6401 (`research/24`).
- Canonical v1 has 0 exact JevBench contamination over 243,366 records;
  canonical v2 has 0 direct held-out exposure over 227,861 training rows.
- Held-out 6,424 id selection reproduces (`492ee0af…`).
- Benchmark loaders and ablations are usable for in-distribution diagnostics
  and readout/calibration comparisons.

Negative or null evidence (each with an aborted explanation):

- Residual scaling 5K->20K gave zero gain; band selection, teacher30k and
  noul-union arms failed their gates (`research/24`).
- Trained heads on the 26-task corpus were below the raw base on JevBench
  (0.325-0.429 raw vs 0.6407; `research/11`).
- Benchmark-only arm (no synthetic) did not beat frozen panel-2: 157/231 vs
  159.0 averaged (`research/50`).
- v4 canonical training improved benchmark val but not JevBench outside noise;
  score-loss B null, C RPS-only (`research/38`, `49`-`53`).

Built but never validated in a training run:

- score-generation pilot/round-2 rows (`#156` open);
- K-augmentation (fraction 0 in every counted run);
- score-form conversion;
- HelpSteer, WMT-DA and UltraFeedback score sources (wired into the
  score-balanced config, no committed arm result found);
- unanswerable synthesis beyond 3,000/set + 513 constructed pairs (`#237`);
- `authored_holdout` 255 items (not scored);
- full cap-6 plan / leg 2 and score-soft arms (no outputs);
- gold/teacher `mix50` soft-target variants (no committed arm).

## 5. Lineage gaps that block reconstruction

1. Earlier training runs (before the residual manifest and plan files) do not
   record a dataset hash or plan sha in the repository; only the residual arm
   manifest, `research/50-plans.json` and the host `PROVENANCE.json` files carry
   run-to-data links. A run name alone cannot be mapped to a corpus version.
2. Canonical v1 has two byte-different builds (`8eb3b2a4…` published vs
   `63b0f62b…` rebuilt, 591 abstention split rows, #377); the rebuilt file was
   not found on checked hosts, and the CPU input `abstention_train_30k.jsonl`
   matches the published split on all 591 rows. Canonical v2 has two
   materialisations differing on 565 of those rows (GPU `768c4e53…` vs CPU
   `c4c07861…`); held-out metadata records a stale corpus hash; `data/hf.lock`
   now pins both `teacher_labels/*` primary corpora after this audit (7
   docs/metadata/orphan remote files remain outside; see `research/54`).
3. Owner-control labels: post-2026-10-30 dataset and policy choices are
   `AGENT-PROPOSED` or `CLAIMED-OWNER`; the research-use-only licence policy
   and the v2 per-row rule await owner confirmation per the research lead's
   ledger.

## 6. Reproduction

```bash
python scripts/check_dataset_inventory.py --verify-local
python -m pytest tests/test_dataset_inventory.py -q
```

The lineage document itself is hand-reconstructed from the cited notes,
commits, issues and manifests; no generator script writes it. `research/54` and
its checker cover the artifact identities it cites.
