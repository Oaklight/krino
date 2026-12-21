# Experiment archive manifest, 2026-12-20 (updated 2026-12-21)

Branch `archive/experiments-2026-12-20` keeps every branch tip below reachable through merge commits (`git merge -s ours`); no experimental snapshot depends on a long-lived branch. This file is cumulative: it keeps the refs recorded on 2026-12-20 and adds branches that advanced or were created afterwards. Every listed tip is an ancestor of this branch (verified: 0 missing). `gh-pages` is out of scope. Refs that point at the same commit share one row.

| refs | tip sha | date | subject |
|---|---|---|---|
| local:audit/v2-leakage-remediation | `c250064826e1d47b76a5edb39d09a80ae912cb74` | 2026-12-18 | Review abstention contract options, flagged rows and the P2 gate; extend the ledger |
| local:backup-236-dc8e3af | `dc8e3af1d39f050fe497c0ac670650c8f06b04bc` | 2026-11-06 | Explain the SGD leak behind the Decision Index hash mismatch |
| local:backup-data-freeze, local:data/storage-audit-reconcile | `4fca27c3f0237655afa55b78ecbf53fb3a3cc447` | 2026-12-18 | Correct final storage counts in freeze report |
| local:backup/local-main-pre-reconcile | `d352748736540efe15f8005a837b5121627c8e13` | 2026-12-18 | Merge data storage audit and canonical freeze into main |
| local:backup/pre-split-7a20b22, remote:backup/pre-split-7a20b22 | `2a4dc1708a36d512ac7a35a4d19e87b3f26ae3ca` | 2026-11-06 | Record the noul branch lineage before the split |
| local:bench/choice-mode-latency | `1a6affe5f388879fe1cfc478369a5109c91ceb23` | 2026-10-29 | bench_latency: --compile measured eager past torch's recompile limit |
| local:chore/vendor-yaml, remote:chore/vendor-yaml | `4f5c96d675b2d1bd18fbe97c2c98316f53ada836` | 2026-11-03 | Vendor zerodep yaml and drop the PyYAML import |
| local:data/canonical-artifact | `316476ddc1b0b2fee3d1baa73b5a3556361335c4` | 2026-11-06 | State that the per-source cluster view is not an artifact view |
| local:data/dev-800, remote:data/dev-800 | `4f7949448a6e2c3744e7b76f8af6e9fb938c06b5` | 2026-11-08 | Commit the 828-row development set and its manifest |
| local:data/issue-207-tool-call-decisions-3-4 | `62e7fef587f27c088f2cb44f68d6e7bc33a05f77` | 2026-11-04 | Add tool-call argument and after-result decisions (#207) |
| local:data/issue-235-dedup-contamination-audit | `6e81935a236982f5a6ef8a29efd496119d2cd687` | 2026-11-06 | Make the audit gate fail on missing sources and coverage loss |
| local:data/issue-237-abstention-eval, remote:data/issue-237-abstention-eval | `93807e9e65ed53354ab4b3d9690ecf0c280ac5f7` | 2026-11-06 | Lead the baseline with the anti-correlated subset AUROC |
| local:data/issue-247-ability-labels | `2979dc82f94c712b871d21be599c6f5c99215abd` | 2026-11-06 | Audit the 231 JevBench ability labels |
| local:data/issue-48-near-duplicate-remediation, remote:data/issue-48-near-duplicate-remediation | `2e583a556bbf03fd6609f3e24940162bd42e27fa` | 2026-11-15 | Freeze canonical corpus v2 with per-row near-duplicate removal |
| local:data/teacher-smoke | `9db962325301defed9eb0cf5694da23c3f6bc3c0` | 2026-12-18 | Add bounded novel-task teacher smoke pipeline |
| local:data/zerank-2, remote:data/zerank-2 | `f781f81c8cda1bbb1a57b939f00ce56bdb036c49` | 2026-11-08 | Record the four zerank-2 cells, judgement and continuation |
| local:docs-arch-fix2 | `978437840991d6b3a67467f6e2b86d6d40e12624` | 2026-10-28 | Stop concluding a 4B/8B ranking from an epoch-4 checkpoint |
| local:docs/13-shape-correction | `ab876faca24bedcb9f7ba25e1092af392c9f86af` | 2026-11-17 | Rewrite the throughput section against the twenty-step run and the fitted cost model |
| local:docs/51-projection-correction | `72ad4a0dfb3922e8089e95ec4c1777210e40ca7e` | 2026-11-16 | Correct the inter-file span and add the sub-window counts |
| local:docs/dataset-coverage-audit-2026-12-17 | `24918c8c11c4a8dfe810b9199c8e575c342398eb` | 2026-12-17 | Add dataset inventory, lineage and coverage-gap audit |
| local:docs/fsdp2-4b-results, remote:docs/fsdp2-4b-results | `ac58485de455dd66896ab240f2416458a9065769` | 2026-12-18 | Record bounded 4B FSDP2 world=4 one-step smoke results |
| local:docs/fullft-note | `3a64a4a65563a2a4960383179af475e6193eaadc` | 2026-11-16 | Use the val cell, anchor the floors, and name the four runs |
| local:docs/judgement-readout-report | `3f500178c1ba47c258e6fb42e47419bd800c0d0c` | 2026-11-15 | State what the quartile check excludes, not what it establishes |
| local:docs/krino-handoff-evidence-audit | `cf1d7a3504c32960771e09c90139e6325cf063d4` | 2026-12-18 | Update ledger: 0.6B LM-head lane complete but unreviewed (note 316) |
| local:docs/long-list-readouts-figure, remote:docs/long-list-readouts-figure | `d8940508b7001aa0494cd83940e9632b400b4618` | 2026-11-15 | Use the 200-item tier cell in the Why 52 note |
| local:docs/machine-roles, remote:docs/machine-roles | `e307afa2c1bf87029f4af3d4229217fc817cbf34` | 2026-11-06 | Document the three machines and the data path between them |
| local:docs/note53-scoreloss | `82543bbf06cd36c54afe2ed0dc2c8ac550abd462` | 2026-11-17 | Treat the p(gold) move as unresolved at the band estimation |
| local:docs/panel2-readout-note | `2050c391810882107787bb09287886a48f5b1086` | 2026-11-16 | Correct the natural-order direction and the removal count |
| local:docs/storage-compute-boundary | `3155e89db26dc9e7a8b331398a4cb4569f99247d` | 2026-12-18 | Clarify compute and persistent data storage boundary |
| local:docs/track-a-engineering-regression | `65e3690bf0c317887b3d7ae4ea0fc14293108646` | 2026-12-18 | Record Track A engineering regression results and FSDP2 deadlock blocker |
| local:exp/2507-band, remote:exp/2507-band | `d141a9c973127b014935d4c976ce9829a83cdb71` | 2026-11-08 | Record the two 2507 4B checkpoints and the provenanced Qwen3-4B control |
| local:exp/run-base-conditioned, remote:exp/run-base-conditioned | `ebf0133280db8107b5bff7063089f223240db3aa` | 2026-11-07 | Recover LoRA throughput: skip the discarded prefix pass, keep fixed shapes |
| local:experiment/0p6b-lm-head-readout | `914d56c8e5db3a614b0cde42ad9c662e887bbbff` | 2026-12-18 | Record 0.6B LM-head readout pilot: head validation, matched frozen arms, K sweep to 512, interaction and gated LoRA proposal |
| local:experiment/0p6b-stage1-results, remote:experiment/0p6b-stage1-results | `2f95f184c208fe5d0b7dd47ffd13f36a728f6f81` | 2026-12-18 | Remove stray note wording in stage-1 results |
| local:experiment/arch-explore-readout | `adf811d47ca64130178db6649b19bafee40b5487` | 2026-11-02 | Add the v3 redesign, architecture exploration, and the JevBench suite |
| local:experiment/joint-r1-r3 | `b82b527a8cc6a4e08bfa4c4cfc2e9a1d7ce360fd` | 2026-12-18 | Record the candidate-order-shuffled training control for H4 |
| local:experiment/latency-length-matrix | `8e373fa01a150011ef8e5940aab3711f59fc5580` | 2026-12-20 | Audit trained-head tables against raw gate files; add paired held-out plan and missing-artifact checklist (exploratory) |
| local:experiment/paired-per-item-probe | `443250bf10b4db2a511757664f2fdc7dc3ae3bd0` | 2026-12-20 | Add old-gate reproduction check and probe-vs-eval agreement artifacts |
| local:experiment/paired-per-item-probe | `cef03af535b4725bcd9106a478c160b2a28d5ebf` | 2026-12-20 | Add RQ2 K=8/64/128 paired sweep for Tree/Chain/Panel2/Marker on choice and V2 rows |
| local:experiment/position-bias-hard-gates | `103ea0f1c179a53a85eab953b69d335111a52158` | 2026-12-20 | Record hard-distractor and long-candidate gates on the eight trained adapters (gate-only, all STOP) |
| local:experiment/position-bias-hard-gates | `842e419e2b1b7f27d927f51672cf2c737552c562` | 2026-12-21 | Pre-register RQ2xRQ3xRQ1 Marker vs Panel-2 learning-strategy pilot (frozen head / joint / LoRA) |
| local:experiment/qwen3-0p6b-base-zeroshot | `96d3bf1166d32180746b58ef1acf8fb604739537` | 2026-12-18 | Record Qwen3-0.6B-Base zero-shot JevBench baseline (two readouts) |
| local:experiment/teacher-jev-drex-pilot | `869b0d767cc986e2770b7ba56992984d30af9c28` | 2026-12-19 | Note 78: cross-check of gold-only CE/KL/route grid |
| local:experiment/track-a-engineering, local:perf/panel2-frozen-reference | `0e03af0334c6b321ccff5a36d454c6ab84879c63` | 2026-12-18 | Record exact-row reference parity and bounded CLI check in note 71 |
| local:experiment/track-a2-exploratory-lora | `01d75454a911c3d4437d9b2f910ba79927267fb0` | 2026-12-18 | Add Track A2 paired readout evaluator and exploratory analysis |
| local:experiment/v3-gold-only | `d132fe6655fec0e16db352c4617dd57dc771c076` | 2026-12-19 | Record 3-epoch CE/KL/route independent evaluation; adapter loader, per-row dump, analysis script; scrub host names and paths |
| local:feat/307-reranker-ladder, remote:feat/307-reranker-ladder | `f4ee195b320687a368770064429f80129076b5f6` | 2026-11-08 | Record the reranker size ladder and withdraw the capacity inference (#307) |
| local:feat/324-judgement-arms, remote:feat/324-judgement-arms | `b0c7ee41adf731d7552addc400aa43333252ba0e` | 2026-11-09 | Record B against A on dev: parity, question moves to adaptation (#324) |
| local:feat/338-panel2-calibration, remote:feat/338-panel2-calibration | `facbbe593ea8d0a22c4dc4d22661612d46758e63` | 2026-11-09 | Note that the calibration cells predate the #347 tie rule (#338) |
| local:feat/blend-record-source | `fc808ea4518cd2c711ba692375019726a5126bc4` | 2026-10-29 | Add the evaluation bridge a score-first checkpoint needs |
| local:feat/cross-encoder-head | `3281f52218cb0a822454d5865290bf9b2ea3f693` | 2026-10-29 | choice prompts: keep the option inside the token budget |
| local:feat/dev-set-targets, remote:feat/dev-set-targets | `7f7d4cc67c2cfb5da37ba439d1ff0dba20412c74` | 2026-11-08 | Cap the per-source share in the dev-set sampler |
| local:feat/eval-dev-switch, remote:feat/eval-dev-switch | `5a72d0a862372e94f842787c0d57d9f393cd20b4` | 2026-11-08 | Let the continuation eval load the development set too |
| local:feat/holdout-c | `e594de0671cea746bd263d6c5dc2f72dd3612d46` | 2026-11-06 | Merge pull request #242 from Oaklight/research/229-data-card |
| local:feat/jevbench-judgement-readout, remote:feat/jevbench-judgement-readout | `b1ffdea14b773c3d0a9929245f9467e70a3929f3` | 2026-11-08 | Name the pair that is actually one item apart |
| local:feat/joint-decision-v0 | `3cc67171222e3293496c09024f7d98d8266a8138` | 2026-12-18 | Add Krino Architecture v0: single-forward joint decision model |
| local:feat/logit-prov-followup | `8023d1f79f838959be2acc61acd25afbe9214605` | 2026-11-07 | Correct the correlated-pair count to the whole original tier |
| local:feat/logit-provenance, remote:feat/logit-provenance | `b3607cfcada37d7089522e112d3326b0ed2155dc` | 2026-11-07 | Record variant, readout and tokenizer identity in provenance |
| local:feat/lora-kl-v4-trainers | `55297512f7441a9b44ee3cbb6cb6965771e7c0f9` | 2026-11-06 | Recover LoRA throughput: skip the discarded prefix pass, keep fixed shapes |
| local:feat/page-panel2, remote:feat/page-panel2 | `731fc297835c7e805fb4c2941f4f9f70c2886315` | 2026-11-09 | Type the panel 2 landing block and update the row count |
| local:feat/panel2-equal-steps | `31553786934f9539738ef315f0f0d2d169826617` | 2026-11-15 | Give every rank the same step count, and refuse impossible statistics |
| local:feat/panel2-full-finetune | `7b40550c808865ea9a39023cda600d0510a6c26b` | 2026-11-16 | Record what entered the calibration bins, and refuse an ambiguous resume |
| local:feat/panel2-plan-digest-pin, remote:feat/panel2-plan-digest-pin | `109f780b7b3a1f929ec11d8317af99de8e711dd3` | 2026-11-15 | Give every rank the same step count |
| local:feat/qwen35-loader | `93b4bb63835deeb2c07e1f5cfc569242d059d744` | 2026-11-04 | Cut residual inference latency from 1.29 s to 133 ms |
| local:feat/score-first-eval-bridge | `eee36233d63f4ebe18ebc414e54f24f970bb5b43` | 2026-10-29 | Read choice accuracy out of the score head during training eval |
| local:feat/score-loss-rps | `df328997aaf29aaa4dd2a8920bd8d4bd8a5dbdb5` | 2026-11-16 | Score the probe on each row's own codes, not the global code list |
| local:feat/split-seed-decoupling, remote:feat/split-seed-decoupling | `b869c7396817c12c637fadb587d1cb2b908a261e` | 2026-11-07 | Note the split variance in the confirm-stage records |
| local:feat/unified-joint-architecture-gate | `90f7f5b1ba317e6de1a8d4dfe53a19340819842f` | 2026-12-19 | Record GPU gate results: tree/fp32 parity, bf16 noise floor, order stability and K=2..512 cost on both 0.6B checkpoints |
| local:feature/326-dev-panel2 | `b68f26673cd6300af894ca00affc9fb3346b238d` | 2026-11-09 | Record the panel 2 against judgement dev comparison (#326) |
| local:feature/326-panel2-zeroshot, remote:feature/326-panel2-zeroshot | `7275e22aed29c9dfa635d1331b5e0795e46e3ea0` | 2026-11-09 | Record the panel 2 zero-shot matrix on JevBench (#326) |
| local:feature/329-readout-capacity, remote:feature/329-readout-capacity | `b0e0ed13bf94b6429c512424621f06529c2b373d` | 2026-11-09 | Fill the readout-by-capacity matrix on the reranker and general lines (#329) |
| local:feature/335-wave1-panel2, remote:feature/335-wave1-panel2 | `838125012ecb7a106fd3d64f5d53f9823ad0ebe3` | 2026-11-09 | Move the panel 2 read helpers where the tests can import them |
| local:feature/336-prompt-order | `d827bec5ab5a11a7f0b1db4f1cfb0bcedd6089f2` | 2026-11-09 | Record the panel 2 prompt-order cells for #336 |
| local:feature/337-multi-layer, remote:feature/337-multi-layer | `5cd0a8720dfc0e472f2e165ef0a9e60bffc4fffe` | 2026-11-09 | Move the panel 2 read helpers where the tests can import them |
| local:feature/337-multi-layer-rebase | `2a5d5280b68ba90cd35b887acf60fafb2e0e1338` | 2026-11-09 | Move the panel 2 read helpers where the tests can import them |
| local:feature/340-set-head, remote:feature/340-set-head | `aa7f2dca3ac33a0f40351cf82304c7945bd98a7e` | 2026-11-09 | Put the extraction recipe in the cache manifest and the config hash (#340) |
| local:feature/341-attention-mass, remote:feature/341-attention-mass | `43d746d0a4edda116e4523750058dfc1d3f89ca1` | 2026-11-09 | Mark the mass cell's post-run additions in its provenance |
| local:feature/342-cascade, remote:feature/342-cascade | `380993a1b563aecd3071501b5fc4f6fa2154fea9` | 2026-11-09 | Mark the untested hard-tier clause and project the trigger set (#342) |
| local:feature/347-panel2-tie-protocol | `b73a03a9fcced74f7605c8f3b14da1d831f4be52` | 2026-11-09 | Point the order-arms note at the adopted tie protocol (#347) |
| local:feature/blocking-frontier, local:pr359, remote:feature/blocking-frontier | `8c78074147a6d84644f6f886fb1de7eda92884fc` | 2026-11-10 | Declare the blocking generalisation gap and scope the capability cells (#357) |
| local:feature/bucketed-forwards | `267848d49df5cf4db77a42217b47fc4805a3f970` | 2026-11-17 | Fail the fit report when the trainer's constants cannot be read |
| local:feature/canonical-option-order, remote:feature/canonical-option-order | `c4870a54ada66b1d554361bb3aedea64de475838` | 2026-11-09 | Record the canonical-order premise in both arm files |
| local:feature/code-space-strings, remote:feature/code-space-strings | `f3f7c34d8ea4ae3c2390647822960c0c15167387` | 2026-11-09 | Test whether a code's lexical content matters: it does not (#354) |
| local:feature/code-strings, remote:feature/code-strings | `7e0493b0e1d4e06f8ecdc1e1bccb550e8868cf68` | 2026-11-09 | Verify the blocking frontier on all 200 items (#356) |
| local:feature/code-tiers, remote:feature/code-tiers | `3ad3208ca84b286b3101a2206c130c71f00bfb4f` | 2026-11-09 | Correct the scope note: the tier result transfers to CLINC (#354) |
| local:feature/data-supply-reporting | `a338d50e9663348d4e52c5f90191b35b880236f5` | 2026-10-28 | Report each type's pool against its per-epoch slots |
| local:feature/eval-score-metrics-rework | `97fab7ddcd4df86b89aba3e43b5868756eca2d9d` | 2026-10-28 | Report RPS and MAE per bucket, on top of the current breakdown |
| local:feature/fit-pairs-provenance | `508c7660359bfa91a462b525d95eb944bf72e244` | 2026-11-17 | Pin the forward with a presentation ordinal, and correct the fold description |
| local:feature/issue-237-unanswerable, remote:feature/issue-237-unanswerable | `fcbd0d0b5ec685e5ba2c718d7dc78c88c2dfbfd7` | 2026-11-06 | Keep the development split out of reported abstention numbers |
| local:feature/marker-ablation, remote:feature/marker-ablation | `f7ec10061586e69625cf3dec3f8449793549ca70` | 2026-11-10 | Add the marker-token override and the recipe config hash |
| local:feature/marker-encoder-readout | `8f3e4ccddddd35f29a51fbc405a8fa08cc0ea6fc` | 2026-11-04 | Add the held-out abstention split, strict counting, and fix the answerable BCE |
| local:feature/option-marker-readout | `6a76d8f86e9e1505b8d8dcbbe262747f159c9e16` | 2026-10-28 | Keep only the last LM-head logits in the backbone forward |
| local:feature/panel2-listwise-trainer | `31df6bae0e3bfb3017a5f968f30b1ea2b9d6615c` | 2026-11-15 | Pin the plan digest before any row is read |
| local:feature/position-probe, local:pr360, remote:feature/position-probe | `dff334a8f9a6d40f07c32ff74ab692a99d8010ed` | 2026-11-10 | Scope the capability cells to the CLINC150 distribution (#357) |
| local:feature/step-type-mix | `9fa1b0831e0c595ff958c2d3c557e26a5805c4d4` | 2026-11-17 | Test the composition wiring, not only its helpers |
| local:fix/310-readout-record, remote:fix/310-readout-record | `48d1700079da5f33ad3fdc790955c23780e569cb` | 2026-11-08 | Say what each historical judgement file actually stores (#310) |
| local:fix/calibration-reporting | `d9cdb151ce1ea02d478183232fe1c98d5739a791` | 2026-10-28 | Add a calibration and robustness evaluation script |
| local:fix/choice-balanced-caps | `828592e505d7c806e8bb110fc83180ffa95ba2a7` | 2026-10-28 | State what the choice-balanced arm actually varies, and fix two inert caps |
| local:fix/ci-stacked-pr-trigger, remote:fix/ci-stacked-pr-trigger | `e73c205f2cd6c02f79bb4be247cf259782b73635` | 2026-11-07 | Run CI on pull requests into any base branch |
| local:fix/decision-v1-unified-score | `963c41411b733b913a3dbcda6707546f5d0d5f16` | 2026-12-18 | Make large option sets (K up to 512) first-class: budget arithmetic, recorded context cuts, scaling benchmark, tests |
| local:fix/distributed-sync | `255835628a76220501c88325e1f6d20206404a0a` | 2026-10-28 | Address review: sync every optimizer tensor, equalize steps, rank-0 writes |
| local:fix/fsdp2-frozen-reference-sharding | `e6801727e5c96362fe8c286b9a93310e300589a2` | 2026-12-18 | Guard FSDP2 frozen reference against unequal rank forward counts |
| local:fix/judgement-code-commit-ancestry, remote:fix/judgement-code-commit-ancestry | `b5fd6ba3b71d97dd40a26befcc7e64c2726166b5` | 2026-11-08 | Say which launch wrote each 57c33df file |
| local:fix/k-augment-long-option-memory | `c2ebe323717f6bbf88aa230e76546b8f2111503d` | 2026-10-30 | k_augment: filter the drawn distractors, not the whole pool |
| local:fix/load-heads-silent-mismatch, remote:fix/load-heads-silent-mismatch | `2861f90c29c7dac6e837f808093e17b82fd24f6f` | 2026-11-03 | Resolve noul_rank the way the training harness does |
| local:fix/mem-peak-sampling | `06c075ed4bdc7e9dabf8f9fa21cee7595a366881` | 2026-10-28 | Address review: pair peaks with peaks and charge each phase its own memory |
| local:fix/noul-polarity, remote:fix/noul-polarity | `ef287dd3e52a4b55a7c490bae1a214cb952f484e` | 2026-11-08 | Answer a criteria-less noul item at Answer: instead of judging the word yes |
| local:fix/panel2-collective-guards | `b2ab374f190b08af6e103155d8654d8d2b7f497d` | 2026-11-16 | Close the three collective-guard gaps from review |
| local:fix/panel2-prompt-order-labels, remote:fix/panel2-prompt-order-labels | `bbe71a5061d8f3983ce29e4d885b900a1874195a` | 2026-11-15 | Label prompt-order variants on the dashboard and pin the landing to the shipped cell |
| local:fix/per-scale-temperature | `b812ffc6edc137fefe689d15b8e2c0254fcdc983` | 2026-10-29 | Replace the per-scale report with one measured on corrected labels |
| local:fix/split-checked-cache | `858a585747ea1b6094d5a1932de317a0ef5181e7` | 2026-10-28 | Run the loader's clustering in the checker, and bump the split cache version |
| local:fix/stsb-withheld-labels | `cd4db39cf8a13d9a0d616bab849142683d43346d` | 2026-10-28 | Say plainly that the read-path guard cannot repair an already-clamped corpus |
| local:followup/payload-labels | `7b3edb05d95c6e6c0a0d953ad512d4fd12236b94` | 2026-11-16 | Report the RPS share at the overall lambda, not at each block's own |
| local:integration/p1-audit-20261218 | `fa9288507a23e43d3e26923700b92d392c5d3e51` | 2026-12-18 | Add benchmark-family denylist and clean canonical v3 |
| local:integration/rq2-20261221 | `a9eca9058c30718d8f85a7fef2d20d873de3731f` | 2026-12-21 | Merge branch 'experiment/position-bias-hard-gates' into integration/rq2-20261221 |
| local:native-blend-rebase | `f1d3d69e29282f357845b790e28b3959990b3437` | 2026-10-29 | Make the blend artifacts name the right seed, and compute the rule's own table |
| local:policy/canonical-v2-active | `f1f4c1adeff2bfe3ead022f1873437809bafad73` | 2026-12-18 | Require active canonical v2 in corpus-consuming tools |
| local:pr396 | `7950a6642006ddd1f5283c927fd26e6ae585e819` | 2026-11-16 | Test the rank suffix at rank 1 and the write failure path |
| local:probe/state-length-padding | `9d1ecd2f069a58cb8d7c0afaaad8acbd06b68dcf` | 2026-10-30 | research/22: the padding cost is a read-out defect, and the cross-encoder does not have it |
| local:research/229-data-card | `25119107efb3d7380d35595ee87e3f27a085a64c` | 2026-11-06 | Record the research-use policy and resolve two licence verdicts |
| local:research/234-corpus-inventory, remote:research/234-corpus-inventory | `994a49bc8a3ded1fa95c111406edebac1a7ab600` | 2026-11-06 | Pass the corpus through tag(), reconcile the synthetic count, nest the first-pass headings |
| local:research/307-reranker-ladder-dev, remote:research/307-reranker-ladder-dev | `5f9fdae46df9a47f8b016a2c4d7f932e927c33ef` | 2026-11-08 | Record the polarity tie-break in the judgement provenance (#307) |
| local:research/37-margin-scale, remote:research/37-margin-scale | `cef1578774d55cdea99c8a8016c635457a709278` | 2026-11-08 | Put the gate margin on the scale the screen measures |
| local:research/59-decision-model-landscape-2026-12 | `72095726849c37fa3ca71b8ea3685eeb13cda8eb` | 2026-12-17 | Add December 2026 decision-model landscape report |
| local:research/60-multigpu-training-plan | `7a12a550f92cbe6652f818af7948e70a0128bb84` | 2026-12-17 | Add multi-GPU training efficiency audit and phased plan |
| local:research/61-lora-retrospective-audit | `fff8b458b31db7fc9ef580f702cbe45f4ae6e291` | 2026-12-17 | Add LoRA retrospective audit note and run matrix |
| local:research/benchmark-leakage-audit | `32ba0e1d883e40bf0cfe0341754ab0d41347ef99` | 2026-10-29 | Say what the audit found in the title, and split the 1,621 against #177's 1,379 |
| local:research/cross-encoder-note | `7618f3f1a1dc8af46bd58dc3ad56939a47c628f1` | 2026-10-30 | research/17: name the four decisions the measurements cannot make |
| local:research/jevbench-long-state | `15945fda708a19f1202b4776806cd78f634adca9` | 2026-10-30 | research/13: neither reference number appears on the live board |
| local:research/native-head-blend | `d16f189afbc980876174a3a2fe37a313cd165a20` | 2026-10-29 | Make the blend artifacts name the right seed, and compute the rule's own table |
| local:research/option-order-and-count | `19cc5e7de9663f898b891c023e07c9e53ae49332` | 2026-10-29 | Say that the zero flip rate is a count and max_tv is zero to five decimals |
| local:research/public-tier-power | `18d39330b6dc45d337e1253f8204fe88ac3ba8ef` | 2026-10-30 | research: the public tier sees a deficit but not a gain |
| local:research/routed-calibration | `06cb1d21340205eafb863940b64641b13516fe49` | 2026-10-29 | research/20: separate the map column, the per-type temperature, and the choice-set temperature |
| local:research/routed-calibration-review2 | `98dc5c23f788dc6d31c2d9eee028e4a0e6ba2967` | 2026-10-29 | research/20: name the primitive that fails, and commit the records |
| local:research/schedule-and-readout | `2c622e33b2534e20b86977bd05088d43cfd7decd` | 2026-10-29 | Update the clause-2 row to the corrected STS-B slice |
| local:research/score-calibration-ceiling | `363f0004395303f7bd96e1aa119084c369fc256b` | 2026-10-28 | Rewrite the calibration note around both 4B arms |
| local:research/score-vote-prior | `d24c82cb6e82d6622cff89a6e5c7c2311a6fb8aa` | 2026-10-29 | research/18: state the epoch-10 numbers the epoch-5 scale understated |
| local:test/issue-257-mutation-checks, remote:test/issue-257-mutation-checks | `a690089761d44a898229eb1c9e8658aaf2cf2a75` | 2026-11-06 | Add mutation checks for masked and excluded paths (#257) |
| local:tmp/check-ladder, remote:tmp/check-ladder | `d6cf04fe2d85cf4ecd8ee010781da4a9be302c91` | 2026-11-09 | Render the capacity ladder on the dashboard (#329) |
| local:training/fsdp2-full-ft, remote:training/fsdp2-full-ft | `edc0dde425350abb244989ae0ff4d8a8040aa7af` | 2026-12-18 | Add guarded FSDP2 fp32-master prototype for panel-2 full fine-tuning |
| local:worktree-agent-a2a5bbcdeb79f038c | `e0b7dec3c846feb75fd8e3244d3c04662ea427bf` | 2026-12-18 | Add canonical v2 leakage audit report and fail-closed gate |
| local:worktree-agent-a495b84aef16897b2 | `d27095a6933245c48ee36368f6c6e979287068c5` | 2026-12-18 | Add measured canonical v2 statistics audit |
| local:worktree-agent-a8680898e7907ffa5 | `9e1c8a8abfce153b8fae422a9a6ceb56f1aed874` | 2026-12-18 | Add cited decision-model training-dataset table |
| local:worktree-agent-a94e7e66dcd086730 | `e701736e78f1b1fe52452fddbc5967c268c53afd` | 2026-12-18 | Add Public Bench 1 and Krino Bench 1 manifests with fail-closed overlap gate |
| local:worktree-agent-ad6bd11161f3c3585 | `a4fb084cc71e4f1eda49251e16a80c49154cf0b1` | 2026-12-18 | Deduplicate recorded batches when resuming a plan |
| local:worktree-agent-af23450277a39aa5f | `58e8d4a2442fe52126621744127ab378214f0bfc` | 2026-12-18 | docs: survey decision-model training data disclosures |
| local:worktree-agent-af4261fec8bfec485 | `2cbc0c26c6b7f3f26affbd7263d62513cc331d62` | 2026-12-18 | Add benchmark-family denylist and clean canonical v3 |
| remote:backup-236-dc8e3af | `42661d3e036c8f11d94229e94abcc793739e4380` | 2026-11-06 | Explain the SGD leak behind the Decision Index hash mismatch |
| remote:bench/choice-mode-latency | `edfee15d779d7dbf5e2b705a2fcf7976ad3f0d9a` | 2026-10-29 | bench_latency: --compile measured eager past torch's recompile limit |
| remote:data/issue-235-dedup-contamination-audit | `982673da64a239b418241256ee7fa75a4ce8b0c1` | 2026-11-06 | Make the audit gate fail on missing sources and coverage loss |
| remote:docs-arch-fix2 | `8aff8ed60e30190e39b6d0ea9d8f6aed7a8d7ec2` | 2026-10-28 | Stop concluding a 4B/8B ranking from an epoch-4 checkpoint |
| remote:docs/architecture-figure-render-fix | `ea85557c8df0d1210068b1bf994375457b2d45b6` | 2026-11-15 | Fix the architecture figure's text layout |
| remote:docs/jevbench-status-dashboard | `6e07a66abdc627725fe47eee8ba30f66928b80f3` | 2026-11-15 | Publish the v1.7.3 JevBench reference and the new readout instruments |
| remote:docs/readout-taxonomy-figure | `55ce28dcfaf109ac479fd169ea7b539f8757163d` | 2026-11-15 | Add the readout taxonomy figure |
| remote:feat/blend-record-source | `da58642be18fec8c07ceabe4d3699470baf54ab5` | 2026-10-29 | Add the evaluation bridge a score-first checkpoint needs |
| remote:feat/cross-encoder-head | `3deecae56466b6db1989fbcd6eb8b32f1ab1f39c` | 2026-10-29 | choice prompts: keep the option inside the token budget |
| remote:feat/lora-kl-v4-trainers | `1dfa91c5006ee4766f40878a0a81ba37fbe1a901` | 2026-11-06 | Recover LoRA throughput: skip the discarded prefix pass, keep fixed shapes |
| remote:feat/qwen35-loader | `35b2e83a3d9d4d4c9dde483caa128fd6880a4d09` | 2026-11-04 | Cut residual inference latency from 1.29 s to 133 ms |
| remote:feat/score-first-eval-bridge | `7f1eabbb8c9f89b5c2b19b4910f42da9addc96bc` | 2026-10-29 | Read choice accuracy out of the score head during training eval |
| remote:feat/v4-heads-register | `509092106cefcf9a72e51456eb9f9692805fb72a` | 2026-11-05 | Address #223 review: JSONL loader for paired_mcnemar, explicit producers and inputs |
| remote:feature/326-dev-panel2 | `2d300fd96b2360f890eb4419cc65706d7562dc78` | 2026-11-09 | Record the panel 2 prompt-order cells for #336 |
| remote:feature/336-337-panel2-orders-reads | `66ee26b29faa6a9d00606fc23e4f2d03a6318d16` | 2026-11-15 | Move the panel 2 read helpers where the tests can import them |
| remote:feature/336-prompt-order | `1fd3e77add9c173b58cff11786253fd8cf171fde` | 2026-11-09 | Move the panel 2 read helpers where the tests can import them |
| remote:feature/data-supply-reporting | `755be25d331b36bc9e572e3a1e8c813a79b3c127` | 2026-10-28 | Report each type's pool against its per-epoch slots |
| remote:feature/eval-score-metrics-rework | `a406a7e25c36418bd80e8c87b8d328f604fc9808` | 2026-10-28 | Report RPS and MAE per bucket, on top of the current breakdown |
| remote:fix/calibration-reporting | `45810eef9f6fd56a8cf2d4eaa879c57dfe4a1c25` | 2026-10-28 | Add a calibration and robustness evaluation script |
| remote:fix/choice-balanced-caps | `d556c2af205b512fffe6c74c0d8af1e6b6bc0d95` | 2026-10-28 | State what the choice-balanced arm actually varies, and fix two inert caps |
| remote:fix/distributed-sync | `3d3703b0725a885523d397e4f479e6854da6db5a` | 2026-10-28 | Address review: sync every optimizer tensor, equalize steps, rank-0 writes |
| remote:fix/jevbench-noul-polarity | `2f90d34318dfe05a1ceedc7afe338e136c4259ab` | 2026-11-15 | Guard the label rule by shape and let both on-disk forms through |
| remote:fix/k-augment-long-option-memory | `bfeb2199664d642159c10ac7bc24c88a7a58bc7b` | 2026-10-30 | k_augment: filter the drawn distractors, not the whole pool |
| remote:fix/mem-peak-sampling | `68d02f2ee4cc8d38fd792bb9c5500c990b85f95f` | 2026-10-28 | Address review: pair peaks with peaks and charge each phase its own memory |
| remote:fix/per-scale-temperature | `8090959bd228bc97f2a9c58967af4d0845e4e83d` | 2026-10-29 | Replace the per-scale report with one measured on corrected labels |
| remote:fix/split-checked-cache | `058756a1b6c518fce0b02f57f1a5589d59a62c7b` | 2026-10-28 | Run the loader's clustering in the checker, and bump the split cache version |
| remote:fix/stsb-withheld-labels | `9062de9e1f1f313a5f70074d422572948b6ae03e` | 2026-10-28 | Say plainly that the read-path guard cannot repair an already-clamped corpus |
| remote:native-blend-rebase | `74969f94126970921339b3d7aa756fab4de03799` | 2026-10-29 | Make the blend artifacts name the right seed, and compute the rule's own table |
| remote:probe/state-length-padding | `33c2ee1e573c8036e93c75dacd50fed00d7783ac` | 2026-10-30 | research/22: the padding cost is a read-out defect, and the cross-encoder does not have it |
| remote:research/benchmark-leakage-audit | `17acac7e4045a0ea3e9fbf4effab5a49cf34bb82` | 2026-10-29 | Say what the audit found in the title, and split the 1,621 against #177's 1,379 |
| remote:research/cross-encoder-note | `88b06648856624c8484bdba8b2f57b4866c125d6` | 2026-10-30 | research/17: name the four decisions the measurements cannot make |
| remote:research/jevbench-long-state | `eff898611f9e62672217fd2a3e8ccb9d6e627c73` | 2026-10-30 | research/13: neither reference number appears on the live board |
| remote:research/native-head-blend | `4f45096b203c29f96dbf96689220300f007e262d` | 2026-10-29 | Make the blend artifacts name the right seed, and compute the rule's own table |
| remote:research/option-order-and-count | `da4504c6642b1628e7e742737333bd9227a6c3fc` | 2026-10-29 | Say that the zero flip rate is a count and max_tv is zero to five decimals |
| remote:research/public-tier-power | `a0b8317fbe04fe2fc8ccacd4cdd306795bb312e6` | 2026-10-30 | research: the public tier sees a deficit but not a gain |
| remote:research/routed-calibration | `336c365edbb0f235d71989c33bbec5d6777de38e` | 2026-10-29 | research/20: separate the map column, the per-type temperature, and the choice-set temperature |
| remote:research/routed-calibration-review2 | `5421f9ed25efeea30094d382fb4dce36c32c4cd1` | 2026-10-29 | research/20: name the primitive that fails, and commit the records |
| remote:research/schedule-and-readout | `2e3dba2a0640c4ac6ce4272a1cf8911a8393eada` | 2026-10-29 | Update the clause-2 row to the corrected STS-B slice |
| remote:research/score-calibration-ceiling | `2eb18a3053f8841d6119f541dd3a5648380742a9` | 2026-10-28 | Rewrite the calibration note around both 4B arms |
| remote:research/score-vote-prior | `e9040f22104a54274f431486f7256caca9bea6e4` | 2026-10-29 | research/18: state the epoch-10 numbers the epoch-5 scale understated |
| remote:worktree-issue-299-judgement | `dcd8e10283aa14866f694b8f41b0396b0c2121b1` | 2026-11-15 | Add the panel-2 listwise trainer with the plan reader |
