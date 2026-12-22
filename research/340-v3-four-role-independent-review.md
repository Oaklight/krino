# 340 — Independent review of four-role V3 materialized plans, near duplicates, and option overlap

Status: independent leakage/provenance verification `已完成`; manifest
`leakage_gate` remains `UNVERIFIED` (not changed by reviewer); formal
calibration/900-step/P2 remain `阻塞`. Scope: CPU-only, read-only audit on the
shared CPU host; no GPU, training, push, merge, or peer-worktree edits.

Audited peer commit: `80d70fffbc16125957d3381eeb29e65e86fa3319` (with gate
optimization `1ff2ac20141e2049cc9d0b46490653506d1883bd`) on
`experiment/contract-eval-wiring`. Independent bound report:
`experiments/v3_four_role_independent_leakage_audit_2026-12-21.json`
(file sha256 `7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6`;
body digest `b8ad65379bf56779ce98bc6c7f0d936ddbe1da087b34c59eea1a15e5440a377f`).
Reproduced in `tests/test_v3_four_role_independent_audit.py`.

## 1. Source bytes and four-role split

- Clean V3 source: `a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf`
  (120,801,184 B, 62,421 rows; build manifest `5e1696c1...`); frozen V2 input
  `c4c07861...` (520,309,688 B, 234,285 rows); denylist `e9a9df6b...`.
  Independent streaming allow-filter reproduced the exact clean hash with 0
  line mismatches / 0 trailing bytes.
- Four-role corpus `v3_four_role_corpus.jsonl`: sha256
  `65e2e3abb239ecf6cef7c6dfec6e9bac3956af85e7ca2ef7d1e2f44b369d0092`;
  role assignment manifest `58e6af26...`; every row equals the clean source row
  except the `split` field, which matches the whole-domain assignment.

| role | domains | rows | groups | normalized states | choice / noul / score |
|---|---|---:|---:|---:|---|
| calibration | education_assessment, game_strategy | 13,611 | 392 | 1,174 | 3,870 / 7,784 / 1,957 |
| eval | multi_agent_coordination, navigation_planning | 13,929 | 400 | 1,199 | 3,929 / 8,000 / 2,000 |
| model_selection | product_categorization | 6,985 | 200 | 600 | 1,985 / 4,000 / 1,000 |
| train | resource_management, safety_moderation, sequential_action, spatial_reasoning | 27,896 | 800 | 2,392 | 7,909 / 15,992 / 3,995 |

All six pairwise cross-role overlaps are 0 for exact ids, groups, normalized
states and exact states. No original clean-V3 test row was used as a role label.

## 2. Materialized plans

Each plan was parsed independently and compared row-by-row with the four-role
corpus: ids, split, q_type, group, normalized state, instructions, option-text
multiset and gold option all match (0 mismatches; duplicate option-text ids 0;
masked answerable=false 0). Plan record/row counts, bytes, and SHA-256 match
their manifests; every manifest records `leakage_gate: UNVERIFIED`,
`gate_status: not_run`, and `independent_leakage_report: null`.

| role | rows | records | bytes | plan sha256 | manifest sha256 |
|---|---:|---:|---:|---|---|
| calibration | 13,611 | 34,480 | 93,111,411 | `2c72beef764ac38dd9b93b32393017c163eb2d22d21b7f994a435c900194b689` | `4c2f14711f9435be01498ae0ca7d06f7bacc534b8c7c877c9fd5cba7700f9ad7` |
| eval | 13,929 | 34,162 | 142,614,564 | `8e4841d0f9795308d0ea66252b7643d2d7eb103637674a7948884e198b50c1f3` | `a41e6ac5a682de6561282b09f91c6ed132e7e070a13f8318aa6ae8fd2630acdd` |
| model_selection | 6,985 | 17,904 | 41,505,523 | `149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b` | `cdf395722d05b55fc043ca0f7bfcbb5807cda4241a3fa5bd12e2be425c97c664` |
| train | 27,896 | 69,495 | 224,459,644 | `af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139` | `dc41372367344c44887057d949b9b3e6c6f6fe15a16b14be80f5cbfc0d95d4f1` |

Combined `v3_four_role_plan_all.jsonl`: 501,691,142 B, 156,041 lines, sha256
`a22e6affa02dedbb312493ef2d5181d5bbded9528e97bd7ad38b50d3e92d67cd`.

## 3. Near duplicates and option overlap (independent)

Near-duplicate method: independent exact rare-prefix candidate filter that is
sound for Jaccard >= 0.8, followed by exact set-Jaccard verification; token
5-grams and char 5-grams for non-ASCII/short fallback (all states are longer
than 200 characters with >= 39 tokens, so sequence-ratio fallback does not
apply). Results on all six role pairs: **0 token-5-gram hits >= 0.8, 0
char-5-gram fallback hits >= 0.8**; max char-5 values (cal/eval 0.114998,
cal/ms 0.0, cal/train 0.071991, eval/ms 0.0, eval/train 0.087432, ms/train
0.049524) match the peer gate report values exactly.

Option overlap on parsed plans using gate semantics (normalized choice/noul
option texts, role words no/yes/true/false exempt, score rubrics reported
separately): all six pairs have **0 non-role overlaps, 0 score-rubric overlaps,
and 2 role-only overlaps** (`no`, `yes`). Independent values match the peer
gate report.

## 4. Peer REFUSED gate report verification

`results/calibration/gate_v3_four_role_refused.json` at commit `80d70ff`:
file sha256 `3d770ec8296e9c2da209b0d2b9c6de84d0db27284d60eb6fd6c8a6ece034c558`
(879,749 B); canonical report digest
`69380acedfa7aff4fa97f78f1147f0b1c9beac58219a7d0c84ff2600beb9fa91` verified;
status `REFUSED`, `passed: false`; **sole reason** `calibration manifest
leakage_gate must be PASS, got 'UNVERIFIED'`. All forbidden roles
(train/eval/model_selection) and all three forbidden cross-role pairs passed;
calibration eligible ids 13,611; policy audited_role and pinned floors match.
Sanitized plan summary `results/calibration/v3_four_role_plan_manifest.json`
sha256 `1b6cad2b22762c0a1e756ac090d93117cc30c9f0de45d625dba14b631375d656`
matches.

Peer gate optimization commit `1ff2ac2` was independently differential-tested
against the prior `near_duplicate_pairs` over random short/long/Unicode states
(200 trials, 0 mismatches); its rare-prefix filter is a sound necessary
condition and the exact similarity check remains.

## 5. Verdict and remaining blocker

For the exact plan hashes above, independent source-byte, role-split,
materialization, near-duplicate and option-overlap verification is **PASS**.
This is an independent leakage/provenance report bound to those bytes.

The calibration manifest still truthfully records `leakage_gate: UNVERIFIED`;
the independent reviewer did not alter it. The owner/materializer may bind this
report digest/file hash and set the calibration manifest to bound PASS, rerun
the gate to obtain PASS, then complete R5/score-scale checks and fit/apply
isolation. Until then formal calibration, 900-step study and P2 remain
`阻塞`; no calibration artifact or metric was produced.

## 6. Commands / tests

- Independent remote read-only checks on shared CPU host: source/filter hash,
  role assignment, plan parse/content comparison, option overlap, exact
  near-duplicate candidate+verification, report digest verification.
- `python3 -m pytest tests/test_v3_four_role_independent_audit.py tests/test_calibration_split_provenance_audit.py tests/test_rq2_rq3_raw_recompute.py -q -rx` → 9 passed, exit 0.
- Combined evidence/matrix audit tests → 22 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2745 passed, 65 skipped, exit 0.
