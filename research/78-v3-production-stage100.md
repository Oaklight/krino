# 78 — V3 production: 100-row stage, teacher routing, V2 migration pilot — 2026-12-19

Status: 100-row stage `已完成` and gated (quota met, 0 leakage hits). V2 migration pilot `已完成`; no batch written (gate fails: no eligible rows). 1000-row stage `未开始`. Artifacts: `results/v3_production/`.

## Generated stage (five free generators; `inkling` disabled as unavailable, HTTP 521)
- 306 prompts (216 base + 90 score top-up, seed 20261220), routed per task by the pre-registered rule (verified >= 0.75, weight ∝ confirmed yield, cap 0.4). `muse-spark-open` is below the verified gate on every task; `nemochonk-nano` on choice.
- Gold is the value of a program over source records (package metadata, time-zone data, Unicode data). Choice options are shuffled after generation (`data/v3/option_shuffle.py`): exact gold-position balance, per-row seed, original order kept in `row.shuffle`.
- Gates passed 163 candidates; selected 100: choice 45, noul 30 (15 true / 15 false), score 25. Rejected 143: check_failed 43, score_near_level_boundary 25, gold_in_question 20, hedged_question 18, schema:no_json_object 17, field_name_leak 9, gold_strictly_longest 6, near_duplicate_question 3, gold_not_verified 2.
- Leakage: 8-gram scan of the 100 rows against JevBench, dev_800, authored sets: 0 hits (168,891 reference n-grams).
- Scaling (adaptive in-flight limit, two hash shards, per-shard ledgers): first run 8→16→32 in flight, 0.79 and 0.86 req/s per shard, 0 errors; top-up run 16→32, 0.43 and 0.67 req/s, 0 errors. Single-process baseline at 4 in flight: ~0.3 req/s. Provider latency is in `gen_metrics_*.json` (top-up run) — `nemochonk-nano` p50 1–7 s, `nemochonk-flash` 1–7 s, `ergo` 2–17 s, `inkling-2-small` 14–26 s.

## Teacher routing (V3 rows with program gold; policy `teacher-policy/v1`, fixed before the results)
| type | n | assigned | reason |
|---|---:|---|---|
| noul | 30 | commercial Drex (`drex-v2.0` → `drex-max-v2`) | winner: acc 1.00 vs 0.90 (Jev), NLL 0.042 vs 0.260, paired CI95 [-0.52, -0.009] |
| choice | 45 | jev (`jev-preview` → `jev-1.16.0`) | tie_default: Jev and commercial both 0.956 |
| score | 25 | jev | tie_default: 0.92 vs 0.92; free Drex 0.56 |
Free Drex (`drex-v2.0-free`) is worse on choice flip rate (0.18) and score. n is small and the domains are narrow factual lookup; read this as routing for this source mix, not a general ranking. All 152 requests per teacher returned 200; no provider breaker fired. No cost is recorded (no price or usage-cost field is returned).

## V2 handling
The first matched-gold run drew rows from Canonical V2. Those artifacts are quarantined (`v2_derived_quarantine.json`, hashes recorded) and not used for any decision above. V2's leakage gate stays FAIL; its pin is unchanged.

## V2 → V3 migration pilot (read only; 234,285 rows)
Eligible 0; eligible_pending_license 54,343 (choice 11,725 / noul 32,356 / score 10,262); the rest by first-matching reason: protected_shingle_hard 56,725; benchmark_family 51,893; near_duplicate 24,816; invalid_label 22,744; protected_shingle_needs_adjudication 12,322; protected_near_duplicate 4,378; exact_duplicate 4,249; protected_exact_content 1,519; public_eval_split 816; protected_heldout 480. Per-task counts are in the manifest. License is the only blocker for the 54,343: no V2 source has a verdict in the repo. Caveat: `protected_shingle_hard` is attributed to the first matching protected set and is dominated by the abstention reference, which was itself built from V2; per-reference attribution is not yet recorded.
