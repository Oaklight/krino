# out_strict5 versus S2R4 eval: overlap repair (candidate only, nothing admitted)

Scope: the staged ingest tier out_strict5 (1,212 rows, 425 distinct states) against the S2R4 STRICT eval file (1,061 rows, 191 distinct states). Leakage definition: the eval gate's (NFC, casefold, non-word to space, character 5-grams, Jaccard >= 0.7).

## Finding (reproduced independently, exhaustive over distinct states)

- The gate reported 2 near-duplicate pairs (0.9893 and 0.9329). I reproduced exactly those two.
- My exhaustive comparison finds 19 state pairs: 2 near-duplicate and 17 identical normalized states.
- The 17 identical pairs were invisible to the gate run. The ingest-tier gate script skips every eval row whose normalized state already equals a train state (`if h in seen: continue` while building the eval pool), so `exact_overlap` could not see them. Reported to the eval owner; its script is not changed here.
- The 19 pairs involve 62 staged rows in 13 ingest clusters (the same 13 family groups). Cluster-mate and family-group rules give the same 62 rows.

## Repair

New versioned output STRICT5_R1_eval_disjoint (source tier and eval file unchanged, eval file hash pinned and checked):

- kept 1,150 rows; quarantined 62 rows (13 clusters); state pairs after: 0
- the quarantine list names every moved row and the reason; the pair ledger holds all 19 pairs with ids
- script: data/v3/evidence/forensics/fix_strict5_eval_overlap.py (exit 1 if any overlap remains)
- the rows are candidates; no row is admitted

## Hashes (output directory files and manifest)

c51bc2e48a41cb1fa0b8a60ca7dd8ec8ee075b59486b2c4dff8feea6a43d84df manifest.json
bbe03d54be4f6220bcc79c509331d432e2e2a2e9cc19602ce2b237025709f64b meta.jsonl
d6bfd04e5cd49df343edd402afad6833b902a4c23e76f5757b27448feddfa088 overlap_pairs.json
6cad01ffe0ec6707be2a1be584ed880a5c9a2d53575b87612d268d2bcebb49a0 quarantined_eval_overlap.jsonl
5c0a079dd7099fbba5f6b215b266da1640606af35c09958bc1e1e7496c8ee4dc rows.jsonl
82b1d5c1b0e4559b1104f093b84337141a0d1dd731fff4fa75f1acbc81752a7c TEXT.jsonl
manifest_sha256 a9c2cee55e923031da9f2851bf24d6f70e99a8d235ae2ea71f40bd229bbbbaa3

## Checks

Independent verifier (separate code path): input files unchanged by hash, eval file pinned, output hashes, manifest self hash, kept + quarantined = input and disjoint, kept rows byte-identical, kept versus eval exact 0 and near 0, no shared cluster or group with quarantined rows. All pass.
One check in my first verifier run failed because I typed a wrong hash prefix; the real input hash equals the one bound in the gate report.
Unit test with a fixture plus a mutation check (moving only the matched rows makes it fail). Full suite: 2023 passed, 63 skipped.
Not done: the repaired tier has not been rerun through the eval gate; that is the eval owner's independent step.
