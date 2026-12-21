# RQ2 high-K and repeat-seed probe jobs (2026-12-21)

Status: EXPLORATORY only. The matched rows manifest has
`leakage_gate=UNVERIFIED`; all runs use `--smoke`.

## Files

- `make_jobs.py` builds job lists for training repeat seeds (44, 45) and
  probes at K=512 (high-K) and K=128/512 (repeat). Paths are passed as
  arguments; no operator paths are embedded.
- `run_jobs.py` runs each job on its assigned GPU, records worker PID, start
  and end in a ledger, and writes logs/results under the study directory.
- `collect.py` collects sanitized cell summaries, explicit exploratory labels,
  per-item canonical compact rows, and training summaries.
- `battery_pairs.py` computes paired battery-mean accuracy/flip contrasts with
  item bootstrap and canonical exact McNemar on the compact rows.
- `study_config.json` records the exact recipe, dataset hashes and boundaries.
- `results/rq2_highk_20261221/` holds the derived artifacts and sanitized run
  ledger (`runs.tsv`).

## Reproduction shape

Use placeholders `$STUDY_DIR`, `$DATA_DIR`, `$CODE_ROOT`, `$PY`:

```bash
python make_jobs.py --phase highk_existing --study-dir "$STUDY_DIR" \
  --rows "$DATA_DIR/ig/rows.jsonl" --manifest "$DATA_DIR/ig/manifest.json" \
  --adapter-root "$DATA_DIR" --out config/jobs_highk_existing.json
python run_jobs.py --jobs config/jobs_highk_existing.json --code-root "$CODE_ROOT" \
  --python "$PY" --ledger "$STUDY_DIR/gpu_ledger.tsv" \
  --study-ledger "$STUDY_DIR/ledger.tsv" --per-gpu 1
```

The actual job list/assignments and worker PIDs are in
`results/rq2_highk_20261221/runs.tsv`.
