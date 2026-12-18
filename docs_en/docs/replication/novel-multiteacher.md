# Novel multi-teacher decisions

`data/novel_decisions.py` and `scripts/generate_novel_multiteacher.py`
generate benchmark-free typed decision items and label the same items with
three independent decision teachers: a local open Drex endpoint, a commercial
Drex endpoint and Jev preview.

## What the pipeline does

1. Generation calls an OpenAI-compatible ALCF-hosted chat model with an
   original-scenario prompt. The prompt forbids seeding from benchmarks, exams,
   datasets or question banks. Each generated item is validated as `noul`,
   `choice` or `score`.
2. Every item is checked against a benchmark exclusion index using exact
   normalized state/question matches and MinHash/LSH near-duplicate search
   (128 permutations, 32 bands, character 5-grams, threshold 0.7). Prebuilt
   reference samples can be passed with `--benchmark-file`.
3. The surviving items are labeled through System One (`/v1/systemone`) by
   local Drex, commercial Drex and Jev preview. Requests use a bounded worker
   pool, per-service rate limits and bounded exponential backoff for 429/5xx and
   transport failures. The ledger records attempts, latency, tokens, pricing
   basis and estimated cost.
4. Reconciliation records pairwise label agreement and total-variation
   divergence. Disagreements go to `disagreements.jsonl`. Teacher consensus is
   never gold: every item carries `gold: null`,
   `gold_status: reserved_unadjudicated` and a row in
   `gold_adjudication_queue.jsonl` for independent adjudication.

## Configuration

Endpoints, models and API keys are supplied by CLI flags or environment
variables. Keys are read from `LLM_API_KEY`, `TYPESAFE_API_KEY` and
`DREX_API_KEY` (or `--env-file`) and are never serialized.

The output root is set by `--output-dir` or `KRINO_TEACHER_OUTPUT_DIR`; each
run writes to `<output-root>/<run-id>/`. When a hostname resolves differently
from the service address, pass `--resolve HOST:IP` for that run.

```bash
python scripts/generate_novel_multiteacher.py \
  --output-dir "$KRINO_TEACHER_OUTPUT_DIR" \
  --run-id "smoke-<timestamp>" \
  --count 12 \
  --benchmark-file <reference-benchmark-sample.jsonl> \
  --local-drex-url http://<local-drex-host>:8097
```

The generator batches requests (`--generator-batch-size`, default 12) and
retries failed or empty responses. For larger runs use separate run IDs and
shards rather than raising per-service rate limits.

## Artifacts and retention

Each run writes `novel_items.jsonl`, `generation_raw.jsonl`,
`teacher_labels.jsonl`, `reconciled.jsonl`, `disagreements.jsonl`,
`gold_adjudication_queue.jsonl`, `rate_cost_ledger.jsonl`,
`exclusion_report.json`, `agreement_summary.json`, `RETENTION.json`,
`manifest.json` and `SHA256SUMS`. All files are written atomically (temporary
file, fsync, rename) and hashed. The manifest records model provenance, counts,
hashes, exclusion results, rate/cost summaries and a secret scan result.
`RETENTION.json` states the retention classes and disposition; raw generation
and teacher labels default to 180 days, reconciled rows and the gold queue to
365 days.
