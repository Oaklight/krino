# 84 — Bounded Rosetta high-concurrency probe (2026-12-22)

Scope: CPU host only, one run per level, transport capacity only. No generation rows, no promotion, no GPU. V2 leakage FAIL and its pin are unchanged; clean V2 salvage remains eligible 0, pending 16,693. Probe code: `data/v3/evidence/forensics/concurrency_probe.py`; artifacts: `results/v3_production/concurrency/`. `summary.json` sha256 `f932940d32c931d1720a8658ad94889298cf60de4c3605699e2780116e7a3c64`, `requests.jsonl` sha256 `b7e5830ea505e56ac0b4699e1a820c2d29a9d5a89c3b99bb3383879ff5ad0834`.

## Method

Production loopback-pinned tunnel transport, fail-closed generator allowlist and production `ScaleClient` limiter/retry policy. Four approved generators only (`inkling-2-small`, `ergo`, `nemochonk-flash`, `nemochonk-nano`). Short nonce prompt, `max_tokens=256`, temperature 0, 3 requests per worker, 90 s per-level deadline (never hit), `max_attempts=3`. 2,232 logical calls, 2,319 HTTP attempts, 0 logical failures, 0 fatal auth stops, 0 breaker trips. Raw records store status, timing and token counts only: no prompt, completion, endpoint or key.

Two rates are reported and must not be mixed:

- logical call = one `ScaleClient.chat` invocation;
- HTTP attempt = every transport attempt, including retries. Wave2's `requests_total` is the latter.

The probe also controls the executor. `ScaleClient` posts through the event loop's default thread pool, which CPython sizes to `min(32, cpu_count + 4)` = 32 on the 48-core CPU host. Levels named `_default_executor` leave that pool untouched; all other levels set an explicit executor equal to the worker count.

## Results

Recomputed from `requests.jsonl`; Wilson 95% intervals for attempt error rate.

| level | logical calls | HTTP attempts | HTTP errors (rate, 95% CI) | retries | logical failures | calls/s | attempts/s | latency p50 / p95 (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| one model, 32 in flight (each of 4) | 96 | 96 | 0 (0%, 0–3.85) | 0 | 0 | 9.40–19.45 | same | 1.44–2.58 / 1.85–4.12 |
| one model, 64 in flight: inkling-2-small | 192 | 214 | 22 (10.28%, 6.89–15.07) | 22 | 0 | 5.96 | 6.65 | 1.63 / 3.20 |
| one model, 64 in flight: ergo | 192 | 210 | 18 (8.57%, 5.49–13.14) | 18 | 0 | 4.70 | 5.14 | 3.10 / 4.73 |
| one model, 64 in flight: nemochonk-flash | 192 | 209 | 17 (8.13%, 5.14–12.64) | 17 | 0 | 15.98 | 17.40 | 1.64 / 3.52 |
| one model, 64 in flight: nemochonk-nano | 192 | 221 | 29 (13.12%, 9.29–18.21) | 29 | 0 | 6.07 | 6.98 | 1.65 / 3.18 |
| aggregate 8 workers / 4 models | 24 | 24 | 0 (0%, 0–13.80) | 0 | 0 | 3.25 | 3.25 | 1.24 / 2.58 |
| aggregate 32 workers / 4 models | 96 | 96 | 0 (0%, 0–3.85) | 0 | 0 | 9.60 | 9.60 | 1.49 / 3.88 |
| aggregate 64 workers / 4 models | 192 | 193 | 1 (0.52%, 0.09–2.88) | 1 | 0 | 15.16 | 15.24 | 2.48 / 4.77 |
| aggregate 128 workers / 4 models, explicit 128 executor | 384 | 384 | 0 (0%, 0–0.99) | 0 | 0 | 22.57 | 22.57 | 3.90 / 6.38 |
| aggregate 128 workers / 4 models, default 32 executor | 384 | 384 | 0 (0%, 0–0.99) | 0 | 0 | 18.82 | 18.82 | 5.02 / 6.65 |

Per-status error counts (from `http_error_statuses` in `summary.json`): `inkling-2-small` 19×429 + 3×521; `ergo` 14×503 + 4×521; `nemochonk-flash` 16×429 + 1×521; `nemochonk-nano` 27×429 + 2×503; aggregate 64 1×521. Every logical call recovered within 3 attempts, so these are HTTP-attempt rates, not prompt-failure rates.

## What this supports

- Per-model 32 produced no HTTP error and no limiter cut or trip in this probe, but the limiter never had to act (peak = initial = 32). That is an under-limit observation at short prompt length and this request rate, not a capacity measurement: nothing here contradicts 32 per model, and 64 clearly degrades (8–13% HTTP errors, one AIMD cut per model). Production wave2 ran at most 8 in flight per model and saw 0.52% attempt errors. The supported reading is "no backpressure observed at 32 under this load; do not use 64 without a new measurement".
- Aggregate 128 records no backpressure at 32 in flight per model under short prompts: 22.57 logical calls/s, 0 errors, peak 32–33 per model, no limiter cuts. The per-model limit was initialised at 32 (= 128/4) and additive increase moved it to 34 without a cut; 32–33 is where the load settled, not a ceiling the limiter discovered. This is not a quota or capacity measurement. Aggregate 32 also had no cuts; aggregate 64 had one cut on inkling-2-small (initial 16, cut to 8 after the 521, recovered to 12 by the end; peak 16).
- The default 32-thread executor costs throughput at high worker counts: 18.82 vs 22.57 calls/s (-16.6%), p50 5.02 vs 3.90 s (+28.5%). `scale_cli` does not set an executor, so a high-worker run should set one explicitly if the intended concurrency exceeds 32.

## What this does not support

- These are short 256-token transport prompts. Production wave2 used 3,000-token prompts and ran at 6.05 HTTP attempts/s overall (5,200 attempts / 859.3 s) with model p50 latency 3.21–10.98 s, versus 1.2–1.6 s here at low load. Probe rates are a transport ceiling, not a production-yield projection; no generation-yield claim is made.
- One run per level, ordered from low to high, no repetitions and no time-of-day control. The per-model 64 error rates could include drift; a repeated or interleaved design would be needed to separate a stable per-model limit from transient gateway state. No level is a capacity measurement: the limiter's job is to avoid backpressure, so a level with no cuts only shows that backpressure did not occur at that offered load.
- `n=96` per model at 32 in flight gives a 0–3.85% upper 95% bound on attempt errors, not proof of zero errors.
