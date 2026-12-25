# LSA forward/backward compatibility and small-K profile (2026-12-25)

Status: completed read-only compatibility probe on an SM90-class CUDA device.
No model training, source modification, or 512-step experiment was performed.
The archived LSA package targets SM70/V100; the available device is SM90, so
these are diagnostic measurements on SM90, not SM70 validation or a
backward-compatibility claim.

## Sources and execution

- LSA source: `ea9264aaee22f8f62d60082fa09841f1a56ccfcf` (`Oaklight/lsa-sm70`).
- SGLang source: `acdd659c5727f1eab80c3d16b87821fb92094e9d`.
- `profile_lsa.py` is the exact probe entry point. The exact upstream source
  bytes are pinned verbatim under `sources/lsa-sm70/` and
  `sources/sglang/python/`; their hashes and the decode kernel hash are
  embedded in `lsa_compat_profile.json` and pinned in `verify_evidence.py`.
  The verifier also pins the `profile_lsa.py` hash, so mutating any recorded
  source hash, decode hash, bundled source byte, or the probe script fails
  closed even if `SHA256SUMS` is refreshed.
- The SGLang package initializer was bypassed only to avoid unrelated missing
  dependencies (`orjson`, `msgspec`); the exact `decode_attention.py` module was
  executed. This limitation is recorded in the artifact.
- Full profile: `lsa_compat_profile.json`, log `profile_lsa.log`, contexts
  64/128/256/512/1024, batch 4, five timed iterations after two warm-ups.
- Repeat probe: `lsa_compat_profile_rerun.json`, log
  `profile_lsa_rerun.log`, contexts 64/128, two iterations. Actual launcher PID
  **139523** was live-verified and is recorded in `profile_lsa_rerun.pid` and
  `execution_receipt_rerun.json`; the process has since completed.
- The first launcher did not durably capture its PID. `execution_receipt.json`
  states this explicitly rather than inventing one; completion is established by
  the full artifact and log hashes.

## Backward compatibility result

Executed on SM90 with gradients required on inputs:

| Path | Forward | Output requires grad | Backward |
| --- | --- | --- | --- |
| Torch LSA selection | PASS | No (`int32` lists/lengths) | FAIL: no grad graph |
| Triton LSA selection | PASS | No (`int32` lists/lengths) | FAIL: no grad graph |
| SGLang `decode_attention_fwd` sparse read | PASS | No; `grad_fn=None` | FAIL: no grad graph |
| Plain Torch dense gather control | PASS | Yes; `CopySlices` | PASS; nonzero q/K/V gradients |

Therefore the executed LSA selection and SGLang decode-read path is **not
backward-compatible as written**. This is a measured interface result, not a
claim that no custom backward could ever be implemented. The package's own
`PROVENANCE.md` also says its training directory was not selected and that this
layer only serves.

## Small-K forward profile

Median milliseconds on SM90, batch 4, after warm-up. `build` is Ward bucket
construction, `torch select` is vectorized selection, `Triton select` is the two
kernel programs, `SGLang read` is decode attention, and `Torch gather` is the
plain differentiable control.

| Context | build | torch select | Triton select | SGLang read | Torch gather | Selection match | Read max abs diff |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 64 | 1.957 | 0.628 | 0.052 | 0.265 | 0.739 | exact | 5.78e-5 |
| 128 | 3.281 | 0.622 | 0.060 | 0.272 | 0.737 | exact | 6.50e-5 |
| 256 | 3.387 | 0.623 | 0.053 | 0.263 | 0.732 | exact | 5.25e-5 |
| 512 | 5.149 | 0.624 | 0.060 | 0.259 | 0.719 | exact | 5.07e-5 |
| 1024 | 7.593 | 0.623 | 0.056 | 0.262 | 0.727 | exact | 5.23e-5 |

All selection lists match the plain-Torch reference exactly. SGLang read matches
the dense gather within `2e-2` at every context; maximum absolute differences
are approximately `5.1e-5`–`6.5e-5`. At these small contexts, bucket construction
dominates and grows with context, Triton selection is roughly 0.05–0.06 ms, and
SGLang read is roughly 0.26–0.27 ms. These numbers are not directly comparable
to the archived V100 measurements.

## Files and verification

- `lsa_compat_profile.json` — full profile, backward probes, source hashes and
  limitations.
- `lsa_compat_profile_rerun.json` — short repeat with actual PID evidence.
- `execution_receipt.json` and `execution_receipt_rerun.json` — artifact/log
  hashes and truthful process-status records.
- `profile_lsa.py`, both logs, and `profile_lsa_rerun.pid` — executable probe and
  execution evidence.
- `verify_evidence.py` — checks schemas, bundled source-byte and probe-script
  hashes against pinned values, artifact hashes, backward outcomes, five context
  rows, exact selection matches, read tolerances, repeat PID, and public
  hygiene. It passes under `python3` and `python3 -O`.
- `sources/` — verbatim upstream LSA and SGLang source files at the pinned
  commits, with their license texts, used for source-byte binding.
