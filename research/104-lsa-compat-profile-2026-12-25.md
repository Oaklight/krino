# LSA forward/backward compatibility and small-K profile (2026-12-25)

## Scope and source

Read-only probe on an SM90-class CUDA device using the exact archived sources,
pinned verbatim under `results/lsa_compat_profile_20261225/sources/`:

- `Oaklight/lsa-sm70` at `ea9264aaee22f8f62d60082fa09841f1a56ccfcf`.
- SGLang at `acdd659c5727f1eab80c3d16b87821fb92094e9d`.

The LSA package targets SM70/V100. The available device is SM90, so this is a
compatibility probe on SM90, not SM70 validation. No model training, source
modification, or 512-step experiment was performed. The SGLang package
initializer was bypassed only to avoid unrelated missing dependencies; the exact
`decode_attention.py` module was executed. The exact source bytes, source and
artifact hashes, and the probe script are in
`results/lsa_compat_profile_20261225/`. `verify_evidence.py` verifies the
bundled source bytes and probe script against hashes pinned in the verifier,
as well as against the hashes recorded in the artifact.

## Backward result

With gradients required on inputs, the executed paths produced:

| Path | Forward | Output requires grad | Backward |
| --- | --- | --- | --- |
| Torch LSA selection | PASS | No (`int32` lists/lengths) | FAIL: no grad graph |
| Triton LSA selection | PASS | No (`int32` lists/lengths) | FAIL: no grad graph |
| SGLang `decode_attention_fwd` sparse read | PASS | No; `grad_fn=None` | FAIL: no grad graph |
| Plain Torch dense gather control | PASS | Yes; `CopySlices` | PASS; nonzero q/K/V gradients |

The executed LSA selection and SGLang decode-read path is therefore **not
backward-compatible as written**. This does not prove that a custom backward can
never be implemented; it establishes that the current interfaces do not provide
one. The package's `PROVENANCE.md` also states that its training directory was
not selected and that this layer only serves.

## Small-K forward measurements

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
the dense gather within `2e-2`; maximum absolute differences are approximately
`5.1e-5`–`6.5e-5`. At these small contexts, bucket construction dominates and
grows with context. Triton selection is roughly 0.05–0.06 ms and SGLang read is
roughly 0.26–0.27 ms. These are SM90 diagnostics, not direct V100 comparisons.

## Execution evidence

- Full artifact: `lsa_compat_profile.json`, contexts 64/128/256/512/1024, batch
  4, five timed iterations after two warm-ups; log `profile_lsa.log`.
- Repeat artifact: `lsa_compat_profile_rerun.json`, contexts 64/128, two
  iterations; log `profile_lsa_rerun.log`.
- Repeat launcher PID **139523** was live-verified and is recorded in
  `profile_lsa_rerun.pid` and `execution_receipt_rerun.json`; it has completed.
- The first launcher did not durably capture its PID. `execution_receipt.json`
  states that limitation explicitly; completion is established by artifact and
  log hashes rather than an invented PID.

`verify_evidence.py` checks bundled source bytes and the probe script against
pinned hashes, artifact/log hashes, backward outcomes, context coverage, exact
selection matches, read tolerances, repeat PID, and public hygiene. It passes
under `python3` and `python3 -O`.
