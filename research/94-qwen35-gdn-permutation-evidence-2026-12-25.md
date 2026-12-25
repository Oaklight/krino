# 94 — Qwen3.5 GDN permutation/JS targeted real-model evidence (2026-12-25)

**Status:** bounded real-model probe `已完成`; independent raw-score recomputation `已验证`; targeted mutation tests `已验证`; one independent read-only review `已完成`; targeted fix verification `已完成`（无剩余 substantive blocker/major）; merge `未开始`; no quality, speed, calibration, or general position-bias claim.

## Answer

The earlier PR457 permutation/JS blocker had two distinct parts. The old v1 artifact could not support a permutation claim because natural-index candidate markers made its orders text-invariant and raw per-order scores were absent. Its verifier also incorrectly required `loss == mean(CE)`, rejecting a legitimate nonzero JS contribution.

This follow-up preserves the old native protocol as a control and adds an explicit display-slot marker challenge. In the challenge, each display slot receives its marker, so different orders change candidate text while scores are remapped back to natural candidate indices for the gold and generalized JS. The probe does not claim that the old native row-order protocol exercised display permutation.

## Bounded protocol

- Six complete existing R5 train fixture items: two Choice, two Score, and two Noul. The fixture was selected on the CPU host from the registered train plan; the GPU job read only the 83,320-byte fixture, not the full plan.
- Fixture SHA-256 `3a8d76172f11f450f2dabdaf2b4bc814318112fb22167734d9e5f848ae40ddaf`; registered source train-plan SHA-256 `af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139`.
- Qwen3.5-0.8B-Base, bf16, the same initial LoRA rank 16 / alpha 32 / last-four-block state and scalar head for every arm.
- Two arms: matched batched dense and functional shared-prefix GDN. Two modes: `native` row-order and `display` display-slot markers.
- Canonical, reverse, and a seeded distinct random order when available. Every order is a full candidate group (`candidate_batch=8`, at least the maximum K), so row sets and maximum widths match across orders and arms.
- One loss containing all orders and one backward per item/arm. No optimizer step, no full pilot, no new question or answer generation.
- Pre-registered display gate: at least one item per arm must have generalized JS greater than `1e-6` nats, with finite backward and nonzero GDN gradients. All six items passed in both arms.

## Results

| Mode | Arm | Items above `1e-6` JS gate | Mean JS (nats) | Max JS (nats) | Finite backward | Nonzero GDN gradient |
|---|---|---:|---:|---:|---|---|
| native | dense_batched | 0/6 | `-7.98582686069869e-19` | `4.3389252998489803e-17` | producer-attested | producer-attested |
| native | functional_gdn | 0/6 | `-8.249143986449532e-18` | `0.0` | producer-attested | producer-attested |
| display | dense_batched | 6/6 | `0.007338680700863513` | `0.02058484340557843` | producer-attested | producer-attested |
| display | functional_gdn | 6/6 | `0.007009412612276241` | `0.021134074483662016` | producer-attested | producer-attested |

The table now uses independent float64 recomputation from raw scores. Producer-recorded float32 values remain in each arm cell and are reconciled within `5e-7`; they are not the values used for the independent gate. Backward count, finite/nonzero GDN gradients, gradient parity, and zero optimizer steps are producer attestations, not independently established by the public verifier.

Native natural score vectors are exactly identical across orders. Independent float64 recomputation therefore gives zero JS up to roundoff (mean values approximately `-8e-19` and `-8e-18`). Small negative producer-recorded values, down to approximately `-7.31e-08`, arise from the float32 loss reduction, not from native order or batching dependence and not from negative physical divergence.

The maximum absolute between-arm natural-score difference is `0.04556058347225189` in display mode and `0.037082672119140625` in native mode. The arms are matched in protocol, not bit-exact; these differences are reported and are not hidden by the JS gate.

## Independent recomputation

`results/qwen35_gdn_permutation/verify_evidence.py` is pure standard library. For every item, mode, and arm it independently:

- checks order identity, uniqueness, and display-to-natural remapping;
- recomputes log-softmax, gold CE, generalized JS, and `loss = CE + 0.5 * JS` from raw display and natural score vectors;
- recomputes between-arm score differences from raw natural scores;
- recomputes every summary cell and enforces the display JS gate;
- checks native token hashes are unchanged across orders and display token hashes actually change;
- requires all six fixture IDs in both modes with identical orders, and binds fixture provenance plus the complete executed `permutation_probe.py`, `pilot.py`, and `functional_hybrid_cache.py` key sets and copies.

The verifier passes all 12 item/mode records with status `PASS_RAW_CE_JS`. Its `5e-7` comparison tolerance is strictly below the `1e-6` display gate, and the gate uses recomputed rather than recorded JS. Fifteen mutation tests cover raw-score and recorded-JS tampering, duplicate orders, zero raw JS with forged recorded `1.5e-6` JS, missing implementation/artifact keys, unregistered or unpaired fixture records, mismatched pair orders, diagnostic tampering, executed-source tampering, and summary tampering. A separate test confirms that synthetic gradient statistics do not become independent execution proof.

With operator-private paths, the same verifier also passes `--fixture` and `--private`, checking the actual fixture hash/row IDs and private/public raw-record consistency. These checks compare immutable execution fields and raw order scores because the executed private payload predates review normalization; they do not independently prove execution or memory use. Private peaks, PID, device identity, logs, and absolute paths are not committed.

## Scope and unresolved limits

This is evidence that the explicit display-marker challenge was exercised on six existing items and that its CE/generalized-JS arithmetic can be independently recomputed. It is not a powered position-bias study, a quality or speed comparison, a calibration result, or proof that every kernel is exactly order-invariant.

The old v1 real-model artifact still cannot yield historical per-order JS without a new run. This probe supplies new bounded evidence; it does not rewrite the old measurements. The separate one-token fused-convolution cache finding remains outside this PR's scope.

## Artifacts

- `results/qwen35_gdn_permutation/probe_public.json`
- `results/qwen35_gdn_permutation/summary.json`
- `results/qwen35_gdn_permutation/fixture_provenance.json`
- `results/qwen35_gdn_permutation/verify_evidence.py`
- `results/qwen35_gdn_permutation/executed/`
- `tests/test_qwen35_gdn_permutation_probe.py`

## Independent review and targeted correction

The first independent read-only review confirmed the limited raw display-marker/CE/JS evidence but found one verifier blocker, three major bypasses, and two minor issues. The display gate formerly used recorded JS with a tolerance larger than the gate; implementation/artifact key sets and fixture pairing were optional; backward/GDN claims were self-attested; duplicate diagnostics were not reconciled; and native residual wording incorrectly suggested batching dependence.

The targeted correction makes the gate use recomputed JS with tolerance strictly below the gate, requires complete source/artifact key sets and six paired fixture IDs with identical orders, reconciles cell and diagnostic metrics, and labels backward/GDN/gradient-parity/optimizer claims as producer attestations rather than independent facts. Native wording now distinguishes exactly identical natural scores and float64 zero JS from float32 reduction residuals. The same reviewer was asked for targeted rechecks only. The first recheck found that the recorded gate could be lowered; the verifier now pins `JS_GATE_NATS = 1e-6`, requires the recorded config to equal it, and uses that constant for summary/gate evaluation. A mutation lowering both recorded gates to `6e-7` is rejected. Fifteen mutation tests pass. Final targeted recheck: `已完成`，无剩余 substantive blocker/major。CI 后续增加跨 Python 版本的派生浮点比较，非浮点字段和 key sets 仍精确匹配；新增非零派生指标篡改测试，并精确区分 float/int/bool JSON 类型。Private-record verification compares immutable execution fields and raw scores, not review-derived summary fields.
