# 77 — Two Drex deployments: correction to note 76 and the matched pairwise harness — 2026-12-19

**Status:** `已完成` for the identity check, the free-model provenance check, the
harness (`probing/scripts/drex_pairwise.py`, 14 offline tests pass, `已验证`) and a
20-row commercial smoke (27 requests, 0 errors). `未开始` for the commercial 240-row
run: it is paid, and the owner has not authorised it. No claim about commercial Drex
quality is made here beyond n=19 smoke rows.

Artifacts: `results/teacher_pairwise/` (`run_metadata.json`, `summary.json`,
`free_responses.jsonl`, `commercial_smoke_responses.jsonl`, `paid_run_estimate.json`).
No canonical P2 plan, pinned plan or corpus file was changed. No Jev request was made.

## 1. Correction to note 76

Note 76 and `results/teacher_pilot/` call the model "Drex v2.0" and "self-hosted". Both
statements are about one model: the **self-hosted free deployment**
(gateway alias `drex-v2.0-free`). The pilot never touched the commercial API. The
string `drex-v2.0` in every pilot answer is what the free server reports as its own id;
it is not the commercial product.

| | commercial | free |
|---|---|---|
| gateway alias | `drex-v2.0` | `drex-v2.0-free` |
| id the response reports | `drex-max-v2` | `drex-v2.0` |
| gateway owner label | vendor (Nace.ai Drex) | self-hosted |
| probability precision | unrounded floats | 4 decimals |
| weights | not observable | Q4_K_M GGUF |
| cost | per token | none per token |

The alias `drex-v2.0` at the gateway therefore routes to a different model than the id
`drex-v2.0` in a response. Use the alias to select a model and the reported id to
verify it. The harness aborts when a target reports the other model's id.

Evidence (observed 2026-12-19): the gateway `/v1/models` lists both aliases as
`systemone` decision models; one tiny identical question sent to each returned
`drex-max-v2` (unrounded floats) and `drex-v2.0` (4-decimal), respectively.

## 2. Does the old pilot map to the free model, and did the free model change?

Yes to the first. No change was found.

- **Reproduction.** The 340 requests of the pilot were re-sent through the gateway to
  `drex-v2.0-free` (same sample, same payload). All 340 probability vectors are
  identical to the pilot's at 4 decimals; 0 argmax flips; input tokens total 70,568 in
  both runs. Re-analysis reproduces note 76's free-vs-Jev table (choice 0.83, noul
  0.6875, score 0.483 accuracy; ECE 0.079 / 0.090 / 0.126).
- **Server.** The serving process started before the pilot's first request and was
  still the same process afterwards (no restart). Its flags equal those in
  `results/teacher_pilot/run_metadata.json`; the llama.cpp commit is `5ba1949`, as
  recorded then.
- **Weights.** The GGUF (21,170,954,464 bytes) and the server binary have modification
  times in November, before the pilot. The file sha256 is
  `49aa4e6cb4ee04a4f9398e0d4003bf0e755432efbe23217154b47dd29f009dbc`. It was not
  computed during the pilot, so "unchanged" rests on mtime, process continuity and the
  bit-identical outputs, not on a pre/post hash.

The pilot's finding (saved Jev beats free Drex on noul by 11 pp; no detectable
difference on choice and score) therefore stands, restated as **free Drex v2.0 Q4_K_M**.
It says nothing about commercial Drex.

## 3. Matched pairwise design

Same 240 rows (the original sample file was recovered; its sha256 and id hash match
`results/teacher_pilot/sample_manifest.json`), same payload builder, same criteria
order, same request order, same transport and client code, same gold mapping. Metrics
come from `drex_pilot.summarise_type` unchanged: accuracy, NLL(gold), Brier, 10-bin ECE,
paired bootstrap deltas, argmax disagreement, JS, order reversal (choice rows are sent
a second time with criteria reversed). Pairs: free vs Jev, commercial vs Jev, commercial
vs free. A row is "matched" only when every compared target answered it. A 2-decimal
rounding sensitivity block applies Jev's saved precision to all three. Jev is the saved
`teacher_probs["jev"]`, so Jev order sensitivity and latency are not measured.

A paid target is capped at the 20-row smoke unless `--authorized-paid-rows N` is
passed. Offline tests include mutation checks of that cap and of the identity guard
(each test failed when its guard was disabled).

## 4. Results so far

**Free, all 240 rows** — see note 76 §3; reproduced unchanged.

**Commercial smoke, 20 rows** (matched with free and Jev: 7 choice, 7 noul, 5 score).
This is too small for any comparison. Counts only, gold accuracy Jev / free /
commercial: choice 7/7, 7/7, 6/7; noul 5/7, 4/7, 6/7; score 2/5, 1/5, 1/5. Every CI
in `summary.json` spans zero or touches it. Reversed-order argmax flips on choice: free
0 of 7, commercial 1 of 7.

**Cost and latency (observed, not comparable as compute):**

- Same 27 requests, tokens as reported: commercial 8,635 in / 3,730 out; free
  6,855 in / 2,057 out. The two tokenisers and counting rules differ, so token counts
  from one are not predictions for the other.
- Gateway client time per request: commercial p50 0.53 s, p95 0.76 s (27 requests);
  free p50 0.80 s, p95 1.66 s (340 requests, shared GPUs). Different backends.

## 5. Blocker for the commercial 240-row run: authorisation and price

The smoke gives a token budget for the full run (340 requests, 100 choice rows twice):
about 106,000 input and 46,000 output tokens, from smoke means per type, so the
estimate is rough (the smoke rows are a stratified head, not a random draw; 340 requests
x per-type means). **A dollar estimate is not possible:** no per-token price is recorded
in the gateway listing or the repository, and none was invented.

Safe next steps:

1. Owner supplies the per-million-token prices (or a spending cap) and approves the run.
2. `python3 -I probing/scripts/drex_pairwise.py estimate --sample sample.jsonl --responses results/teacher_pairwise/commercial_smoke_responses.jsonl --usd-per-mtok-in <p_in> --usd-per-mtok-out <p_out>`
   gives the dollar figure.
3. Run, resuming from the smoke records:
   `LLM_BASE_URL=... LLM_API_KEY=... python3 -I probing/scripts/drex_pairwise.py query --target commercial --sample sample.jsonl --out commercial_responses.jsonl --authorized-paid-rows 240`
4. `analyze --free free_responses.jsonl --commercial commercial_responses.jsonl --historical results/teacher_pilot/drex_responses.jsonl`.

## 6. Limitations

1. n=240, one row per cluster; per-type CIs are ±6-10 pp. The smoke is n=19.
2. Commercial weights, quantisation and serving are not observable. Only the reported
   id and the response shape separate it from the free model.
3. The free model is Q4_K_M; free-vs-commercial differences mix quantisation, model
   version and serving, and cannot be split from this data.
4. Jev precision (2 decimals) differs from the Drex outputs; the 2-decimal block
   checks that this does not drive the ranking. It was not examined on the 19 smoke rows.
5. The sample draws on rows where Jev already ran, as in note 76.
6. Jev "jev-preview" is the owner's label; the saved rows carry no version field.
