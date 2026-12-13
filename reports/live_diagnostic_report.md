# Phase 09 live pilot diagnostics

The ten saved responses reproduced the frozen scorer’s diagnostic results.
All ten had a +1 input-token discrepancy and an unconfirmed finish. Every
output was below the 1,024-token cap. There were zero confirmed natural
completions, zero confirmed length limits, and zero exact cap hits. Those
counts describe available evidence. Actual truncation status is unknown.
The natural-length MAE, RMSE, and interval coverage remain unavailable.

## Forecast versus observed output

Each row has two responses from the same prompt. Signed difference is the
observed repeat mean minus the frozen forecast. Prompt text is omitted.

| Prompt | Local → Cloudflare input | Forecast | Observed outputs | Observed mean | Signed difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 56 → 57 | 511.5 | 92, 74 | 83.0 | −428.5 |
| 02 | 61 → 62 | 705.1 | 433, 474 | 453.5 | −251.6 |
| 03 | 59 → 60 | 788.4 | 782, 729 | 755.5 | −32.9 |
| 04 | 61 → 62 | 430.7 | 64, 66 | 65.0 | −365.7 |
| 05 | 60 → 61 | 690.5 | 560, 553 | 556.5 | −134.0 |

The model overestimated all 10 observed outputs across all five prompt
groups. Mean signed error was −242.56 tokens using actual minus predicted.
Diagnostic MAE was 242.56 tokens, RMSE 283.18, and median absolute error
251.57. Individual-response intervals covered 8/10 at 80% and 10/10 at 90%.
Both 80% misses were below the interval on prompt 01. The 80% intervals
were about 788 tokens wide. The 90% intervals averaged about 1,119 tokens
wide and all upper bounds exceeded the generation cap. Broad intervals
and two responses per prompt limit what these coverage counts establish.
Median measured request latency was 10.20 seconds.

## Tokenizer and finish investigation

- **Verified token counts.** Re-encoding the exact five frozen raw prompts
  with the pinned tokenizer and special-token insertion disabled reproduced
  all five local counts. Enabling insertion added exactly one leading BOS
  token (ID 128000) ahead of the BOS already in the rendered prompt. That
  length matched Cloudflare’s aggregate usage for all ten responses.
  Duplicate BOS insertion is a plausible explanation. The saved records
  contain aggregate counts only, so Cloudflare’s token IDs and the cause of
  the offset cannot be verified.
- **Verified sensitivity.** In an offline counterfactual, adding one to
  the input-size feature alone left four forecasts unchanged and raised
  prompt 03’s forecast by 5.29 tokens. The offset has little direct effect
  on these point predictions. This check cannot measure how a differing
  token sequence might affect the generated responses.
- **Verified finish classification.** The adapter accepts recognized
  `result.finish_reason` values and otherwise falls back to cap evidence.
  All responses returned fewer than 1,024 tokens and were saved as
  `unknown`. The measurement file does not retain the raw response envelope.
  The historic records cannot distinguish a missing finish field from an
  unrecognized value. Finishing below the cap by itself does not establish
  EOS. The [native model schema](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/)
  was recorded in the prior integration report as exposing response and
  usage without a guaranteed synchronous finish reason.

## CASTILLO comparison

The reference cohort reconstructs the 83,190-row Phase 06B fit population
using its original validation-overlap exclusion. The comparison uses that
population’s Llama 3.3 rows at the same recorded temperature, top-k, and
top-p. CASTILLO targets are stored completion means. The live comparison
uses one equal-weight mean of two observed outputs per prompt.

| Cohort | Rows / prompt means | Mean | Median | Q1–Q3 | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| CASTILLO Llama 3.3 fit rows | 6,580 | 400.3 | 389.8 | 207.1–558.7 | 2–3,352.2 |
| CASTILLO Llama fit rows, 56–61 local input tokens | 298 | 325.9 | 242.3 | 73.3–520.0 | 2–1,593.4 |
| Cloudflare FP8 pilot repeat means | 5 | 382.7 | 453.5 | 83.0–556.5 | 65–755.5 |

The pilot outputs averaged 382.7 tokens versus a mean forecast of 625.3.
Their mean falls below the full CASTILLO Llama mean and above the
input-length-matched mean. The data show consistent overforecasting on
these five prompts alongside mixed differences from the training reference.
The two shortest outputs came from prompts asking for concision or exactly
three sentences. Prompt mix and instruction adherence are plausible
contributors. FP8 quantization, serving configuration, stop behavior,
and different repeat counts may also contribute. The two datasets do not
isolate those factors. The pilot is too small to estimate a general bias
or attribute a distribution shift to FP8.

## Analytics verification

Streamlit AppTest opened Home → Forecast → Analytics against the real
SQLite file and rendered the history chart. Analytics displayed six
forecasts, two measured generations, 987 measured tokens, one likely
capped response, one unconfirmed response, and two input mismatches.
Natural-length MAE displayed **Unavailable**. Capped-response MAE was
174.2 tokens for the older 256-token cap hit. The ten pilot measurements
are in a separate JSONL file and were not ingested into SQLite, so the
dashboard totals correctly describe app history only.

## Recommended next steps

1. Preserve local training-compatible token counts. Record the provider
   delta separately and confirm any BOS explanation with token IDs or
   documented provider behavior before adopting an adjustment.
2. Preserve a small allowlisted finish-metadata record on future approved
   requests. Check an endpoint or response mode with a documented finish
   signal only after confirming it preserves the raw prompt and decoding
   settings. Retain the unconfirmed category when finish evidence is absent.
3. Keep pilot diagnostics separate from app history and validated metrics.
   In a later UI update, add a read-only pilot summary with denominators
   and cohort labels.
4. For a future approved pilot, freeze a larger set of fresh English
   prompts stratified by explicit brevity, fixed-length requests, and
   open-ended tasks. Keep the frozen model and exploratory intervals for
   comparison. Avoid fitting a correction to these five prompts.

No network or inference requests were made and no model, website, dataset,
or existing result file was changed.
