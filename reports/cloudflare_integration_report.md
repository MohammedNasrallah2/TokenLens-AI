# Phase 07D — Cloudflare Workers AI

The optional Cloudflare path requests `@cf/meta/llama-3.3-70b-instruct-fp8-fast`
and uses CASTILLO's `meta-llama--Llama-3.3-70B-Instruct` feature and
calibration identity. It loads the existing hash-verified Phase 06B
XGBoost + TF-IDF pipeline and the existing Phase 06D interval calibration.
The Llama profile has model-specific radii for expected output length and
individual completion length. Both 80% and 90% intervals are exploratory.
The default Mistral path and the optional Featherless adapter remain available.

## Compatibility

| Check | Result |
| --- | --- |
| Local tokenizer and template | Two SHA-256-pinned files from public mirror revision `99cd0d2c829e92a67c844f9144c2509632e5c87f`, about 17.3 MB total. |
| Training-token parity | 7,738 of 7,738 Llama 3.3 rows from `data/raw/castillo_optimization_train.parquet` matched exactly. All used temperature 0.6, top_k 50 and top_p 0.9. Formatted input counts ranged from 36 to 2,534. |
| Prompt formatting | One user turn, one BOS, the pinned template's system block with fallback date `26 Jul 2024`, user turn and assistant header. The local tokenizer adds no extra special tokens. The adapter sends the same formatted text with `raw: true` and `stream: false`. |
| Request limits | Cloudflare documents integer top_k from 1 through 50. The adapter requires the fixed CASTILLO settings and rejects unsupported inputs before sending. The app cap is 1–1,024 output tokens and the published context limit is 24,000 tokens. |
| Usage and latency | Actual counts come from synchronous provider usage. Missing and inconsistent counts fail validation. The adapter records wall-clock REST latency and flags provider input counts that differ from the forecast. |
| Persistence | The same local SQLite tables store forecast intervals, CASTILLO identity, artifact and tokenizer provenance, provider model ID, actual counts, latency, comparability and prediction error. |

[Pinned tokenizer mirror](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/tree/99cd0d2c829e92a67c844f9144c2509632e5c87f) ·
[Cloudflare model schema](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/) ·
[Native run-model endpoint](https://developers.cloudflare.com/api/ai/methods/run-model/)

## Free plan and verification

Cloud generation requires a Workers Free account, a token scoped to that
account, the operator's Free-plan confirmation in the environment, and
explicit consent for the prompt. Confirm the plan in the dashboard before
setting the flag. The inference token cannot verify the billing tier.
Cloudflare documents a 10,000 Neuron daily free allocation and a quota
error when a Free account exhausts it. The adapter makes a single inference
request with no automatic retry or fallback. Forecasting works without an
account or API token after the one-time tokenizer setup.
[Account setup in README](../README.md#optional-cloudflare-workers-free-generation) ·
[Cloudflare pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/) ·
[Quota errors](https://developers.cloudflare.com/workers-ai/platform/errors/)

All 47 automated tests passed and Python compilation passed. Tests cover the
exact REST payload, no-request validation paths,
usage parsing and mismatch, quota handling, SQLite, and real offline forecasts
with the pinned tokenizer. Transport tests use fixtures. An authenticated
generation was not performed. Cloudflare's served tokenizer revision and
token IDs, account-level model access, and live FP8 prediction error and
interval coverage still need independent verification. The local CASTILLO
token-count check does not establish any of these live properties.
