# Phase 07B · Cloud inference for Mistral v0.3

## Provider decision

**Featherless is the recommended hosted option** among the catalogs checked on
December 12, 2026. Its public model-detail API returned `active` for the exact
ID `mistralai/Mistral-7B-Instruct-v0.3`, with a 4,096-token context and a warm
availability tier. The model page advertises FP8. Account-level entitlement,
the deployed checkpoint hash, and live responses remain unverified.
[Public model metadata](https://api.featherless.ai/v1/models/mistralai/Mistral-7B-Instruct-v0.3) ·
[Model card](https://featherless.ai/models/mistralai/Mistral-7B-Instruct-v0.3)

| Provider | Exact-model finding |
| --- | --- |
| Featherless | Active model-detail entry. Requests require a key and a plan with access. [Catalog documentation](https://featherless.ai/docs/api-reference-models) |
| OpenRouter | The exact model has no active routing endpoints. [Model status](https://openrouter.ai/mistralai/mistral-7b-instruct-v0.3) |
| Hugging Face Inference Providers | The exact Hub model returned an empty provider mapping and the router model lookup returned 404. General monthly credits do not provide a route for this model. [Model mapping](https://huggingface.co/api/models/mistralai/Mistral-7B-Instruct-v0.3?expand=inferenceProviderMapping) · [Billing](https://huggingface.co/docs/inference-providers/pricing) |
| DeepInfra | The historical exact-model entry is marked deprecated and was absent from the public OpenAI-compatible listing. [Provider catalog](https://api.deepinfra.com/models/list) |
| OVHcloud | The exact ID was absent from the checked public OpenAI-compatible catalog. [Catalog endpoint](https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/models) |
| Hugging Face dedicated | An exact-model deployment recipe is available. This requires provisioning and paying for a dedicated runtime. AWS L4 is listed at $0.80 per hour. [Deployment recipe](https://endpoints.huggingface.co/new/mistralai/Mistral-7B-Instruct-v0.3?recipe=custom) · [Dedicated pricing](https://huggingface.co/docs/inference-endpoints/pricing) |

No active free API route for the exact model was verified in the checked
catalogs. Featherless published **$0.40 per million uncached input tokens**
and **$0.80 per million output tokens**. A 25-token prompt and 256-token
completion would use about **$0.000215** at those rates. One thousand such
requests would use about **$0.215**, excluding plan fees. Featherless lists
its Developer credit plan from **$50/month**. Confirm access and billing
terms before subscribing. [Model pricing](https://featherless.ai/models/mistralai/Mistral-7B-Instruct-v0.3) ·
[Plan billing](https://featherless.ai/docs/billing)

## Adapter behavior and verification

Local forecasting uses the same frozen pipeline, tokenizer, feature
extraction, and Phase 06D intervals. The Featherless adapter sends the exact
model ID and already-rendered Mistral prompt. It uses the documented raw
completion endpoint for control of the prompt format. Featherless continues
to document this endpoint, with technical support ended. The adapter uses
temperature 1.0, top-k 50, top-p 1.0, a capped output length and a seed.
Remote seed determinism is not guaranteed. [Completion API](https://featherless.ai/docs/completions)

Before completion, the adapter checks account access, context limits and
catalog rates, then requires the provider tokenizer IDs to match the
pinned local tokenizer for that exact rendered prompt. After completion it
verifies the returned model ID and records actual provider-reported input
and output usage, time, and the charge when reported through the existing
SQLite flow. A prompt count discrepancy is flagged for comparison. This
check cannot establish the provider checkpoint hash, inference equivalence,
or live forecast and interval accuracy. [Tokenizer API](https://featherless.ai/docs/v1-tokenize)

Cloud generation requires the server-side spending opt-in and explicit
prompt-sharing and charge approval in the Forecast page. Requests go to
the fixed HTTPS provider origin without redirects, automatic retries, or
model fallback. All **41 automated tests passed**. Network verification
used public metadata GET requests only. Authenticated tokenization and
completion calls remain untested, and no paid requests were made.
