# Phase 07C · Free inference availability

Catalog and documentation snapshot for December 12, 2026. The 13 IDs and
sampling values come from the project's cached CASTILLO training projection.
Checks used public metadata and documentation. No inference calls or model
downloads were made.

## Practical choice

Use offline forecasting for the existing **Mistral 7B Instruct v0.3** app.
No free route for that exact model was verified with the required settings
and token accounting. The existing Featherless adapter remains available
only through its configured, explicit paid opt-in. The strongest documented
free-quota candidate for a separate evaluation is Cloudflare Workers AI's
**Llama 3.3 70B Instruct FP8** deployment. It serves a different model from
the app's selected Mistral and would require its own tokenizer pairing and
live validation before integration.

## Exact model coverage

Settings are listed as temperature / top-k / top-p. OpenRouter's active
catalog had paid entries for five exact IDs and no zero-priced exact entries.
Hugging Face had catalog-backed routes for the same five IDs. These providers
charge per token, with limited Hugging Face account credits potentially
covering usage. The other eight had empty Hub mappings and no active provider
in the exact router lookup. [OpenRouter catalog](https://openrouter.ai/api/v1/models) ·
[Hugging Face router metadata](https://huggingface.co/docs/inference-providers/en/hub-api) ·
[Hugging Face billing](https://huggingface.co/docs/inference-providers/pricing)

| Exact training model | CASTILLO settings | Finding |
| --- | --- | --- |
| **mistralai/Mistral-7B-Instruct-v0.3** | 1 / 50 / 1 | OpenRouter has zero endpoints. Hugging Face router returned 404. A NVIDIA model reference exists, while the exact ID was absent from its public hosted roster. Featherless lists the exact ID as active on its plan-based service. |
| **Qwen/Qwen2.5-14B-Instruct** | 0.7 / 20 / 0.8 | No active exact OpenRouter or Hugging Face route. No compatible free endpoint verified in the additional checks. |
| **microsoft/Phi-4-mini-instruct** | 1 / 50 / 1 | NVIDIA documents a hosted trial under the exact model name, but its public hosted roster omitted that ID. Its request schema did not document top-k. GitHub Models is retired. |
| Qwen/Qwen2.5-32B-Instruct | 0.7 / 20 / 0.8 | No active exact route in the two routers. Code-tuned editions are separate checkpoints. |
| Qwen/Qwen2.5-7B-Instruct-1M | 0.7 / 20 / 0.8 | No active exact route in the two routers. The ordinary 7B Instruct checkpoint has a separate ID. |
| mistralai/Ministral-8B-Instruct-2410 | 1 / 50 / 1 | No active exact route in the two routers. Later releases and rolling aliases do not establish the 2410 checkpoint. |
| mistralai/Mixtral-8x7B-Instruct-v0.1 | 1 / 50 / 1 | No active exact route in the two routers. NVIDIA documents a Mixtral 8×7B alias, but exact revision and no-cost access were unconfirmed. |
| meta-llama/Llama-3.1-8B-Instruct | 0.6 / 50 / 0.9 | Paid router entries. Hugging Face credits may cover eligible usage. Groq shut down free/developer access; Cloudflare’s checked `-fast` model page marked the ID unavailable. |
| meta-llama/Llama-3.2-1B-Instruct | 0.6 / 50 / 0.9 | No active exact route in the two routers. Cloudflare marked the model deprecated on November 20. |
| meta-llama/Llama-3.2-3B-Instruct | 0.6 / 50 / 0.9 | Paid router entry, potentially covered by Hugging Face credits. Cloudflare marked the model deprecated on November 20. |
| meta-llama/Llama-3.3-70B-Instruct | 0.6 / 50 / 0.9 | Cloudflare documents an active FP8 deployment on Workers AI. Paid router entries also exist. Groq shut down free/developer access. |
| google/gemma-3-4b-it | 1 / 50 / 1 and 1 / 64 / 0.95 | Paid router entries, potentially covered by Hugging Face credits. Exact name present in NVIDIA’s public hosted roster. Free trial entitlement, sampler coverage, and tokenizer parity were unconfirmed. |
| google/gemma-3-12b-it | 1 / 50 / 1 | Paid router entries, potentially covered by Hugging Face credits. Exact name present on NVIDIA’s public hosted roster with the same verification gaps. Cloudflare deprecated its 12B route. |

Priority model evidence and lifecycle notices. [Mistral on OpenRouter](https://openrouter.ai/mistralai/mistral-7b-instruct-v0.3) ·
[Exact Featherless model entry](https://api.featherless.ai/v1/models/mistralai/Mistral-7B-Instruct-v0.3) ·
[NVIDIA public roster](https://integrate.api.nvidia.com/v1/models) ·
[NVIDIA Phi API schema](https://docs.api.nvidia.com/nim/reference/microsoft-phi-4-mini-instruct-infer) ·
[NVIDIA trial terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf) ·
[GitHub Models retirement](https://github.blog/changelog/2026-07-30-github-models-is-now-retired/) ·
[Groq shutdowns](https://console.groq.com/docs/deprecations) ·
[Cloudflare May deprecations](https://developers.cloudflare.com/changelog/post/2026-05-08-planned-model-deprecations/) ·
[Cloudflare November deprecations](https://developers.cloudflare.com/changelog/post/2026-11-05-planned-model-deprecations/)

## Documented compatibility and verification limits

- **Cloudflare Llama 3.3 FP8.** The model schema accepts temperature 0.6,
  top-k 50, and top-p 0.9. It documents raw prompts, output limits, and
  synchronous `usage`. Workers Free includes 10,000 Neurons per day and
  rejects requests beyond the allocation. The published model identity
  describes the FP8 deployment. The exact weight revision, prompt tokenizer
  parity, and account-specific response counters remain unverified.
  [Model request and response schema](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/) ·
  [Free allocation](https://developers.cloudflare.com/workers-ai/platform/pricing/)
- **Hugging Face credit-funded routes.** The billing table publishes $0.10
  monthly for free accounts, subject to change. The router advertises
  `top_k` on some live routes for each of the five IDs, and the chat API
  documents input and completion usage. A future test would need to pin
  a route whose parameters match the specific training combination, verify
  account credits, and compare its reported counts to the local tokenizer.
  [Chat response schema](https://huggingface.co/docs/inference-providers/en/tasks/chat-completion) ·
  [Billing](https://huggingface.co/docs/inference-providers/pricing)

The offline smoke check used the existing frozen pipeline, pinned Mistral
tokenizer, and both interval targets with socket connections blocked. The
25-token input reproduced the **456.61-token** expected forecast. Existing
application files, trained models, and the Featherless adapter were preserved.
