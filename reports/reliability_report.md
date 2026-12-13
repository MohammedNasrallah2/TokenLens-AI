# Phase 06D prediction reliability

## Frozen pipeline and per-LLM results

The unchanged Phase 06B XGBoost + TF-IDF pipeline reproduced **156.29 MAE**
on the existing **1,999-row** development validation set. The run
verified the saved SHA-256 and performed no training.
Errors are in tokens. Signed error is prediction minus actual. Prompt
groups link transitive matches by prompt ID or exact prompt text. R² is
computed separately within each model.

| LLM | Records | Prompt groups | MAE | RMSE | R² | Median AE | Signed error | ≤50 | ≤100 | ≤200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mistralai--Mistral-7B-Instruct-v0.3 | 139 | 139 | 113.16 | 157.52 | 0.403 | 77.79 | +16.49 | 34.5% | 61.9% | 84.2% |
| Qwen--Qwen2.5-14B-Instruct | 164 | 164 | 117.89 | 171.87 | 0.432 | 74.34 | +8.20 | 33.5% | 57.9% | 84.1% |
| microsoft--Phi-4-mini-instruct | 128 | 128 | 121.53 | 167.16 | 0.451 | 91.29 | +0.90 | 33.6% | 54.7% | 79.7% |
| Qwen--Qwen2.5-32B-Instruct | 191 | 191 | 122.28 | 168.59 | 0.388 | 86.19 | +1.83 | 32.5% | 55.5% | 81.2% |
| mistralai--Ministral-8B-Instruct-2410 | 147 | 147 | 122.67 | 166.42 | 0.540 | 85.19 | -12.46 | 27.2% | 55.8% | 83.0% |
| meta-llama--Llama-3.2-3B-Instruct | 156 | 156 | 143.43 | 240.98 | 0.186 | 80.12 | +6.01 | 37.2% | 57.1% | 75.6% |
| mistralai--Mixtral-8x7B-Instruct-v0.1 | 156 | 156 | 145.36 | 199.59 | 0.322 | 100.56 | -23.46 | 20.5% | 49.4% | 78.2% |
| meta-llama--Llama-3.3-70B-Instruct | 161 | 161 | 147.24 | 223.58 | 0.213 | 90.80 | -16.37 | 25.5% | 54.7% | 77.6% |
| meta-llama--Llama-3.1-8B-Instruct | 175 | 175 | 153.57 | 246.63 | 0.317 | 98.91 | -14.08 | 26.9% | 50.3% | 78.9% |
| meta-llama--Llama-3.2-1B-Instruct | 123 | 123 | 153.81 | 221.97 | 0.190 | 101.65 | +1.32 | 27.6% | 49.6% | 73.2% |
| Qwen--Qwen2.5-7B-Instruct-1M | 132 | 132 | 158.68 | 258.89 | 0.317 | 93.25 | -17.08 | 28.0% | 52.3% | 77.3% |
| google--gemma-3-4b-it | 180 | 180 | 233.35 | 340.56 | 0.435 | 124.28 | +31.21 | 20.6% | 42.8% | 62.8% |
| google--gemma-3-12b-it | 147 | 147 | 291.92 | 442.82 | 0.492 | 134.95 | -7.87 | 16.3% | 36.7% | 59.9% |

**Candidates for a first independent trial:** mistralai--Mistral-7B-Instruct-v0.3, Qwen--Qwen2.5-14B-Instruct, microsoft--Phi-4-mini-instruct. These models
had the lowest development MAE. Their prompt and generation mixes can differ;
the ranking does not establish independently validated or causal differences.

## Error breakdowns

### Input token length

| Group | Records | Prompt groups | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: |
| (-inf, 64.0] | 754 | 449 | 198.97 | -2.12 |
| (64.0, 128.0] | 311 | 194 | 121.15 | +1.47 |
| (128.0, 256.0] | 391 | 235 | 116.51 | -3.54 |
| (256.0, 512.0] | 305 | 190 | 133.23 | +1.04 |
| (512.0, inf] | 238 | 149 | 161.86 | -4.10 |

### Actual mean output length

| Group | Records | Prompt groups | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: |
| (-inf, 100.0] | 273 | 182 | 199.69 | +196.43 |
| (100.0, 250.0] | 321 | 264 | 139.07 | +126.22 |
| (250.0, 500.0] | 764 | 546 | 89.86 | +26.22 |
| (500.0, 1000.0] | 533 | 405 | 158.73 | -109.16 |
| (1000.0, inf] | 108 | 94 | 555.62 | -547.91 |

### Decoding settings

| Group | Records | Prompt groups | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: |
| temp 0.6, top-k 50, top-p 0.9 | 615 | 533 | 149.39 | -6.51 |
| temp 0.7, top-k 20, top-p 0.8 | 487 | 429 | 130.67 | -1.15 |
| temp 1, top-k 50, top-p 1 | 864 | 668 | 169.68 | -0.32 |
| temp 1, top-k 64, top-p 0.95 | 33 | 33 | 312.15 | +50.16 |

The smallest and largest actual-output bins had mean signed errors of
**+196.43** and
**-547.91 tokens**, respectively.
The highest input-bin MAE was **198.97** at (-inf, 64.0]
input tokens. The highest settings MAE was **312.15**
for temp 1, top-k 64, top-p 0.95 across 33 records.

Actual output bins describe misses after generation. Settings are
observational combinations and their differences can reflect model and
prompt composition.

## Exploratory intervals

Seed 42 split complete prompt groups into **970 calibration
records across 582 groups** and
**1,029 assessment records across 583 groups**.
There was zero shared ID, text, or group. A group's score is its maximum
absolute residual. Radii use the one-based order statistic
ceil((group count + 1) × nominal coverage). Per-model calibration requires at
least 30 groups, otherwise the pooled group-max radius applies.
Bounds center on the frozen prediction and clip the lower bound at zero.

Expected-length intervals use residuals against each published output mean.
Individual-response intervals use each retained output count separately and
take the maximum across completions and records in the calibration group.
These are empirical ranges for observed targets. The expected-length
interval is not a confidence interval for the latent generation mean.
Observation coverage weights records or completions equally. Group coverage
counts a group only when every observed target within it is covered.

| Target | Nominal | Assessment observations | Coverage | All-in-group coverage | Mean width (tokens) | Pooled observations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| output_mean | 80% | 1,029 | 80.8% | 76.7% | 477.2 | 0 |
| output_mean | 90% | 1,029 | 90.0% | 87.5% | 687.9 | 0 |
| individual_completion | 80% | 10,278 | 89.8% | 74.3% | 713.1 | 0 |
| individual_completion | 90% | 10,278 | 94.6% | 84.9% | 922.1 | 0 |

The development partition previously influenced model selection. These
intervals are exploratory and carry no coverage guarantee. Finite repeated
samples estimate the mean target, and CASTILLO sanitization can change the
completion-length distribution relative to live traffic. Coverage for future
requests and unsupported languages remains unverified.

## Independent evaluation

Use the offline collector to freeze new prompts, exact checkpoint and
tokenizer revisions, prompt-format contract, decoding settings, repeat count,
and metrics before any generation. It checks the cached full official
training projection, the project development data, and the existing test
sample for overlaps. Exact text and ID checks cannot detect all paraphrases.
The operator must verify prompt provenance, runtime/tokenizer compatibility,
and actual token counts before collecting authorized responses. This phase
collected no responses.

[Per-LLM metrics](per_llm_metrics.csv) · [Interval results](interval_evaluation.csv) ·
[Calibration radii](interval_calibration.json) ·
[Per-LLM chart](figures/reliability_per_llm_mae.png) ·
[Interval chart](figures/reliability_interval_assessment.png)
