# CASTILLO training-set EDA

Analysis uses the **8,001 rows** assigned to training in Phase 03.
The plotted outcome, `output_mean`, is the mean token count of retained
completions per record. Every record receives equal weight.

## Findings

- Input length has a median of **112 tokens**, a 95th
  percentile of **813.0**, and a maximum of
  **2,534**. Output means have a median of **374.9**,
  a 95th percentile of **972.7**, and a maximum of
  **3,336.9**. The longer upper tails motivate showing log-scaled
  distributions while retaining all records.
- Pearson correlation between input length and output mean is
  **+0.214**. The scatter plot shows variation
  in output length among prompts of comparable token counts.
- Across the 13 models, the lowest average is **358.3**
  tokens for `meta-llama--Llama-3.2-3B-Instruct` and the highest is **554.3**
  for `google--gemma-3-12b-it`. The model boxplots show overlap in their
  distributions and retain visible outliers.
- The data contain **4** observed decoding combinations.
  The setting chart shows marginal means and sample counts for each value.
  Settings, models, and benchmark composition may be associated. These
  comparisons do not establish causal effects or isolate each setting.
- `undefined` accounts for **6,442 rows
  (80.5%)**. The category chart
  includes it as published. A task-label feature is unsuitable for live use
  without a compatible source of categories before generation.

## Generation-setting summaries

| Setting | Value | Records | Mean output tokens |
| --- | ---: | ---: | ---: |
| Temperature | 0.6 | 2,402 | 393.2 |
| Temperature | 0.7 | 1,886 | 411.1 |
| Temperature | 1 | 3,713 | 429.4 |
| Top-k | 20 | 1,886 | 411.1 |
| Top-k | 50 | 6,000 | 413.1 |
| Top-k | 64 | 115 | 522.7 |
| Top-p | 0.8 | 1,886 | 411.1 |
| Top-p | 0.9 | 2,402 | 393.2 |
| Top-p | 0.95 | 115 | 522.7 |
| Top-p | 1 | 3,598 | 426.4 |

### Joint decoding settings

| Temperature | Top-k | Top-p | Records | Mean output tokens |
| ---: | ---: | ---: | ---: | ---: |
| 0.6 | 50 | 0.9 | 2,402 | 393.2 |
| 0.7 | 20 | 0.8 | 1,886 | 411.1 |
| 1 | 50 | 1 | 3,598 | 426.4 |
| 1 | 64 | 0.95 | 115 | 522.7 |

## Figures

- [Input token distribution](figures/input_distribution.png)
- [Mean output token distribution](figures/output_distribution.png)
- [Input tokens vs. mean output tokens](figures/input_vs_output.png)
- [Average output tokens by LLM](figures/average_by_model.png)
- [Output token distribution by LLM](figures/boxplots_by_model.png)
- [Generation settings and output length](figures/generation_settings.png)
- [Pearson correlation heatmap](figures/correlation_heatmap.png)
- [Task category distribution](figures/category_distribution.png)

## Limitations and feature choices

This is a stratified sample of the sanitized CASTILLO training data, so model
and task summaries depend on the benchmark and sampling mix. Repeated prompts
and related model settings limit the interpretation of aggregate comparisons.
Pearson correlations describe linear association. The underlying data aggregate
several completions per record, and sanitization can reduce representation of
degenerate or capped generations. Current deployment behavior, unseen models,
and multilingual prediction accuracy require separate validation. See the
[CASTILLO paper](https://arxiv.org/abs/2505.16881).

The candidate inputs are pre-generation metadata and deterministic lexical
descriptors. Length, formatting, and instruction cues are hypotheses for
later evaluation. Validation rows were reserved from this analysis.
