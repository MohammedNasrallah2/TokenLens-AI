# CASTILLO dataset inspection

## Source and collection

[CASTILLO](https://huggingface.co/datasets/danfperam/castillo) was published by
Daniel Perez-Ramirez, Dejan Kostic, and Magnus Boman under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
It aggregates repeated completions for each prompt, model, and decoding setup.

The Hub publishes `original`, `sanitized`, and `degenerate` configurations.
The [viewer split inventory](https://datasets-server.huggingface.co/splits?dataset=danfperam%2Fcastillo)
lists `train`, `test`, `validate`, and the combined `full` for each. This sample
uses only `sanitized/train`, leaving the upstream holdouts available for future
evaluation. Sanitization was performed by the source authors, who removed
detected degenerate generations and recomputed the statistics.

The source contained **97,825 training rows** at
[Parquet revision `92db54f9a0227857b233f903929179e2f40b453e`](https://huggingface.co/datasets/danfperam/castillo/tree/92db54f9a0227857b233f903929179e2f40b453e/sanitized/train).
A 32-row projected preview was used to verify fields before collection. The
collection script reserves one row per observed model × source dataset ×
category stratum, including missing categories. It allocates the remaining
sample proportionally to the remaining counts and samples without replacement
with seed **42**. The sample covers training strata, with slight
overrepresentation of rare groups. Parquet projection excludes the longest
and shortest response texts and output percentiles. Selected values are
retained as published.

## Shape, schema, and missing values

**10,000 records × 14 columns** in
`data/raw/castillo_sanitized_train_10000.parquet`. Missing values below count null
cells. Arrow list types preserve the ordered output token counts.

| Column | Parquet/Arrow type | Missing |
| --- | --- | ---: |
| `sample_id` | `string` | 0 |
| `prompt_id` | `string` | 0 |
| `prompt_text` | `string` | 0 |
| `model` | `string` | 0 |
| `dataset` | `string` | 0 |
| `input_size` | `int64` | 0 |
| `output_sizes` | `list<element: int64>` | 0 |
| `output_mean` | `double` | 0 |
| `output_std` | `double` | 0 |
| `temp` | `double` | 0 |
| `top_k` | `int64` | 0 |
| `top_p` | `double` | 0 |
| `category` | `string` | 0 |
| `gen_time` | `double` | 0 |

## Duplicate records and prompt groups

- Exact duplicate rows beyond the first occurrence across the saved columns: **0**.
- Repeated `sample_id` values beyond the first occurrence: **0**.
- Distinct non-null `prompt_id` values: **5,756**, of which **2,885** appear more than once.

## Model coverage

The sample includes **13** distinct models.

| Value | Records |
| --- | ---: |
| Qwen--Qwen2.5-14B-Instruct | 791 |
| meta-llama--Llama-3.3-70B-Instruct | 791 |
| mistralai--Mistral-7B-Instruct-v0.3 | 791 |
| Qwen--Qwen2.5-32B-Instruct | 791 |
| meta-llama--Llama-3.1-8B-Instruct | 791 |
| microsoft--Phi-4-mini-instruct | 791 |
| mistralai--Ministral-8B-Instruct-2410 | 791 |
| meta-llama--Llama-3.2-3B-Instruct | 791 |
| google--gemma-3-4b-it | 791 |
| Qwen--Qwen2.5-7B-Instruct-1M | 791 |
| mistralai--Mixtral-8x7B-Instruct-v0.1 | 789 |
| google--gemma-3-12b-it | 657 |
| meta-llama--Llama-3.2-1B-Instruct | 644 |

## Task coverage

The `category` field contains **9** observed
non-null labels. The literal source value `undefined` accounts for
**8,079 records (80.8%)**.
It is preserved verbatim and counted separately from nulls. Source datasets
provide additional context for task coverage.

| Value | Records |
| --- | ---: |
| undefined | 8,079 |
| open_qa | 468 |
| classification | 273 |
| general_qa | 273 |
| brainstorming | 233 |
| closed_qa | 232 |
| information_extraction | 195 |
| summarization | 156 |
| creative_writing | 91 |

### Source datasets

| Value | Records |
| --- | ---: |
| DollyDataset | 1,921 |
| Alpaca | 1,783 |
| ShareGPT | 1,774 |
| Apps | 1,720 |
| BigCodeBench | 1,013 |
| Mbpp | 897 |
| DS1000 | 892 |

## Input and output token statistics

Per-record means weight every record equally. The per-completion summary
weights every retained completion equally.

| Token count | N | Min | P25 | Median | Mean | P75 | P95 | Max | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Input tokens per record | 10,000 | 4.00 | 43.00 | 113.00 | 231.14 | 279.00 | 825.05 | 2,534.00 | 343.86 |
| Mean output tokens per record | 10,000 | 1.00 | 192.50 | 377.60 | 416.36 | 554.52 | 979.54 | 3,336.90 | 316.84 |
| Output tokens per completion | 99,871 | 1.00 | 180.00 | 369.00 | 415.80 | 558.00 | 1,005.00 | 14,899.00 | 346.34 |

### Retained completions per record

| Value | Records |
| --- | ---: |
| 10 | 9,919 |
| 9 | 56 |
| 8 | 16 |
| 5 | 3 |
| 7 | 3 |
| 3 | 1 |
| 6 | 1 |
| 4 | 1 |

## Language coverage

The dataset card tags the collection as **English** and **code**. There is no
row-level language column, so per-language counts and multilingual coverage
cannot be verified from these records. The source dataset counts above show
benchmark coverage, including programming tasks.

## Recommended regression target

Use `output_mean` to estimate the expected output token count before a
generation request. It averages the retained completions for a prompt and
generation setup. An individual completion can differ substantially from that
mean. Records with fewer retained completions provide noisier labels.

## Leakage risks

- Exclude `output_sizes`, `output_std`, and `gen_time` from all prediction
  inputs. Reserve `output_mean` for the target. Response text and output
  percentiles would also leak post-generation information.
- Retain the original `prompt_id` for grouped train/test splitting across
  models and settings. Keep IDs out of the feature set. Check for shared
  prompts before evaluating against an upstream holdout.
- Only use `dataset` or `category` features if equivalent values can be
  assigned before a live request. Benchmark identifiers can encode shortcuts
  that disappear in production.

## Limitations for live LLM integration

- Token counts depend on the model tokenizer, chat template, and request
  construction. Providers may count system instructions, tool messages,
  reasoning tokens, and billable tokens differently.
- Model versions, decoding defaults, output limits, stop sequences, and
  provider-specific behavior can shift length distributions. Benchmark prompts
  may underrepresent live conversations, tool use, and languages beyond the
  dataset card's coverage.
- Sanitized output lengths omit detected degeneration. The sample may
  underrepresent long, repetitive, or capped generations seen in production.
  The dataset has no live pricing or billing information.
- `temp` has **3** observed distinct values.
- `top_k` has **3** observed distinct values.
- `top_p` has **4** observed distinct values.
