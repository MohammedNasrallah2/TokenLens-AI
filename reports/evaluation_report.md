# TokenLens AI final holdout evaluation

## Frozen model and holdout

Random Forest was frozen by Phase 05 validation MAE before test acquisition.
The saved pipeline was checked against its recorded SHA-256 digest.
The lowest holdout MAE was **171.98** from **Random forest**.
Random Forest remains the selected pipeline.

The [CASTILLO sanitized test split](https://huggingface.co/datasets/danfperam/castillo)
contained **14,120** source records at Parquet revision `92db54f9a0227857b233f903929179e2f40b453e`.
The unfiltered sample contains **5,000** records, sampled without
replacement with seed **42** across model, source dataset, and category.
The raw Parquet preserves the 14 source fields from Phase 02. Sampling
uses the source strata and never uses observed token counts.

| Overlap with training or validation | Records excluded |
| --- | ---: |
| Prompt ID only | 0 |
| Identical prompt text only | 0 |
| Both | 19 |
| Total | 19 |

Matches by development partition were **9 training**
and **10 validation**. Each partition count
uses either match rule. The exclusion total counts each test record once.

The final cohort contains **4,981 records** with zero training or
validation overlap by prompt ID and exact prompt text. The screen detects exact
matches, so differently formatted or paraphrased prompts may remain similar.
All six existing fitted pipelines used the unchanged 17-field shared extractor.

## Test comparison

| Pipeline | MAE | RMSE | R² | Median AE | Signed error | MAE gain vs. dummy | ≤50 | ≤100 | ≤200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy mean | 224.92 | 343.97 | -0.000 | 177.70 | -0.64 | +0.00% | 16.1% | 30.6% | 54.9% |
| Simple linear | 218.21 | 339.29 | 0.027 | 169.17 | -2.38 | +2.98% | 17.1% | 31.7% | 56.7% |
| Multiple linear | 218.16 | 334.15 | 0.056 | 169.45 | -2.89 | +3.01% | 17.2% | 32.4% | 56.6% |
| Decision tree | 187.42 | 310.35 | 0.186 | 129.84 | +0.42 | +16.67% | 20.5% | 39.7% | 67.3% |
| Random forest | 171.98 | 298.33 | 0.248 | 114.04 | -0.93 | +23.53% | 24.5% | 45.0% | 73.2% |
| XGBoost | 175.43 | 296.26 | 0.258 | 122.62 | +0.27 | +22.00% | 21.7% | 42.0% | 71.2% |

Errors are in tokens. Signed error is prediction minus actual. Threshold
percentages use inclusive absolute error bounds. Baseline improvement is
relative to the dummy's test MAE. R² describes explained variation.

Random Forest's MAE was **110.21** in training,
**180.28** in validation, and **171.98**
on the official holdout. Random forest had the largest earlier
train-to-validation gap at **70.08 tokens**. The gap indicates
that in-sample metrics are optimistic. The test reflects a separate prompt mix.

## Random Forest error analysis

Mean signed error was **-0.93 tokens** overall.
The shortest actual-output bin (≤100, n=723) had
signed error **+224.9 tokens**. The longest bin
(>1000, n=211) had signed error **-733.5 tokens**.
Across LLMs, mean signed error ranged from **-39.4**
for `mistralai--Ministral-8B-Instruct-2410` (n=391) to **+68.8**
for `google--gemma-3-12b-it` (n=284).
These bins condition on the observed outcome and describe where forecasts
miss. They are unavailable as inputs before generation. Other group
comparisons are descriptive and can reflect differences in prompt mix.

### LLM

| Group | Records | Actual mean | Predicted mean | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen--Qwen2.5-14B-Instruct | 392 | 397.4 | 399.6 | 128.2 | +2.2 |
| Qwen--Qwen2.5-32B-Instruct | 390 | 369.5 | 394.2 | 126.6 | +24.7 |
| Qwen--Qwen2.5-7B-Instruct-1M | 392 | 446.9 | 430.8 | 184.4 | -16.1 |
| google--gemma-3-12b-it | 284 | 481.4 | 550.2 | 295.0 | +68.8 |
| google--gemma-3-4b-it | 392 | 449.3 | 473.2 | 258.4 | +23.9 |
| meta-llama--Llama-3.1-8B-Instruct | 391 | 448.2 | 417.8 | 177.4 | -30.4 |
| meta-llama--Llama-3.2-1B-Instruct | 393 | 436.7 | 405.8 | 163.9 | -30.9 |
| meta-llama--Llama-3.2-3B-Instruct | 392 | 362.0 | 369.7 | 162.5 | +7.7 |
| meta-llama--Llama-3.3-70B-Instruct | 389 | 397.4 | 402.3 | 160.0 | +4.9 |
| microsoft--Phi-4-mini-instruct | 392 | 376.5 | 377.1 | 146.3 | +0.7 |
| mistralai--Ministral-8B-Instruct-2410 | 391 | 456.4 | 417.1 | 157.4 | -39.4 |
| mistralai--Mistral-7B-Instruct-v0.3 | 393 | 390.6 | 389.0 | 150.4 | -1.7 |
| mistralai--Mixtral-8x7B-Instruct-v0.1 | 390 | 398.6 | 391.3 | 158.8 | -7.3 |

### Input token length

| Group | Records | Actual mean | Predicted mean | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤64 | 1,960 | 412.1 | 399.7 | 234.7 | -12.3 |
| 65–128 | 704 | 343.7 | 341.3 | 119.4 | -2.5 |
| 129–256 | 940 | 392.3 | 384.8 | 114.5 | -7.5 |
| 257–512 | 803 | 401.5 | 431.0 | 115.6 | +29.5 |
| >512 | 574 | 567.1 | 575.2 | 195.5 | +8.1 |

### Actual mean output length

| Group | Records | Actual mean | Predicted mean | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤100 | 723 | 50.3 | 275.3 | 225.0 | +224.9 |
| (100, 250] | 857 | 176.6 | 312.2 | 148.3 | +135.6 |
| (250, 500] | 1,838 | 378.8 | 412.8 | 95.0 | +34.0 |
| (500, 1000] | 1,352 | 645.3 | 503.8 | 174.1 | -141.4 |
| >1000 | 211 | 1469.3 | 735.8 | 744.1 | -733.5 |

### Decoding settings

| Group | Records | Actual mean | Predicted mean | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| temp=0.6, top_k=50, top_p=0.9 | 1,565 | 411.1 | 398.9 | 165.9 | -12.2 |
| temp=0.7, top_k=20, top_p=0.8 | 1,174 | 404.7 | 408.2 | 146.4 | +3.6 |
| temp=1, top_k=50, top_p=1 | 2,167 | 420.9 | 421.8 | 185.6 | +0.8 |
| temp=1, top_k=64, top_p=0.95 | 75 | 475.6 | 588.9 | 304.3 | +113.2 |

### Task category

| Group | Records | Actual mean | Predicted mean | MAE | Signed error |
| --- | ---: | ---: | ---: | ---: | ---: |
| brainstorming | 117 | 497.9 | 449.2 | 232.2 | -48.6 |
| classification | 143 | 155.4 | 273.4 | 149.3 | +117.9 |
| closed_qa | 117 | 157.2 | 217.9 | 135.8 | +60.7 |
| creative_writing | 52 | 499.8 | 436.9 | 157.5 | -62.9 |
| general_qa | 143 | 553.3 | 446.6 | 182.2 | -106.7 |
| information_extraction | 91 | 136.0 | 222.4 | 149.2 | +86.4 |
| open_qa | 234 | 264.8 | 446.6 | 261.4 | +181.8 |
| summarization | 78 | 225.7 | 232.0 | 131.2 | +6.3 |
| undefined | 4,006 | 441.9 | 428.1 | 168.0 | -13.8 |

## Individual completions

The primary target is `output_mean`, which weights each record once.
Repeating its forecast for each of the **49,751 retained
completions** produces a completion-weighted MAE of **186.39**,
RMSE of **344.69**, median absolute error of
**124.88**, and mean signed error of
**+0.29 tokens**. The completion-level
within-50, within-100, and within-200 shares are **21.0%**,
**40.8%**, and **69.5%**.
The median within-record range from shortest to longest completion was
**179.0 tokens**.
Records with more retained completions carry more weight in this comparison.

## Integration assessment

Random Forest is suitable for **experimental integration as a labeled
expected-length estimate** for supported CASTILLO models. It beats the dummy
by **23.53%** in test MAE and lands within 200
tokens for **73.2%** of records. Long outputs can be
substantially underestimated. These results support displaying an estimate
in an experiment. They leave budget enforcement, per-request guarantees,
current live providers, unseen LLMs, and Arabic accuracy unvalidated.
Sanitized outcomes may underrepresent degenerate or capped live outputs.

## Artifacts

- [Test comparison CSV](test_model_comparison.csv)
- [Test predictions](test_predictions.parquet)
- [Per-group error analysis](model_error_analysis.csv)
- [Mae comparison](figures/evaluation_mae_comparison.png)
- [Train validation test](figures/evaluation_train_validation_test.png)
- [Actual vs predicted](figures/evaluation_actual_vs_predicted.png)
- [Residual distribution](figures/evaluation_residual_distribution.png)
- [Error by llm](figures/evaluation_error_by_llm.png)
- [Error by output length](figures/evaluation_error_by_output_length.png)
