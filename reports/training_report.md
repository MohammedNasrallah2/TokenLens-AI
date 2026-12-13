# TokenLens AI model training

**Provisional selection:** Random forest, ranked by validation MAE.
The official upstream test split remains reserved for final evaluation.

## Validation comparison

| Model | MAE | RMSE | R² | Median AE | MAE gain vs. dummy | Fit (s) | CV (s) | Predict (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy mean | 225.63 | 320.37 | -0.001 | 170.40 | +0.00% | 0.177 | 0.00 | 1.577 |
| Simple linear | 217.64 | 314.05 | 0.038 | 160.83 | +3.54% | 0.006 | 0.00 | 2.373 |
| Multiple linear | 217.94 | 306.31 | 0.085 | 164.63 | +3.41% | 0.039 | 0.00 | 5.891 |
| Decision tree | 194.75 | 287.28 | 0.195 | 133.80 | +13.68% | 0.048 | 0.54 | 5.511 |
| Random forest | 180.28 | 276.77 | 0.253 | 114.86 | +20.10% | 1.524 | 9.87 | 39.841 |
| XGBoost | 181.07 | 273.31 | 0.271 | 122.43 | +19.75% | 0.850 | 8.29 | 11.479 |

Error metrics are in tokens. MAE gain is relative to the training-mean
dummy. The MAE lead over XGBoost is **0.78 tokens**.
XGBoost recorded the lowest RMSE at
**273.31 tokens**. Fit time is the final fit on all
train rows and excludes CV.
Prediction time is the median of 5 warmed calls for all
1,999 validation rows, including fitted preprocessing
and clipping. Timings depend on local hardware and current workload.

## Training comparison

| Model | MAE | RMSE | R² | Median AE | Validation − train MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy mean | 229.37 | 315.94 | 0.000 | 185.50 | -3.74 |
| Simple linear | 220.99 | 308.63 | 0.046 | 176.35 | -3.35 |
| Multiple linear | 218.13 | 297.92 | 0.111 | 175.10 | -0.19 |
| Decision tree | 170.63 | 244.86 | 0.399 | 123.77 | +24.13 |
| Random forest | 110.21 | 165.03 | 0.727 | 76.22 | +70.08 |
| XGBoost | 142.02 | 197.47 | 0.609 | 108.72 | +39.05 |

Random forest had the largest validation-minus-training MAE gap
at **70.08 tokens**. Training
metrics are in-sample. The selected model's mean validation residual
(prediction minus actual) was **-0.84 tokens**.

## Training protocol

The existing **8,001 training** and
**1,999 validation** rows supplied the target
`output_mean`. The five approved base inputs and twelve deterministic
prompt descriptors came from the nested feature struct. The dummy uses
the training mean. Simple linear uses only `input_size`. The other four
models use all 17 approved inputs. Model names are one-hot encoded for
full-feature models. Numeric length and prompt descriptors are standardized
for linear regression. Recorded decoding settings pass through unchanged.

Each tree-based model tried four combinations with 3-fold grouped CV
on **4,591** training prompt groups.
Groups join records transitively by original prompt ID or identical prompt
text. Every fold was checked for both kinds of overlap. Pipelines fit
learned preprocessing inside each fold and during the final training
fit. The splitter and stochastic regressors use seed 42.

| Tuned model | Mean grouped CV MAE | Selected hyperparameters |
| --- | ---: | --- |
| Decision tree | 188.74 | `{"max_depth": 10, "min_samples_leaf": 20}` |
| Random forest | 176.31 | `{"max_depth": 16, "min_samples_leaf": 3}` |
| XGBoost | 177.67 | `{"learning_rate": 0.04, "max_depth": 6}` |

All predictions are verified finite and clipped at zero while remaining
fractional. The same rule applies during tuning, evaluation, and reload.
Identifiers and prompt text support grouping and audit. The model matrices
are constructed solely from the approved feature struct.

## Artifacts

- [Comparison CSV](model_comparison.csv) and [validation predictions](validation_predictions.parquet).
- [Model metadata and dependency versions](../models/metadata.json).
- [MAE](figures/training_mae_comparison.png) and [RMSE](figures/training_rmse_comparison.png).
- [Actual vs. predicted](figures/training_actual_vs_predicted.png) and [residual distribution](figures/training_residual_distribution.png).
- [Training vs. validation](figures/training_train_vs_validation.png).

The validation scores reflect the sampled CASTILLO benchmark and observed
models. They do not establish performance for unseen models, live provider
traffic, Arabic prompts, or the official test split.
