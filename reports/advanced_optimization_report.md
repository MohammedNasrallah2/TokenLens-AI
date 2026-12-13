# Phase 06C model optimization

**Development selection: reference/phase06b_xgboost_tfidf**
at **156.29 validation MAE**. The best advanced candidate,
**full/xgboost_semantic**, scored **159.15**.
Selection used development validation MAE.

## Protocol

All scores use the same 1,999 development validation rows. Training rows
came from the cached CASTILLO sanitized training projection. Transitive
prompt components link IDs or exact prompt text. Validation-connected
rows were excluded. Seeded nested samples keep whole groups together.
The pilot used three configurations per candidate and three grouped
folds. The three highest-ranked eligible pilots advanced to 20,000 rows
using their pilot configurations. Full refitting was restricted to one
improving finalist within the local runtime budget.

The Ridge variants fit sparse word unigrams, word unigrams and bigrams,
or character 3–5 grams, using L2 regularization. Vocabulary, IDF, encoders,
and scalers fit inside folds. CatBoost uses the native model-name
categorical, with an inner grouped early-stopping split separate from
the outer scoring fold. The median inner best tree count sets the final
iteration budget. Model inputs are approved pre-generation fields and
prompt-derived features. Predictions are clipped below zero.

## Embeddings

The frozen [MiniLM Sentence Transformer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
runs through CPU ONNX. It truncates on the right to 256 tokens including
special tokens, applies attention-masked mean pooling, and L2-normalizes
the 384-vector. The exact prompt, revision, and encoding policy identify
the cached vector. The encoder receives no training updates.

The 64-prompt benchmark took **2.18 s**
at **29.4 prompts/s** and truncated
12 prompts.

- validation: 1,165 unique, 1,165 newly encoded, 308 truncated, 48.1 s.
- pilot: 407 unique, 407 newly encoded, 112 truncated, 22.9 s.
- expanded: 1,644 unique, 1,237 newly encoded, 448 truncated, 54.1 s.
- full: 6,834 unique, 5,190 newly encoded, 1,958 truncated, 233.7 s.

## Development comparison

| Stage | Candidate | Train rows | Train MAE | Val. MAE | Val. RMSE | Val. R² | Val. median AE | MAE gap | Fit s | CV s | Predict ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | phase06b_xgboost_tfidf | 83,190 | 101.92 | 156.29 | 244.95 | 0.4147 | 95.03 | 54.37 | 46.27 | 67.05 | 497.6 |
| pilot | ridge_unigrams | 4,995 | 122.80 | 201.69 | 288.21 | 0.1898 | 149.19 | 78.89 | 0.62 | 5.84 | 189.9 |
| pilot | ridge_word_bigrams | 4,995 | 123.13 | 201.92 | 287.78 | 0.1922 | 149.28 | 78.78 | 0.91 | 9.04 | 427.0 |
| pilot | ridge_char_ngrams | 4,995 | 123.98 | 197.80 | 283.74 | 0.2147 | 143.40 | 73.82 | 8.68 | 71.94 | 2564.2 |
| pilot | catboost_structured | 4,995 | 190.92 | 206.51 | 301.20 | 0.1151 | 149.96 | 15.59 | 0.34 | 6.10 | 7.3 |
| pilot | xgboost_semantic | 4,995 | 73.14 | 184.49 | 267.86 | 0.3002 | 129.23 | 111.35 | 3.31 | 20.08 | 33.1 |
| pilot | catboost_semantic | 4,995 | 121.61 | 196.28 | 281.16 | 0.2290 | 144.33 | 74.67 | 10.21 | 101.24 | 42.8 |
| expanded | xgboost_semantic | 19,998 | 82.89 | 168.62 | 252.06 | 0.3803 | 116.99 | 85.73 | 5.50 | 12.83 | 28.4 |
| expanded | catboost_semantic | 19,998 | 109.93 | 174.51 | 256.29 | 0.3593 | 124.60 | 64.58 | 21.63 | 56.76 | 41.7 |
| expanded | ridge_char_ngrams | 19,998 | 128.14 | 196.02 | 279.58 | 0.2376 | 142.55 | 67.88 | 27.62 | 76.13 | 2216.4 |
| expanded | weighted_ensemble | 19,998 | 90.31 | 166.74 | 248.28 | 0.3987 | 116.07 | 76.43 | 23.44 | 0.00 | 2245.2 |
| full | xgboost_semantic | 83,190 | 108.12 | 159.15 | 241.63 | 0.4305 | 108.08 | 51.02 | 17.22 | 0.00 | 82.0 |

MAE gap is validation minus in-sample training MAE. Training cohorts
differ across stages. Comparisons against the 83,190-row reference combine
model and data-size effects. Fit and CV times exclude embedding extraction.
Prediction times cover a warmed call for the 1,999 validation records and
exclude encoder work. Ensemble latency sums active members and combination
overhead. Ensemble fit time covers weight fitting only.

## Ensemble

Nonnegative weights summing to one were fit on shared grouped OOF rows
using OOF MAE optimization. Development validation labels did not enter the
weight fit. Reusing pilot configurations can make the OOF ranking optimistic.

- expanded_xgboost_semantic.joblib: 0.7585
- expanded_catboost_semantic.joblib: 0.0000
- expanded_ridge_char_ngrams.joblib: 0.2415

## Skipped work and limits

- No expanded fit for ridge_unigrams: outside the three highest-ranked eligible pilots.
- No expanded fit for ridge_word_bigrams: outside the three highest-ranked eligible pilots.
- No expanded fit for catboost_structured: outside the three highest-ranked eligible pilots.
- Full-size fits for the other candidates were outside the one-finalist budget.

Repeated development validation can make observed gains optimistic.
This phase read no official test data. A new independent evaluation dataset
is required to establish generalization. Live performance, unseen LLM
support, and Arabic prediction accuracy remain unvalidated.

[Comparison CSV](advanced_model_comparison.csv) ·
[MAE chart](figures/advanced_mae_comparison.png) ·
[RMSE chart](figures/advanced_rmse_comparison.png) ·
[Model metadata](../models/advanced/metadata.json)
