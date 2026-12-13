# CASTILLO model optimization

**Frozen development selection:** `xgboost_tfidf`, validation MAE
**156.29 tokens**. The selection was written before
opening the fresh holdout.

## Starting point

Phase 05 did not contain sample-size learning curves. Its training-to-validation
MAE gaps were **70.08 tokens** for Random Forest and **39.05 tokens** for
XGBoost. Earlier test MAEs were **171.98**
and **175.43**. Those test scores are historical
context. Earlier test prompt identities are used only to exclude them
from the fresh holdout.

## Method and cost

The [pinned CASTILLO sanitized training split](https://huggingface.co/datasets/danfperam/castillo)
contained 97,825 records. After removing
0 invalid, 0 duplicate, and
14,635 validation-connected records, the final
fits used all **83,190 eligible rows**
across **6,834 prompt groups**.
The unchanged **1,999-row** Phase 05 development
validation cohort served as the common comparison set.

Three-fold grouped CV screened four configurations for each family and
feature mode using **11,998 rows** sampled by whole prompt
group with seed 42. Fits and scoring folds kept transitive matches by
ID or identical prompt text together. TF-IDF adds up to 96 word
unigram/bigram columns. Vocabulary, IDF, and categorical encoding fit inside
each training fold or training-size subset. Decoding settings pass through
unchanged. The vocabulary cap keeps the dense training matrix bounded.
All pipelines share the Phase 05 nonnegative prediction rule.

Searches ran serially with up to 2 estimator workers.
Development took **796.1 s** excluding
source loading. Loading the source for the development run took
**0.5 s**. Timing is machine-dependent.
See the [frozen manifest](../models/optimized/metadata.json) for configurations,
CV variability, artifact hashes, and dependency versions.

The lightweight continuation fit one regularized XGBoost TF-IDF candidate on **19,998 rows** in **1,644 complete prompt groups**. It screened 4 configurations with 3 grouped folds and took **70.7 s** end to end. The completed full-data fits and learning curves were retained. Additional full-data Random Forest TF-IDF searches and new full-data fits were skipped. The original development manifest is archived alongside the final frozen selection.


## Before and after on development validation

| Model | Train rows | Train MAE | Val. MAE | Val. RMSE | Val. R² | Val. median AE | Val. − train MAE | CV s | Fit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original_random_forest | 8,001 | 110.21 | 180.28 | 276.77 | 0.2528 | 114.86 | +70.08 | 9.9 | 1.5 |
| original_xgboost | 8,001 | 142.02 | 181.07 | 273.31 | 0.2714 | 122.43 | +39.05 | 8.3 | 0.8 |
| random_forest_structured | 83,190 | 146.20 | 177.21 | 271.34 | 0.2819 | 114.31 | +31.01 | 31.7 | 21.5 |
| random_forest_tfidf | 83,190 | 94.30 | 159.93 | 252.12 | 0.3800 | 96.97 | +65.63 | 128.6 | 172.7 |
| xgboost_structured | 83,190 | 164.32 | 178.77 | 268.37 | 0.2975 | 122.44 | +14.45 | 16.9 | 2.2 |
| xgboost_tfidf | 83,190 | 101.92 | 156.29 | 244.95 | 0.4147 | 95.03 | +54.37 | 67.0 | 46.3 |
| xgboost_tfidf_lightweight | 19,998 | 126.11 | 172.47 | 256.46 | 0.3585 | 119.80 | +46.36 | 52.2 | 6.1 |

In-sample training metrics for the original and expanded fits use their
respective cohorts. The gap is diagnostic. Validation metrics share the
same held-out rows. CV measures performance on a separate development
subset and is used only within each search.

## Learning curves

Fixed tuned configurations for each family's best development feature mode
were refit on nested seeded subsets of complete training prompt groups.
Each point scores the same development validation partition. The final
point reuses the full-data fit. The curves describe this particular split
and group ordering.

| Model | Train rows | Train MAE | Val. MAE | Fit s |
| --- | ---: | ---: | ---: | ---: |
| random_forest_tfidf | 7,999.0 | 82.48 | 177.50 | 10.9 |
| random_forest_tfidf | 23,994.0 | 87.77 | 169.61 | 44.6 |
| random_forest_tfidf | 47,995.0 | 89.66 | 160.48 | 98.8 |
| random_forest_tfidf | 83,190.0 | 94.30 | 159.93 | 172.7 |
| xgboost_tfidf | 7,999.0 | 71.73 | 174.93 | 6.6 |
| xgboost_tfidf | 23,994.0 | 82.21 | 167.28 | 18.0 |
| xgboost_tfidf | 47,995.0 | 92.89 | 160.46 | 23.5 |
| xgboost_tfidf | 83,190.0 | 101.92 | 156.29 | 46.3 |

- Random Forest: tuned TF-IDF minus tuned structured validation MAE was **-17.28 tokens**. Across identical parameter configurations, grouped CV MAE differences ranged from -11.19 to +4.45.
- Xgboost: tuned TF-IDF minus tuned structured validation MAE was **-22.48 tokens**. Across identical parameter configurations, grouped CV MAE differences ranged from -15.80 to -2.00.
- random_forest_tfidf: moving from 7,999 to 83,190 training rows changed validation MAE by **-17.57 tokens**.
- xgboost_tfidf: moving from 7,999 to 83,190 training rows changed validation MAE by **-18.65 tokens**.

[Learning curves](figures/optimization_learning_curves.png) ·
[MAE comparison](figures/optimization_mae_comparison.png) ·
[RMSE comparison](figures/optimization_rmse_comparison.png) ·
[Comparison CSV](optimization_comparison.csv) ·
[Learning curve CSV](optimization_learning_curves.csv)

## Fresh holdout

Screened **14,120** pinned official test rows. Excluded **0** invalid, **0** duplicate, and **13,985** prompt-connected rows. The remaining **135** rows formed **22** independent prompt groups. The original test sample accounted for 5,000 exact record IDs before prompt screening.

The pre-set minimum of 100 independent prompt groups was unmet. A new independent evaluation dataset is required. The development gains remain unconfirmed on an independent holdout.

## Remaining limits

Exact-text and ID grouping leaves possible semantic near-duplicates.
CASTILLO covers specific model versions, generation settings, and sanitized
benchmark outputs. These results leave live-provider behavior, unseen LLMs,
and Arabic prediction accuracy unvalidated.
