"""Train six token regressors and evaluate the fixed validation partition."""

import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.build_features import (
    ASSIGNMENTS, FEATURE_TYPE, KEYS, PARTITIONS, PROCESSED, TARGET, load_partition,
)
from src.features import BASE_FEATURES, FEATURE_COLUMNS, extract_features
from src.model_pipeline import SEED, make_pipeline, prompt_groups


MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WORKERS = 2
FOLDS = 3
REPEATS = 5
LABELS = {
    "dummy": "Dummy mean",
    "simple_linear": "Simple linear",
    "multiple_linear": "Multiple linear",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}


def model_specs():
    yield "dummy", make_pipeline(DummyRegressor(strategy="mean"), input_size_only=True), {}
    yield "simple_linear", make_pipeline(
        LinearRegression(), input_size_only=True, scale=True
    ), {}
    yield "multiple_linear", make_pipeline(LinearRegression(), scale=True), {}
    yield "decision_tree", make_pipeline(DecisionTreeRegressor(random_state=SEED)), {
        "max_depth": [5, 10], "min_samples_leaf": [5, 20],
    }
    yield "random_forest", make_pipeline(RandomForestRegressor(
        n_estimators=100, max_features=0.8, random_state=SEED, n_jobs=WORKERS,
    )), {"max_depth": [8, 16], "min_samples_leaf": [3, 12]}
    yield "xgboost", make_pipeline(XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_estimators=180,
        subsample=0.85, colsample_bytree=0.9, random_state=SEED, n_jobs=WORKERS,
    )), {"max_depth": [3, 6], "learning_rate": [0.04, 0.09]}


def load_features(partition):
    table = pq.read_table(PROCESSED / f"{partition}_features.parquet")
    if (table.column_names != [*KEYS, TARGET, "features"]
            or table.schema.field("features").type != FEATURE_TYPE
            or table.num_rows != PARTITIONS[partition]):
        raise ValueError(f"Unexpected feature schema or row count for {partition}.")
    keys = table.select(KEYS).to_pandas()
    if keys.isna().any().any() or not keys["sample_id"].is_unique:
        raise ValueError(f"Invalid identifiers in {partition}.")
    assigned = pq.read_table(
        ASSIGNMENTS, columns=KEYS, filters=[("split", "=", partition)]
    ).to_pandas()
    if not keys.sort_values(KEYS, ignore_index=True).equals(
        assigned.sort_values(KEYS, ignore_index=True)
    ):
        raise ValueError(f"Feature rows differ from saved assignments for {partition}.")
    inputs = table.select(["features"]).flatten().to_pandas()
    inputs.columns = inputs.columns.str.removeprefix("features.")
    target = table[TARGET].to_numpy()
    if (tuple(inputs.columns) != FEATURE_COLUMNS or inputs.isna().any().any()
            or not np.isfinite(inputs.drop(columns="model").to_numpy()).all()
            or not np.isfinite(target).all() or (target < 0).any()):
        raise ValueError(f"Invalid inputs or target in {partition}.")
    return keys, inputs, target


def training_folds(keys, inputs, target):
    source = load_partition("train", ["prompt_text", *BASE_FEATURES])
    rows = keys.merge(source, on=KEYS, how="left", validate="one_to_one")
    if rows["prompt_text"].isna().any():
        raise ValueError("A training feature row has no matching prompt.")
    groups = prompt_groups(rows["prompt_id"], rows["prompt_text"])
    cv = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(inputs, target, groups=groups))
    for fit, score in folds:
        for field in ("prompt_id", "prompt_text"):
            if set(rows.iloc[fit][field]) & set(rows.iloc[score][field]):
                raise ValueError(f"Cross-validation prompt leakage in {field}.")
    return folds, groups, rows


def metrics(actual, predicted, partition):
    return {
        f"{partition}_mae": mean_absolute_error(actual, predicted),
        f"{partition}_rmse": root_mean_squared_error(actual, predicted),
        f"{partition}_r2": r2_score(actual, predicted),
        f"{partition}_median_ae": median_absolute_error(actual, predicted),
    }


def fit_model(pipeline, grid, inputs, target, folds):
    details = {"selected_hyperparameters": {}, "cv_mae": None, "cv_seconds": 0.0}
    if grid:
        parameters = {f"regressor__{key}": values for key, values in grid.items()}
        search = GridSearchCV(
            pipeline, parameters, scoring="neg_mean_absolute_error", cv=folds,
            refit=False, n_jobs=1, error_score="raise",
        )
        start = perf_counter()
        search.fit(inputs, target)
        details["cv_seconds"] = perf_counter() - start
        details["cv_mae"] = -search.best_score_
        details["selected_hyperparameters"] = {
            key.removeprefix("regressor__"): value for key, value in search.best_params_.items()
        }
        pipeline.set_params(**search.best_params_)
    start = perf_counter()
    pipeline.fit(inputs, target)
    details["fit_seconds"] = perf_counter() - start
    return details


def timed_predict(pipeline, inputs):
    predicted = pipeline.predict(inputs)  # Warm up before timing.
    times = []
    for _ in range(REPEATS):
        start = perf_counter()
        pipeline.predict(inputs)
        times.append((perf_counter() - start) * 1_000)
    return predicted, float(np.median(times))


def save_chart(fig, name):
    fig.savefig(FIGURES / f"training_{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_charts(results, actual, predicted, best):
    order = results.sort_values("validation_mae")
    labels = order["model"].map(LABELS)
    colors = ["#5360ad" if name == best else "#7c9ccc" for name in order["model"]]
    for metric in ("mae", "rmse"):
        fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
        values = order[f"validation_{metric}"]
        bars = ax.barh(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.1f", padding=4)
        ax.invert_yaxis()
        ax.set(xlim=(0, values.max() * 1.18), xlabel=f"{metric.upper()} (tokens)",
               title=f"Validation {metric.upper()} by model")
        save_chart(fig, f"{metric}_comparison")

    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    limit = max(actual.max(), predicted.max()) * 1.04
    ax.scatter(actual, predicted, s=12, alpha=0.25, color="#285db0", linewidths=0)
    ax.plot([0, limit], [0, limit], "--", color="#7150ad", linewidth=1)
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
           xlabel="Actual mean output tokens", ylabel="Predicted mean output tokens",
           title=f"Validation actual vs. predicted · {LABELS[best]}")
    save_chart(fig, "actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    ax.hist(predicted - actual, bins=45, color="#285db0", edgecolor="white", linewidth=0.4)
    ax.axvline(0, linestyle="--", color="#7150ad")
    ax.set(xlabel="Predicted − actual (tokens)", ylabel="Records",
           title=f"Validation residuals · {LABELS[best]}")
    save_chart(fig, "residual_distribution")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    positions = np.arange(len(labels))
    ax.barh(positions - 0.18, order["train_mae"], height=0.35, label="Train", color="#7c9ccc")
    ax.barh(positions + 0.18, order["validation_mae"], height=0.35,
            label="Validation", color="#5360ad")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xlabel="MAE (tokens)", title="Training and validation MAE")
    ax.legend(frameon=False)
    save_chart(fig, "train_vs_validation")


def write_report(results, manifest, best, residuals):
    validation_rows = "\n".join(
        f"| {LABELS[row.model]} | {row.validation_mae:.2f} | {row.validation_rmse:.2f} | "
        f"{row.validation_r2:.3f} | {row.validation_median_ae:.2f} | "
        f"{row.mae_improvement_pct:+.2f}% | {row.fit_seconds:.3f} | {row.cv_seconds:.2f} | "
        f"{row.validation_predict_ms:.3f} |"
        for row in results.itertuples()
    )
    training_rows = "\n".join(
        f"| {LABELS[row.model]} | {row.train_mae:.2f} | {row.train_rmse:.2f} | "
        f"{row.train_r2:.3f} | {row.train_median_ae:.2f} | "
        f"{row.validation_mae - row.train_mae:+.2f} |"
        for row in results.itertuples()
    )
    tuning_rows = "\n".join(
        f"| {LABELS[model]} | {details['cv_mae']:.2f} | "
        f"`{json.dumps(details['selected_hyperparameters'], sort_keys=True)}` |"
        for model, details in manifest["models"].items() if details["cv_mae"] is not None
    )
    gap = (results["validation_mae"] - results["train_mae"]).idxmax()
    worst_gap = results.loc[gap]
    ranked = results.sort_values("validation_mae")
    runner_up = ranked.iloc[1]
    mae_margin = runner_up.validation_mae - ranked.iloc[0].validation_mae
    best_rmse = results.loc[results["validation_rmse"].idxmin()]
    (REPORTS / "training_report.md").write_text(f"""# TokenLens AI model training

**Provisional selection:** {LABELS[best]}, ranked by validation MAE.
The official upstream test split remains reserved for final evaluation.

## Validation comparison

| Model | MAE | RMSE | R² | Median AE | MAE gain vs. dummy | Fit (s) | CV (s) | Predict (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{validation_rows}

Error metrics are in tokens. MAE gain is relative to the training-mean
dummy. The MAE lead over {LABELS[runner_up.model]} is **{mae_margin:.2f} tokens**.
{LABELS[best_rmse.model]} recorded the lowest RMSE at
**{best_rmse.validation_rmse:.2f} tokens**. Fit time is the final fit on all
train rows and excludes CV.
Prediction time is the median of {REPEATS} warmed calls for all
{PARTITIONS['validation']:,} validation rows, including fitted preprocessing
and clipping. Timings depend on local hardware and current workload.

## Training comparison

| Model | MAE | RMSE | R² | Median AE | Validation − train MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
{training_rows}

{LABELS[worst_gap.model]} had the largest validation-minus-training MAE gap
at **{worst_gap.validation_mae - worst_gap.train_mae:.2f} tokens**. Training
metrics are in-sample. The selected model's mean validation residual
(prediction minus actual) was **{residuals.mean():+.2f} tokens**.

## Training protocol

The existing **{PARTITIONS['train']:,} training** and
**{PARTITIONS['validation']:,} validation** rows supplied the target
`output_mean`. The five approved base inputs and twelve deterministic
prompt descriptors came from the nested feature struct. The dummy uses
the training mean. Simple linear uses only `input_size`. The other four
models use all 17 approved inputs. Model names are one-hot encoded for
full-feature models. Numeric length and prompt descriptors are standardized
for linear regression. Recorded decoding settings pass through unchanged.

Each tree-based model tried four combinations with {FOLDS}-fold grouped CV
on **{manifest['training_prompt_groups']:,}** training prompt groups.
Groups join records transitively by original prompt ID or identical prompt
text. Every fold was checked for both kinds of overlap. Pipelines fit
learned preprocessing inside each fold and during the final training
fit. The splitter and stochastic regressors use seed {SEED}.

| Tuned model | Mean grouped CV MAE | Selected hyperparameters |
| --- | ---: | --- |
{tuning_rows}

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
""", encoding="utf-8")


def main():
    train_keys, train_x, train_y = load_features("train")
    validation_keys, validation_x, validation_y = load_features("validation")
    for key in KEYS:
        if set(train_keys[key]) & set(validation_keys[key]):
            raise ValueError(f"Overlapping {key} between train and validation.")
    folds, groups, source = training_folds(train_keys, train_x, train_y)
    supported = sorted(train_x["model"].unique())
    smoke = source.iloc[0]
    live_x = pd.DataFrame([extract_features(
        "Briefly explain why the sky appears blue in 2 sentences.",
        **{name: smoke[name] for name in BASE_FEATURES},
    )])
    versions = {name: version(name) for name in (
        "scikit-learn", "xgboost", "joblib", "numpy", "pandas", "scipy",
        "pyarrow", "matplotlib", "threadpoolctl",
    )}
    manifest = {
        "seed": SEED, "target": TARGET, "python": platform.python_version(),
        "dependencies": versions, "partition_sizes": PARTITIONS,
        "training_prompt_groups": len(np.unique(groups)),
        "cv_fold_validation_rows": [len(score) for _, score in folds],
        "supported_models": supported,
        "feature_schema": {field.name: str(field.type) for field in FEATURE_TYPE},
        "prediction_rule": "Reject nonfinite predictions, clip below zero, retain fractional counts.",
        "models": {},
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    comparisons = []
    predictions = validation_keys.assign(output_mean=validation_y)
    with threadpool_limits(limits=WORKERS):
        for name, pipeline, grid in model_specs():
            print(f"Training {LABELS[name]}...", flush=True)
            details = fit_model(pipeline, grid, train_x, train_y, folds)
            train_prediction, train_ms = timed_predict(pipeline, train_x)
            validation_prediction, validation_ms = timed_predict(pipeline, validation_x)
            artifact = f"{name}.joblib"
            joblib.dump(pipeline, MODELS / artifact, compress=3)
            saved = joblib.load(MODELS / artifact)
            np.testing.assert_array_equal(saved.predict(validation_x), validation_prediction)
            saved.predict(live_x)  # New prompt via the shared extractor; interface smoke test only.
            parameters = pipeline.named_steps["regressor"].get_params(deep=False)
            manifest["models"][name] = {
                "artifact": artifact,
                "input_columns": ["input_size"] if name in ("dummy", "simple_linear") else FEATURE_COLUMNS,
                "parameter_grid": grid,
                "regressor_parameters": {
                    key: "NaN" if isinstance(value, float) and np.isnan(value) else value
                    for key, value in parameters.items()
                },
                **details,
            }
            comparisons.append({
                "model": name, **metrics(train_y, train_prediction, "train"),
                **metrics(validation_y, validation_prediction, "validation"),
                "fit_seconds": details["fit_seconds"], "cv_seconds": details["cv_seconds"],
                "cv_mae": details["cv_mae"], "train_predict_ms": train_ms,
                "validation_predict_ms": validation_ms,
            })
            predictions[name] = validation_prediction

    results = pd.DataFrame(comparisons)
    baseline = results.loc[results["model"].eq("dummy"), "validation_mae"].item()
    results["mae_improvement_pct"] = 100 * (baseline - results["validation_mae"]) / baseline
    baseline_rmse = results.loc[results["model"].eq("dummy"), "validation_rmse"].item()
    results["rmse_improvement_pct"] = 100 * (
        baseline_rmse - results["validation_rmse"]
    ) / baseline_rmse
    best = results.loc[results["validation_mae"].idxmin(), "model"]
    manifest["provisional_best"] = best
    (MODELS / "metadata.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    results.to_csv(REPORTS / "model_comparison.csv", index=False)
    predictions.to_parquet(REPORTS / "validation_predictions.parquet", index=False)
    make_charts(results, validation_y, predictions[best], best)
    write_report(results, manifest, best, predictions[best] - validation_y)
    print(results.to_string(index=False))
    print(f"Provisional best by validation MAE: {LABELS[best]}.")


if __name__ == "__main__":
    main()
