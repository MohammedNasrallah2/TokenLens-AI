"""Grouped development experiments for sparse text, CatBoost, and frozen MiniLM."""

import hashlib
import json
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
from catboost import CatBoostRegressor
from scipy import sparse
from scipy.optimize import linprog
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.optimize_models import (
    FROZEN, FOLDS, REPORTS, SEED, TARGET, WORKERS, design_matrix, fixed_validation,
    grouped_subsets, isolate, metrics, sha256, training_source, valid_rows,
)
from src.features import FEATURE_COLUMNS
from src.model_pipeline import make_pipeline
from src.semantic_features import EMBEDDING_COLUMNS, ENCODING_ID, MiniLMEncoder


MODELS = ROOT / "models/advanced"
CHECKPOINTS = ROOT / "data/processed/advanced_checkpoints"
REPORT = REPORTS / "advanced_optimization_report.md"
COMPARISON = REPORTS / "advanced_model_comparison.csv"
FIGURES = REPORTS / "figures"
PILOT_SIZE, EXPANDED_SIZE = 5_000, 20_000
ENCODING_BUDGET_SECONDS = 240
FULL_FIT_BUDGET_SECONDS = 150
BASELINE = "phase06b_xgboost_tfidf"
SPECS = {
    "ridge_unigrams": [{"alpha": value} for value in (2, 12, 45)],
    "ridge_word_bigrams": [{"alpha": value} for value in (2, 12, 45)],
    "ridge_char_ngrams": [{"alpha": value} for value in (2, 12, 45)],
    "catboost_structured": [
        {"depth": 4, "l2_leaf_reg": 8}, {"depth": 6, "l2_leaf_reg": 12},
        {"depth": 7, "l2_leaf_reg": 18},
    ],
    "xgboost_semantic": [
        {"max_depth": 3, "min_child_weight": 8, "reg_lambda": 8},
        {"max_depth": 5, "min_child_weight": 6, "reg_lambda": 12},
        {"max_depth": 6, "min_child_weight": 10, "reg_lambda": 18},
    ],
    "catboost_semantic": [
        {"depth": 4, "l2_leaf_reg": 10}, {"depth": 5, "l2_leaf_reg": 14},
        {"depth": 6, "l2_leaf_reg": 20},
    ],
}


def input_columns(name):
    if name.startswith("ridge"):
        return [*FEATURE_COLUMNS, "prompt_text"]
    if name.endswith("_semantic"):
        return [*FEATURE_COLUMNS, *EMBEDDING_COLUMNS]
    return list(FEATURE_COLUMNS)


def build_estimator(name, params, iterations=None):
    if name.startswith("ridge"):
        analyzer, ngrams = {
            "ridge_unigrams": ("word", (1, 1)),
            "ridge_word_bigrams": ("word", (1, 2)),
            "ridge_char_ngrams": ("char", (3, 5)),
        }[name]
        pipeline = make_pipeline(Ridge(solver="lsqr", **params), scale=True)
        prep = pipeline.named_steps["preprocess"]
        prep.transformers = [
            *prep.transformers,
            ("tfidf", TfidfVectorizer(
                analyzer=analyzer, ngram_range=ngrams, min_df=3,
                max_features=8_000 if analyzer == "word" else 12_000,
                sublinear_tf=True, dtype=np.float32,
            ), "prompt_text"),
        ]
        prep.sparse_threshold = 1.0
        return pipeline
    if name.startswith("catboost"):
        return CatBoostRegressor(
            iterations=iterations or 280, learning_rate=.075, loss_function="RMSE",
            eval_metric="MAE", random_seed=SEED, thread_count=WORKERS,
            cat_features=["model"], verbose=False, allow_writing_files=False,
            **params,
        )
    pipeline = make_pipeline(XGBRegressor(
        objective="reg:squarederror", tree_method="hist", n_estimators=180,
        learning_rate=.055, subsample=.85, colsample_bytree=.7, reg_alpha=.12,
        max_bin=48, random_state=SEED, n_jobs=WORKERS, **params,
    ))
    prep = pipeline.named_steps["preprocess"]
    prep.transformers = [*prep.transformers, ("semantic", "passthrough", list(EMBEDDING_COLUMNS))]
    return pipeline


def predict(estimator, name, frame):
    inputs = frame[input_columns(name)]
    if name.startswith("catboost"):
        inputs = inputs.astype({"model": "object"})
    result = np.asarray(estimator.predict(inputs), dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite model predictions.")
    return np.maximum(result, 0)


def fold_plan(groups):
    outer = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = []
    for fit, score in outer.split(groups, groups=groups):
        fitting, stopping = next(GroupShuffleSplit(
            n_splits=1, test_size=.15, random_state=SEED,
        ).split(fit, groups=groups[fit]))
        early_fit, early_stop = fit[fitting], fit[stopping]
        for left, right in ((fit, score), (early_fit, early_stop)):
            if np.intersect1d(groups[left], groups[right]).size:
                raise ValueError("Prompt leakage in an outer or early stopping split.")
        splits.append((fit, score, early_fit, early_stop))
    return splits


def grouped_predictions(name, params, data, target, splits):
    inputs = data[input_columns(name)]
    is_cat = name.startswith("catboost")
    if is_cat:
        inputs = inputs.astype({"model": "object"})
    predictions = np.full(len(target), np.nan)
    rounds = []
    for fit, score, early_fit, early_stop in splits:
        estimator = build_estimator(name, params)
        if is_cat:
            estimator.fit(inputs.iloc[early_fit], target[early_fit],
                          eval_set=(inputs.iloc[early_stop], target[early_stop]),
                          early_stopping_rounds=25, use_best_model=True)
            rounds.append(int(estimator.tree_count_))
        else:
            estimator.fit(inputs.iloc[fit], target[fit])
        predictions[score] = predict(estimator, name, data.iloc[score])
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete grouped out-of-fold predictions.")
    return predictions, int(np.median(rounds)) if rounds else None


def score_artifact(estimator, name, train, target, validation, validation_y):
    training_prediction = predict(estimator, name, train)
    start = perf_counter()
    validation_prediction = predict(estimator, name, validation)
    elapsed = (perf_counter() - start) * 1000
    return training_prediction, validation_prediction, {
        **metrics(target, training_prediction, "train"),
        **metrics(validation_y, validation_prediction, "validation"),
        "validation_predict_ms": elapsed,
    }


def experiment(name, stage, train, target, validation, validation_y, groups, configs, data_key):
    stem = f"{stage}_{name}"
    detail_path = MODELS / f"{stem}.json"
    artifact = MODELS / f"{stem}.joblib"
    prediction_path = CHECKPOINTS / f"{stem}.npz"
    if detail_path.exists():
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        if detail["data_key"] != data_key or detail["artifact_sha256"] != sha256(artifact):
            raise ValueError(f"Checkpoint identity mismatch for {stem}.")
        with np.load(prediction_path) as arrays:
            return detail, {key: arrays[key] for key in arrays.files}

    print(f"{stage}: {name}, {len(train):,} records, {len(configs)} configuration(s).", flush=True)
    config_reports = []
    best = None
    start = perf_counter()
    if stage != "full":
        splits = fold_plan(groups)
        for params in configs:
            oof, iterations = grouped_predictions(name, params, train, target, splits)
            mae = mean_absolute_error(target, oof)
            config_reports.append({"parameters": params, "oof_mae": mae, "iterations": iterations})
            if best is None or mae < best[0]:
                best = (mae, params, iterations, oof)
    else:
        params, iterations = configs[0]
        best = (None, params, iterations, np.array([]))
    cv_seconds = perf_counter() - start if stage != "full" else 0.0
    oof_mae, params, iterations, oof = best
    estimator = build_estimator(name, params, iterations)
    inputs = train[input_columns(name)]
    if name.startswith("catboost"):
        inputs = inputs.astype({"model": "object"})
    start = perf_counter()
    estimator.fit(inputs, target)
    fit_seconds = perf_counter() - start
    train_prediction, validation_prediction, scores = score_artifact(
        estimator, name, train, target, validation, validation_y,
    )
    arrays = {"oof": oof, "train": train_prediction, "validation": validation_prediction}
    joblib.dump(estimator, artifact, compress=3)
    np.testing.assert_allclose(predict(joblib.load(artifact), name, validation), validation_prediction)
    np.savez_compressed(prediction_path, **arrays)
    detail = {
        "stage": stage, "candidate": name, "train_rows": len(train), "groups": len(np.unique(groups)),
        "configuration_results": config_reports, "parameters": params, "iterations": iterations,
        "oof_mae": oof_mae, "cv_seconds": cv_seconds, "fit_seconds": fit_seconds,
        "artifact": artifact.name, "artifact_sha256": sha256(artifact), "data_key": data_key,
        **scores,
    }
    detail_path.write_text(json.dumps(detail, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{stem}: validation MAE {scores['validation_mae']:.2f}, "
          f"CV {cv_seconds:.1f}s, fit {fit_seconds:.1f}s.", flush=True)
    return detail, arrays


def ensemble_weights(predictions, target):
    """Minimize pooled OOF MAE on a nonnegative simplex by linear programming."""
    matrix = sparse.csr_matrix(predictions)
    rows, members = matrix.shape
    slack = -sparse.eye(rows, format="csr")
    inequalities = sparse.vstack([
        sparse.hstack([matrix, slack]), sparse.hstack([-matrix, slack]),
    ], format="csr")
    equality = sparse.csr_matrix(np.r_[np.ones(members), np.zeros(rows)][None, :])
    fit = linprog(
        np.r_[np.zeros(members), np.ones(rows) / rows], A_ub=inequalities,
        b_ub=np.r_[target, -target], A_eq=equality, b_eq=[1], bounds=(0, None), method="highs",
        options={"time_limit": 30},
    )
    if fit.success:
        weights = np.maximum(fit.x[:members], 0)
        return weights / weights.sum(), "OOF MAE optimization"
    # Score fallback mixes on the same OOF labels if the solve hits its time limit.
    choices = np.vstack([np.eye(members), np.full(members, 1 / members)])
    errors = np.abs(np.asarray(predictions) @ choices.T - np.asarray(target)[:, None]).mean(axis=0)
    return choices[errors.argmin()], f"best OOF fallback mix after solver status {fit.status}"


def add_embeddings(frame, encoder):
    start = perf_counter()
    vectors, counts = encoder.cached(frame["prompt_text"].tolist())
    result = pd.concat(
        [frame.reset_index(drop=True), pd.DataFrame(vectors, columns=EMBEDDING_COLUMNS)], axis=1,
    )
    return result, {**counts, "seconds": perf_counter() - start}


def benchmark(encoder, frame):
    path = CHECKPOINTS / "embedding_benchmark.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    unique = frame["prompt_text"].drop_duplicates().sample(n=64, random_state=SEED).tolist()
    unique.sort(key=len)
    encoder.encode(unique[:4])
    started = perf_counter()
    flags = []
    for first in range(0, len(unique), 16):
        _, truncated = encoder.encode(unique[first:first + 16])
        flags.extend(truncated)
    elapsed = perf_counter() - started
    result = {"prompts": len(unique), "seconds": elapsed,
              "prompts_per_second": len(unique) / elapsed, "truncated": sum(flags)}
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"MiniLM benchmark: {result['prompts_per_second']:.1f} unique prompts/s.", flush=True)
    return result


def baseline_result(validation, validation_y):
    manifest = json.loads(FROZEN.read_text(encoding="utf-8"))
    spec = manifest["models"]["xgboost_tfidf"]
    path = FROZEN.parent / spec["artifact"]
    if sha256(path) != spec["sha256"]:
        raise ValueError("The Phase 06B reference artifact hash has changed.")
    historical = pd.read_csv(REPORTS / "optimization_comparison.csv").set_index("model").loc["xgboost_tfidf"]
    estimator = joblib.load(path)
    estimator.predict(validation)
    started = perf_counter()
    predictions = estimator.predict(validation)
    latency = (perf_counter() - started) * 1000
    scores = metrics(validation_y, predictions, "validation")
    np.testing.assert_allclose(scores["validation_mae"], historical["validation_mae"])
    return {
        "stage": "reference", "candidate": BASELINE, "train_rows": int(historical["train_rows"]),
        "train_mae": historical["train_mae"], "fit_seconds": historical["fit_seconds"],
        "cv_seconds": historical["cv_seconds"], "validation_predict_ms": latency, **scores,
    }


def stage_key(source, validation_rows):
    ids = [*source["sample_id"], *validation_rows["sample_id"]]
    return hashlib.sha256((ENCODING_ID + "\n" + "\n".join(ids)).encode()).hexdigest()


def ensemble(expanded, actual, validation_y):
    names = list(expanded)
    oof = np.column_stack([expanded[name][1]["oof"] for name in names])
    start = perf_counter()
    weights, method = ensemble_weights(oof, actual)
    weight_seconds = perf_counter() - start
    train = np.column_stack([expanded[name][1]["train"] for name in names]) @ weights
    start = perf_counter()
    validation = np.column_stack([expanded[name][1]["validation"] for name in names]) @ weights
    latency = (perf_counter() - start) * 1000
    members = [expanded[name][0] for name in names]
    description = {
        "members": {member["artifact"]: float(weight) for member, weight in zip(members, weights, strict=True)},
        "method": method, "weight_fit_seconds": weight_seconds, "oof_mae": mean_absolute_error(actual, oof @ weights),
    }
    (MODELS / "ensemble.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return {
        "stage": "expanded", "candidate": "weighted_ensemble", "train_rows": len(actual),
        "oof_mae": description["oof_mae"], "fit_seconds": weight_seconds, "cv_seconds": 0.,
        "validation_predict_ms": latency + sum(member["validation_predict_ms"]
                                               for member, weight in zip(members, weights, strict=True) if weight > 0),
        **metrics(actual, train, "train"), **metrics(validation_y, validation, "validation"),
    }, description


def charts(comparison):
    for metric in ("mae", "rmse"):
        column = f"validation_{metric}"
        entries = comparison.sort_values(column, ascending=False)
        fig, ax = plt.subplots(figsize=(9, 7.3), layout="constrained")
        label = entries["stage"] + " · " + entries["candidate"].str.replace("_", " ", regex=False)
        colors = entries["stage"].map({"reference": "#52687e", "pilot": "#8daed2",
                                      "expanded": "#4d76b2", "full": "#6246a8"})
        bars = ax.barh(label, entries[column], color=colors)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set(xlim=(0, entries[column].max() * 1.17),
               title=f"Phase 06C · development validation {metric.upper()}",
               xlabel=f"{metric.upper()} (tokens)")
        fig.savefig(FIGURES / f"advanced_{metric}_comparison.png", dpi=180)
        plt.close(fig)


def write_report(comparison, summary):
    rows = "\n".join(
        f"| {row.stage} | {row.candidate} | {row.train_rows:,} | {row.train_mae:.2f} | "
        f"{row.validation_mae:.2f} | {row.validation_rmse:.2f} | {row.validation_r2:.4f} | "
        f"{row.validation_median_ae:.2f} | {row.validation_gap_mae:.2f} | "
        f"{row.fit_seconds:.2f} | {row.cv_seconds:.2f} | {row.validation_predict_ms:.1f} |"
        for row in comparison.itertuples()
    )
    bench = summary["benchmark"]
    encoding = "\n".join(
        f"- {stage}: {values['unique_prompts']:,} unique, {values['computed_prompts']:,} newly "
        f"encoded, {values['truncated_unique_prompts']:,} truncated, {values['seconds']:.1f} s."
        for stage, values in summary["embedding_runs"].items()
    )
    skipped = "\n".join(f"- {reason}" for reason in summary["skipped"])
    mix = summary["ensemble"]
    weights = "\n".join(f"- {name}: {weight:.4f}" for name, weight in mix["members"].items())
    selected, best = summary["selection"], summary["best_advanced"]
    REPORT.write_text(f"""# Phase 06C model optimization

**Development selection: {selected['stage']}/{selected['candidate']}**
at **{selected['mae']:.2f} validation MAE**. The best advanced candidate,
**{best['stage']}/{best['candidate']}**, scored **{best['mae']:.2f}**.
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

The {bench['prompts']}-prompt benchmark took **{bench['seconds']:.2f} s**
at **{bench['prompts_per_second']:.1f} prompts/s** and truncated
{bench['truncated']} prompts.

{encoding}

## Development comparison

| Stage | Candidate | Train rows | Train MAE | Val. MAE | Val. RMSE | Val. R² | Val. median AE | MAE gap | Fit s | CV s | Predict ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

MAE gap is validation minus in-sample training MAE. Training cohorts
differ across stages. Comparisons against the 83,190-row reference combine
model and data-size effects. Fit and CV times exclude embedding extraction.
Prediction times cover a warmed call for the 1,999 validation records and
exclude encoder work. Ensemble latency sums active members and combination
overhead. Ensemble fit time covers weight fitting only.

## Ensemble

Nonnegative weights summing to one were fit on shared grouped OOF rows
using {mix['method']}. Development validation labels did not enter the
weight fit. Reusing pilot configurations can make the OOF ranking optimistic.

{weights}

## Skipped work and limits

{skipped}

Repeated development validation can make observed gains optimistic.
This phase read no official test data. A new independent evaluation dataset
is required to establish generalization. Live performance, unseen LLM
support, and Arabic prediction accuracy remain unvalidated.

[Comparison CSV](advanced_model_comparison.csv) ·
[MAE chart](figures/advanced_mae_comparison.png) ·
[RMSE chart](figures/advanced_rmse_comparison.png) ·
[Model metadata](../models/advanced/metadata.json)
""", encoding="utf-8")


def main():
    start = perf_counter()
    MODELS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    validation_rows, validation, validation_y = fixed_validation()
    usable, _ = valid_rows(training_source())
    source, groups = isolate(usable, validation_rows)
    pilot_ix, expanded_ix = grouped_subsets(groups, [PILOT_SIZE, EXPANDED_SIZE], hard_cap=True)
    pilot_rows, expanded_rows = source.iloc[pilot_ix], source.iloc[expanded_ix]
    pilot = design_matrix(pilot_rows)
    pilot_y = pilot_rows[TARGET].to_numpy()
    encoder = MiniLMEncoder()
    bench = benchmark(encoder, pd.concat([pilot, validation], ignore_index=True))
    semantic_val, val_encoding = add_embeddings(validation, encoder)
    semantic_pilot, pilot_encoding = add_embeddings(pilot, encoder)
    embedding_runs = {"validation": val_encoding, "pilot": pilot_encoding}
    skipped = []

    with threadpool_limits(limits=WORKERS):
        baseline = baseline_result(validation, validation_y)
        results = [baseline]
        pilots = {}
        for name, configs in SPECS.items():
            use_embeddings = name.endswith("_semantic")
            detail, _ = experiment(
                name, "pilot", semantic_pilot if use_embeddings else pilot, pilot_y,
                semantic_val if use_embeddings else validation, validation_y, groups[pilot_ix],
                configs, stage_key(pilot_rows, validation_rows),
            )
            pilots[name] = detail
            results.append(detail)

        extra_prompts = len(set(expanded_rows["prompt_text"]) - set(pilot_rows["prompt_text"]))
        expansion_estimate = extra_prompts / bench["prompts_per_second"]
        ranked = sorted(pilots, key=lambda name: pilots[name]["validation_mae"])
        eligible = [name for name in ranked if (
            not name.endswith("_semantic") or expansion_estimate <= ENCODING_BUDGET_SECONDS
        )]
        promoted = eligible[:3]
        for name in ranked:
            if name not in promoted:
                reason = (f"projected embedding extraction {expansion_estimate:.0f} s exceeds the "
                          f"{ENCODING_BUDGET_SECONDS} s budget" if name not in eligible
                          else "outside the three highest-ranked eligible pilots")
                skipped.append(f"No expanded fit for {name}: {reason}.")

        expanded = design_matrix(expanded_rows)
        expanded_y = expanded_rows[TARGET].to_numpy()
        semantic_expanded = None
        if any(name.endswith("_semantic") for name in promoted):
            semantic_expanded, embedding_runs["expanded"] = add_embeddings(expanded, encoder)
        expanded_results = {}
        for name in promoted:
            use_embeddings = name.endswith("_semantic")
            result = experiment(
                name, "expanded", semantic_expanded if use_embeddings else expanded, expanded_y,
                semantic_val if use_embeddings else validation, validation_y, groups[expanded_ix],
                [pilots[name]["parameters"]], stage_key(expanded_rows, validation_rows),
            )
            expanded_results[name] = result
            results.append(result[0])
        ensemble_row, description = ensemble(expanded_results, expanded_y, validation_y)
        results.append(ensemble_row)

        strongest = min(expanded_results, key=lambda name: expanded_results[name][0]["validation_mae"])
        fit = expanded_results[strongest][0]
        full_estimate = fit["fit_seconds"] * len(source) / len(expanded)
        extra_full = len(set(source["prompt_text"]) - set(expanded_rows["prompt_text"]))
        full_encoding_estimate = extra_full / bench["prompts_per_second"]
        use_embeddings = strongest.endswith("_semantic")
        if (fit["validation_mae"] < pilots[strongest]["validation_mae"]
                and full_estimate <= FULL_FIT_BUDGET_SECONDS
                and (not use_embeddings or full_encoding_estimate <= ENCODING_BUDGET_SECONDS)):
            full = design_matrix(source)
            if use_embeddings:
                full, embedding_runs["full"] = add_embeddings(full, encoder)
            detail, _ = experiment(
                strongest, "full", full, source[TARGET].to_numpy(),
                semantic_val if use_embeddings else validation, validation_y, groups,
                [(fit["parameters"], fit["iterations"])], stage_key(source, validation_rows),
            )
            results.append(detail)
        else:
            skipped.append(
                f"No full-size refit for {strongest}. Projected fit {full_estimate:.0f} s, "
                f"projected encoding {full_encoding_estimate:.0f} s if semantic, "
                f"pilot MAE {pilots[strongest]['validation_mae']:.2f}, "
                f"expanded MAE {fit['validation_mae']:.2f}."
            )
        skipped.append("Full-size fits for the other candidates were outside the one-finalist budget.")

    columns = [
        "stage", "candidate", "train_rows", "train_mae", "validation_mae", "validation_rmse",
        "validation_r2", "validation_median_ae", "fit_seconds", "cv_seconds", "validation_predict_ms",
    ]
    comparison = pd.DataFrame(results)[columns]
    comparison["validation_gap_mae"] = comparison["validation_mae"] - comparison["train_mae"]
    comparison["mae_gain_vs_phase06b"] = baseline["validation_mae"] - comparison["validation_mae"]
    comparison.to_csv(COMPARISON, index=False)
    advanced = min(results[1:], key=lambda row: row["validation_mae"])
    selected = advanced if advanced["validation_mae"] < baseline["validation_mae"] else baseline
    summary = {
        "selection": {"candidate": selected["candidate"], "stage": selected["stage"],
                      "mae": selected["validation_mae"], "artifact": selected.get("artifact",
                       "ensemble.json" if selected is ensemble_row else "../optimized/xgboost_tfidf.joblib")},
        "best_advanced": {"candidate": advanced["candidate"], "stage": advanced["stage"],
                          "mae": advanced["validation_mae"]},
        "seed": SEED, "folds": FOLDS, "encoding_id": ENCODING_ID, "benchmark": bench,
        "embedding_runs": embedding_runs, "ensemble": description, "skipped": skipped,
        "experiment_seconds": perf_counter() - start,
        "dependencies": {name: version(name) for name in (
            "scikit-learn", "xgboost", "catboost", "onnxruntime", "tokenizers", "numpy", "scipy",
        )},
    }
    (MODELS / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    charts(comparison)
    write_report(comparison, summary)
    print(f"Development selection: {selected['stage']}/{selected['candidate']} "
          f"({selected['validation_mae']:.2f} MAE). Wrote {REPORT}.", flush=True)


if __name__ == "__main__":
    main()
