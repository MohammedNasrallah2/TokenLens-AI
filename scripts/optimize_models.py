"""Expand CASTILLO training, optimize on development data, and evaluate a fresh holdout."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, GroupKFold
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.build_features import CLEAN, KEYS, TARGET, load_partition
from scripts.download_dataset import REPO, REVISION, SEED, save_sample
from scripts.evaluate_models import RAW_TEST
from scripts.train_models import FIGURES, MODELS, REPORTS, load_features, metrics
from src.features import BASE_FEATURES, FEATURE_COLUMNS, extract_features
from src.model_pipeline import make_pipeline, prompt_groups


OPTIMIZED = MODELS / "optimized"
TRAIN_CACHE = ROOT / "data/raw/castillo_optimization_train.parquet"
FRESH_TEST = ROOT / "data/raw/castillo_optimization_fresh_test.parquet"
DEV_CSV = REPORTS / "optimization_comparison.csv"
HOLDOUT_CSV = REPORTS / "optimization_fresh_holdout.csv"
CURVE_CSV = REPORTS / "optimization_learning_curves.csv"
REPORT = REPORTS / "optimization_report.md"
FROZEN = OPTIMIZED / "metadata.json"
INITIAL_FREEZE = OPTIMIZED / "full_development_metadata.json"
PROJECTED = [*KEYS, "prompt_text", *BASE_FEATURES, TARGET]
IDENTITY = ["prompt_id", "prompt_text"]
WORKERS = 2
CV_ROWS = 12_000
VOCABULARY = 96
FOLDS = 3
MIN_HOLDOUT_GROUPS = 100
FAMILIES = ("random_forest", "xgboost")
MODES = ("structured", "tfidf")
SEARCH = {
    "random_forest": [
        dict(n_estimators=80, max_depth=12, min_samples_split=10, min_samples_leaf=4, max_features=.85),
        dict(n_estimators=100, max_depth=16, min_samples_split=2, min_samples_leaf=3, max_features=.80),
        dict(n_estimators=120, max_depth=20, min_samples_split=6, min_samples_leaf=2, max_features=.65),
        dict(n_estimators=140, max_depth=24, min_samples_split=4, min_samples_leaf=1, max_features=1.0),
    ],
    "xgboost": [
        dict(n_estimators=150, max_depth=5, learning_rate=.06, min_child_weight=8,
             subsample=.85, colsample_bytree=.85, reg_alpha=.1, reg_lambda=4),
        dict(n_estimators=180, max_depth=6, learning_rate=.04, min_child_weight=1,
             subsample=.85, colsample_bytree=.90, reg_alpha=0, reg_lambda=1),
        dict(n_estimators=210, max_depth=7, learning_rate=.05, min_child_weight=4,
             subsample=.9, colsample_bytree=.75, reg_alpha=.25, reg_lambda=6),
        dict(n_estimators=240, max_depth=8, learning_rate=.07, min_child_weight=2,
             subsample=.95, colsample_bytree=.95, reg_alpha=.5, reg_lambda=10),
    ],
}
LIGHTWEIGHT_ROWS = 20_000
LIGHTWEIGHT_GRID = [
    dict(n_estimators=150, max_depth=4, learning_rate=.06, min_child_weight=12,
         subsample=.85, colsample_bytree=.85, reg_alpha=.5, reg_lambda=12),
    dict(n_estimators=200, max_depth=5, learning_rate=.05, min_child_weight=8,
         subsample=.85, colsample_bytree=.80, reg_alpha=.5, reg_lambda=10),
    dict(n_estimators=220, max_depth=6, learning_rate=.04, min_child_weight=6,
         subsample=.90, colsample_bytree=.85, reg_alpha=1, reg_lambda=14),
    dict(n_estimators=180, max_depth=3, learning_rate=.08, min_child_weight=14,
         subsample=.90, colsample_bytree=.90, reg_alpha=.25, reg_lambda=8),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_split(split):
    source = f"datasets/{REPO}@{REVISION}/sanitized/{split}/0000.parquet"
    with HfFileSystem(token=False).open(source, "rb", cache_type="none") as remote:
        table = pq.ParquetFile(remote, pre_buffer=True).read(columns=PROJECTED).select(PROJECTED)
    return table.replace_schema_metadata({
        "source": REPO, "revision": REVISION, "config": "sanitized", "split": split,
    })


def training_source():
    if not TRAIN_CACHE.exists():
        save_sample(official_split("train"), TRAIN_CACHE)
    table = pq.read_table(TRAIN_CACHE)
    metadata = table.schema.metadata or {}
    if table.column_names != PROJECTED or metadata.get(b"split") != b"train" or metadata.get(b"revision") != REVISION.encode():
        raise ValueError("Unexpected expanded training schema or provenance.")
    return table.to_pandas()


def isolate(candidates, blocked):
    """Remove entire prompt components connected to a blocked identity."""
    combined = pd.concat([candidates[IDENTITY], blocked[IDENTITY]], ignore_index=True)
    groups = prompt_groups(combined["prompt_id"], combined["prompt_text"])
    candidate_groups = groups[:len(candidates)]
    keep = ~np.isin(candidate_groups, np.unique(groups[len(candidates):]))
    return candidates.loc[keep].reset_index(drop=True), candidate_groups[keep]


def valid_rows(source):
    usable = source[PROJECTED].notna().all(axis=1)
    usable &= np.isfinite(source[["input_size", "temp", "top_k", "top_p", TARGET]].to_numpy()).all(axis=1)
    usable &= source["input_size"].gt(0) & source[TARGET].ge(0)
    usable &= source["prompt_text"].str.strip().ne("")
    usable &= source[[*KEYS, "model"]].apply(lambda column: column.str.strip().ne("")).all(axis=1)
    rows = source.loc[usable].drop_duplicates().reset_index(drop=True)
    if not rows["sample_id"].is_unique:
        raise ValueError("Conflicting source records share a sample ID.")
    return rows, {"invalid": int((~usable).sum()), "duplicate": int(usable.sum() - len(rows))}


def grouped_subsets(groups, targets, *, hard_cap=False):
    values, sizes = np.unique(groups, return_counts=True)
    order = np.random.default_rng(SEED).permutation(len(values))
    cumulative = sizes[order].cumsum()
    for target in targets:
        cut = (
            np.searchsorted(cumulative, target, side="right")
            if hard_cap else np.abs(cumulative - target).argmin() + 1
        )
        yield np.flatnonzero(np.isin(groups, values[order[:cut]]))


def design_matrix(rows):
    prepared = [extract_features(**record) for record in rows[["prompt_text", *BASE_FEATURES]].to_dict("records")]
    frame = pd.DataFrame(prepared, columns=FEATURE_COLUMNS)
    frame["prompt_text"] = rows["prompt_text"].to_numpy()
    return frame


def optimization_pipeline(family, mode, parameters=None):
    if family == "random_forest":
        estimator = RandomForestRegressor(random_state=SEED, n_jobs=WORKERS)
    else:
        estimator = XGBRegressor(
            objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=WORKERS,
        )
    if parameters:
        estimator.set_params(**parameters)
    pipeline = make_pipeline(estimator)
    if mode == "tfidf":
        preprocess = pipeline.named_steps["preprocess"]
        preprocess.transformers = [
            *preprocess.transformers,
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2), max_features=VOCABULARY, min_df=5,
                sublinear_tf=True, dtype=np.float32,
            ), "prompt_text"),
        ]
        # The capped vocabulary keeps the dense matrix small and avoids the
        # sparse tree splitter's high cost on this mostly numeric design.
        preprocess.sparse_threshold = 0.0
    return pipeline


def fixed_validation():
    keys, original_features, target = load_features("validation")
    raw = load_partition("validation", ["prompt_text", *BASE_FEATURES])
    rows = keys.merge(raw, on=KEYS, validate="one_to_one")
    if len(rows) != len(keys):
        raise ValueError("Fixed validation records differ from the Phase 05 artifact.")
    inputs = design_matrix(rows)
    pd.testing.assert_frame_equal(inputs[list(FEATURE_COLUMNS)], original_features, check_dtype=False)
    return rows, inputs, target


def fit_timed(pipeline, inputs, target, validation, validation_y, name):
    started = perf_counter()
    pipeline.fit(inputs, target)
    fit_seconds = perf_counter() - started
    return {
        "model": name, "train_rows": len(inputs), "fit_seconds": fit_seconds,
        **metrics(target, pipeline.predict(inputs), "train"),
        **metrics(validation_y, pipeline.predict(validation), "validation"),
    }


def tune(family, mode, inputs, target, folds, configurations=None):
    pipeline = optimization_pipeline(family, mode)
    configurations = SEARCH[family] if configurations is None else configurations
    grid = [{f"regressor__{key}": [value] for key, value in params.items()}
            for params in configurations]
    search = GridSearchCV(
        pipeline, grid, scoring="neg_mean_absolute_error", cv=folds,
        n_jobs=1, refit=False, error_score="raise",
    )
    started = perf_counter()
    search.fit(inputs, target)
    seconds = perf_counter() - started
    best = {key.removeprefix("regressor__"): value for key, value in search.best_params_.items()}
    return best, float(-search.best_score_), seconds, [
        {"parameters": params, "mean_mae": float(-score), "fold_mae_sd": float(sd)}
        for params, score, sd in zip(
            configurations, search.cv_results_["mean_test_score"], search.cv_results_["std_test_score"],
            strict=True,
        )
    ]


def legacy_development():
    previous = pd.read_csv(REPORTS / "model_comparison.csv").set_index("model")
    rows = []
    for name in FAMILIES:
        values = previous.loc[name]
        rows.append({
            "model": f"original_{name}", "train_rows": 8001,
            **{key: values[key] for key in (
                "fit_seconds", "cv_seconds", "cv_mae", "train_mae", "train_rmse",
                "train_r2", "train_median_ae", "validation_mae", "validation_rmse",
                "validation_r2", "validation_median_ae",
            )},
        })
    return rows


def develop(source, source_seconds):
    if FROZEN.exists():
        raise FileExistsError("The development selection is frozen. Use --holdout to evaluate it.")
    started = perf_counter()
    validation_rows, validation, validation_y = fixed_validation()
    clean_source, exclusions = valid_rows(source)
    train, groups = isolate(clean_source, validation_rows)
    if len(train) < CV_ROWS:
        raise ValueError("Expanded training cohort is too small for the pre-set CV budget.")
    train_x = design_matrix(train)
    train_y = train[TARGET].to_numpy()
    cv_rows, = grouped_subsets(groups, [CV_ROWS])
    cv_x, cv_y, cv_groups = train_x.iloc[cv_rows], train_y[cv_rows], groups[cv_rows]
    splitter = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(cv_x, cv_y, cv_groups))
    for fit, score in folds:
        if np.intersect1d(cv_groups[fit], cv_groups[score]).size:
            raise ValueError("Prompt group is shared across CV partitions.")
    print(f"Expanded training: {len(train):,} rows, {len(np.unique(groups)):,} prompt groups. "
          f"Grouped CV: {len(cv_rows):,} rows.", flush=True)

    OPTIMIZED.mkdir(parents=True, exist_ok=True)
    results = legacy_development()
    details = {}
    with threadpool_limits(limits=WORKERS):
        for family in FAMILIES:
            for mode in MODES:
                name = f"{family}_{mode}"
                print(f"Tuning and fitting {name}...", flush=True)
                parameters, mae, seconds, search = tune(family, mode, cv_x, cv_y, folds)
                print(f"{name}: grouped CV complete in {seconds:.1f}s. Fitting all eligible rows.", flush=True)
                pipeline = optimization_pipeline(family, mode, parameters)
                row = fit_timed(pipeline, train_x, train_y, validation, validation_y, name)
                results.append({**row, "cv_mae": mae, "cv_seconds": seconds})
                path = OPTIMIZED / f"{name}.joblib"
                joblib.dump(pipeline, path, compress=3)
                np.testing.assert_array_equal(joblib.load(path).predict(validation), pipeline.predict(validation))
                transformer = pipeline.named_steps["preprocess"].named_transformers_
                details[name] = {
                    "parameters": parameters, "search": search, "feature_mode": mode, "family": family,
                    "artifact": path.name, "sha256": sha256(path), "vocabulary_size": (
                        len(transformer["tfidf"].vocabulary_) if mode == "tfidf" else 0
                    ),
                }
                print(f"{name}: validation MAE {row['validation_mae']:.2f}; "
                      f"fit {row['fit_seconds']:.1f}s, CV {seconds:.1f}s", flush=True)

        ranking = pd.DataFrame(results).set_index("model")
        finalists = [min((f"{family}_{mode}" for mode in MODES),
                         key=lambda name: ranking.loc[name, "validation_mae"]) for family in FAMILIES]
        selected = min(finalists, key=lambda name: ranking.loc[name, "validation_mae"])
        curve_rows = []
        for name in finalists:
            spec = details[name]
            for indices in grouped_subsets(groups, [8001, 24_000, 48_000]):
                print(f"Learning curve: {name} at {len(indices):,} rows...", flush=True)
                pipeline = optimization_pipeline(spec["family"], spec["feature_mode"], spec["parameters"])
                curve_rows.append(fit_timed(
                    pipeline, train_x.iloc[indices], train_y[indices], validation, validation_y, name,
                ))
            curve_rows.append({"model": name, **ranking.loc[name].to_dict()})

    ranking["validation_gap_mae"] = ranking["validation_mae"] - ranking["train_mae"]
    ranking.to_csv(DEV_CSV)
    pd.DataFrame(curve_rows).to_csv(CURVE_CSV, index=False)
    manifest = {
        "selection": selected, "selection_rule": "Lowest fixed development validation MAE among four optimized candidates",
        "frozen_before_fresh_holdout": True, "seed": SEED, "revision": REVISION,
        "source_rows": len(source), "source_load_seconds": source_seconds,
        "expanded_train_rows": len(train), "expanded_prompt_groups": len(np.unique(groups)),
        "validation_rows": len(validation), "cv_rows": len(cv_rows), "cv_groups": len(np.unique(cv_groups)),
        "cv_fold_score_rows": [len(score) for _, score in folds],
        "training_exclusions": {**exclusions, "validation_overlap": len(clean_source) - len(train)},
        "workers": WORKERS, "vocabulary_cap": VOCABULARY,
        "min_fresh_prompt_groups": MIN_HOLDOUT_GROUPS, "feature_columns": list(FEATURE_COLUMNS),
        "dependencies": json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))["dependencies"],
        "development_seconds": perf_counter() - started, "models": details,
    }
    FROZEN.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Frozen development winner: {selected}.", flush=True)
    return manifest


def group_bootstrap(actual, optimized, original, groups):
    """Bootstrap paired MAE differences with whole prompt components."""
    _, inverse = np.unique(groups, return_inverse=True)
    delta = np.abs(original - actual) - np.abs(optimized - actual)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(counts), size=(1_000, len(counts)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(value) for value in np.percentile(estimates, [2.5, 97.5])]


def lightweight_development():
    """Add one bounded regularization search without rerunning completed fits."""
    if FRESH_TEST.exists() or HOLDOUT_CSV.exists() or (OPTIMIZED / "holdout_status.json").exists():
        raise ValueError("Fresh holdout screening has already started.")
    manifest = json.loads(FROZEN.read_text(encoding="utf-8"))
    if "lightweight" in manifest:
        raise ValueError("The lightweight candidate is already complete.")
    started = perf_counter()
    validation_rows, validation, validation_y = fixed_validation()
    usable, _ = valid_rows(training_source())
    train, groups = isolate(usable, validation_rows)
    (indices,) = grouped_subsets(groups, [LIGHTWEIGHT_ROWS], hard_cap=True)
    subset = train.iloc[indices]
    subset_groups = groups[indices]
    inputs = design_matrix(subset)
    target = subset[TARGET].to_numpy()
    folds = list(GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(
        inputs, target, subset_groups
    ))
    for fit, score in folds:
        if np.intersect1d(subset_groups[fit], subset_groups[score]).size:
            raise ValueError("Prompt group is shared across lightweight CV folds.")
    name = "xgboost_tfidf_lightweight"
    print(f"Tuning {name} on {len(subset):,} rows, {len(LIGHTWEIGHT_GRID)} configurations, "
          f"{FOLDS} grouped folds.", flush=True)
    with threadpool_limits(limits=WORKERS):
        parameters, cv_mae, cv_seconds, search = tune(
            "xgboost", "tfidf", inputs, target, folds, LIGHTWEIGHT_GRID,
        )
        pipeline = optimization_pipeline("xgboost", "tfidf", parameters)
        row = fit_timed(pipeline, inputs, target, validation, validation_y, name)
        path = OPTIMIZED / f"{name}.joblib"
        joblib.dump(pipeline, path, compress=3)
        np.testing.assert_array_equal(joblib.load(path).predict(validation), pipeline.predict(validation))

    rankings = pd.read_csv(DEV_CSV, index_col="model", float_precision="round_trip")
    if name in rankings.index:
        raise ValueError("The lightweight result is already present.")
    rankings.loc[name] = {
        **row, "cv_mae": cv_mae, "cv_seconds": cv_seconds,
        "validation_gap_mae": row["validation_mae"] - row["train_mae"],
    }
    manifest["models"][name] = {
        "parameters": parameters, "search": search, "feature_mode": "tfidf", "family": "xgboost",
        "artifact": path.name, "sha256": sha256(path),
        "vocabulary_size": len(pipeline.named_steps["preprocess"].named_transformers_["tfidf"].vocabulary_),
    }
    manifest["selection"] = rankings.loc[list(manifest["models"]), "validation_mae"].idxmin()
    manifest["selection_rule"] = "Lowest fixed development validation MAE among five optimized candidates"
    manifest["lightweight"] = {
        "candidate": name, "train_rows": len(subset), "groups": len(np.unique(subset_groups)),
        "configurations": len(LIGHTWEIGHT_GRID), "folds": FOLDS, "wall_seconds": perf_counter() - started,
    }
    with INITIAL_FREEZE.open("xb") as archive:
        archive.write(FROZEN.read_bytes())
    rankings.to_csv(DEV_CSV)
    FROZEN.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{name}: validation MAE {row['validation_mae']:.2f}, "
          f"fit {row['fit_seconds']:.1f}s, CV {cv_seconds:.1f}s. "
          f"Frozen selection: {manifest['selection']}.", flush=True)
    return manifest


def evaluate_fresh(manifest):
    selected = manifest["selection"]
    spec = manifest["models"][selected]
    artifact = OPTIMIZED / spec["artifact"]
    if not manifest["frozen_before_fresh_holdout"] or sha256(artifact) != spec["sha256"]:
        raise ValueError("The frozen development pipeline must match the selection manifest.")
    pipeline = joblib.load(artifact)
    source = training_source()
    clean = pq.read_table(CLEAN, columns=IDENTITY).to_pandas()
    previous_test = pq.read_table(RAW_TEST, columns=["sample_id", *IDENTITY]).to_pandas()
    blocked = pd.concat([source[IDENTITY], clean, previous_test[IDENTITY]], ignore_index=True)

    if FRESH_TEST.exists():
        table = pq.read_table(FRESH_TEST)
        metadata = table.schema.metadata or {}
        if (table.column_names != PROJECTED or metadata.get(b"selection_sha256") != spec["sha256"].encode()
                or metadata.get(b"revision") != REVISION.encode()):
            raise ValueError("The cached fresh holdout has unexpected provenance.")
        holdout = table.to_pandas()
        _, groups = isolate(holdout, blocked)
        counts = json.loads(metadata[b"screening_counts"])
        if len(groups) != len(holdout):
            raise ValueError("The cached fresh holdout overlaps development or the earlier test sample.")
    else:
        official = official_split("test")
        raw = official.to_pandas()
        usable, rejected = valid_rows(raw)
        holdout, groups = isolate(usable, blocked)
        counts = {
            "official_test_rows": len(raw), **rejected, "quarantined_rows": len(usable) - len(holdout),
            "previous_sample_id_matches": int(usable["sample_id"].isin(previous_test["sample_id"]).sum()),
        }
        if len(np.unique(groups)) >= MIN_HOLDOUT_GROUPS:
            # Retain published Arrow types and record the screening provenance.
            keep = pq.read_table(TRAIN_CACHE, columns=["model"])["model"].unique().to_pylist()
            if not set(holdout["model"]).issubset(keep):
                raise ValueError("Fresh holdout includes a model absent from official training.")
            retained = official.filter(official["sample_id"].isin(holdout["sample_id"].tolist()))
            if retained.num_rows != len(holdout):
                raise ValueError("Unexpected number of eligible rows in the raw test projection.")
            save_sample(retained.replace_schema_metadata({
                **(official.schema.metadata or {}),
                b"selection_sha256": spec["sha256"].encode(),
                b"screening_counts": json.dumps(counts).encode(),
            }), FRESH_TEST)

    if set(holdout["sample_id"]) & set(previous_test["sample_id"]):
        raise ValueError("The fresh holdout contains previously sampled records.")
    counts.update({"eligible_rows": len(holdout), "prompt_groups": len(np.unique(groups))})
    if counts["prompt_groups"] < MIN_HOLDOUT_GROUPS:
        print(f"Only {counts['prompt_groups']} independent prompt groups remain. No fresh scores computed.", flush=True)
        return {"status": "insufficient", **counts}

    inputs = design_matrix(holdout)
    actual = holdout[TARGET].to_numpy()
    with threadpool_limits(limits=WORKERS):
        predictions = {
            f"original_{name}": joblib.load(MODELS / f"{name}.joblib").predict(
                inputs[list(FEATURE_COLUMNS)]
            )
            for name in FAMILIES
        }
        predictions[selected] = pipeline.predict(inputs)
    test_results = pd.DataFrame([
        {"model": name, "test_rows": len(holdout), **metrics(actual, predicted, "test")}
        for name, predicted in predictions.items()
    ])
    test_results.to_csv(HOLDOUT_CSV, index=False)
    return {
        "status": "evaluated", **counts,
        "mae_gain_95ci": {
            name: group_bootstrap(actual, predictions[selected], predicted, groups)
            for name, predicted in predictions.items() if name != selected
        },
    }


def plot_results(dev, curves, manifest, outcome):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained", sharey=True)
    for ax, (name, rows) in zip(axes, curves.groupby("model", sort=False), strict=True):
        ax.plot(rows["train_rows"], rows["train_mae"], marker="o", color="#678cb9", label="Training")
        ax.plot(rows["train_rows"], rows["validation_mae"], marker="o", color="#6246a8", label="Validation")
        family = manifest["models"][name]["family"]
        baseline = dev.loc[dev["model"].eq(f"original_{family}"), "validation_mae"].item()
        ax.axhline(baseline, color="#536074", linestyle="--", linewidth=1, label="Phase 05 validation")
        ax.set(title=name.replace("_", " ").title(), xlabel="Training records", ylabel="MAE (tokens)")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "optimization_learning_curves.png", dpi=180)
    plt.close(fig)

    for metric in ("mae", "rmse"):
        sets = [("Development validation", dev, f"validation_{metric}")]
        if outcome["status"] == "evaluated":
            sets.append(("Fresh official holdout", pd.read_csv(HOLDOUT_CSV), f"test_{metric}"))
        fig, axes = plt.subplots(
            1, len(sets), figsize=(7 * len(sets), 4.6), layout="constrained", squeeze=False,
        )
        for ax, (title, rows, column) in zip(axes[0], sets, strict=True):
            rows = rows.sort_values(column, ascending=False)
            labels = rows["model"].str.replace("_", " ", regex=False)
            colors = np.where(rows["model"].eq(manifest["selection"]), "#6246a8", "#678cb9")
            bars = ax.barh(labels, rows[column], color=colors)
            ax.bar_label(bars, fmt="%.1f", padding=3)
            ax.set(title=title, xlabel=f"{metric.upper()} (tokens)", xlim=(0, rows[column].max() * 1.18))
            ax.grid(axis="x", alpha=.18)
            ax.set_axisbelow(True)
        fig.savefig(FIGURES / f"optimization_{metric}_comparison.png", dpi=180)
        plt.close(fig)


def write_report(manifest, outcome):
    dev = pd.read_csv(DEV_CSV)
    curves = pd.read_csv(CURVE_CSV)
    selected = manifest["selection"]
    winner = dev.loc[dev["model"].eq(selected)].iloc[0]
    exclusions = manifest["training_exclusions"]
    old_test = pd.read_csv(REPORTS / "test_model_comparison.csv").set_index("model")
    rows = "\n".join(
        f"| {row.model} | {row.train_rows:,} | {row.train_mae:.2f} | {row.validation_mae:.2f} | "
        f"{row.validation_rmse:.2f} | {row.validation_r2:.4f} | {row.validation_median_ae:.2f} | "
        f"{row.validation_gap_mae:+.2f} | {row.cv_seconds:.1f} | {row.fit_seconds:.1f} |"
        for row in dev.itertuples()
    )
    curve_rows = "\n".join(
        f"| {row.model} | {row.train_rows:,} | {row.train_mae:.2f} | {row.validation_mae:.2f} | "
        f"{row.fit_seconds:.1f} |" for row in curves.itertuples()
    )
    effects = []
    for family in FAMILIES:
        plain, text = (dev.loc[dev["model"].eq(f"{family}_{mode}"), "validation_mae"].item() for mode in MODES)
        structured_search = manifest["models"][f"{family}_structured"]["search"]
        text_search = manifest["models"][f"{family}_tfidf"]["search"]
        matched = [right["mean_mae"] - left["mean_mae"]
                   for left, right in zip(structured_search, text_search, strict=True)]
        effects.append(
            f"- {family.replace('_', ' ').title()}: tuned TF-IDF minus tuned structured "
            f"validation MAE was **{text - plain:+.2f} tokens**. Across identical parameter "
            f"configurations, grouped CV MAE differences ranged from {min(matched):+.2f} to {max(matched):+.2f}."
        )
    for name, sizes in curves.groupby("model", sort=False):
        first, last = sizes.iloc[0], sizes.iloc[-1]
        effects.append(f"- {name}: moving from {first.train_rows:,.0f} to {last.train_rows:,.0f} training rows changed validation MAE by **{last.validation_mae - first.validation_mae:+.2f} tokens**.")
    effect_summary = "\n".join(effects)
    continuation = ""
    if "lightweight" in manifest:
        light = manifest["lightweight"]
        continuation = (
            f"\nThe lightweight continuation fit one regularized XGBoost TF-IDF candidate on "
            f"**{light['train_rows']:,} rows** in **{light['groups']:,} complete prompt groups**. "
            f"It screened {light['configurations']} configurations with {light['folds']} grouped folds "
            f"and took **{light['wall_seconds']:.1f} s** end to end. The completed full-data fits and "
            "learning curves were retained. Additional full-data Random Forest TF-IDF searches "
            "and new full-data fits were skipped. The original development manifest is archived "
            "alongside the final frozen selection.\n"
        )
    if outcome["status"] == "pending":
        holdout = "The development selection is frozen. No fresh official test data have been accessed by this run."
    else:
        screening = (
            f"Screened **{outcome['official_test_rows']:,}** pinned official test rows. "
            f"Excluded **{outcome['invalid']:,}** invalid, **{outcome['duplicate']:,}** duplicate, "
            f"and **{outcome['quarantined_rows']:,}** prompt-connected rows. "
            f"The remaining **{outcome['eligible_rows']:,}** rows formed "
            f"**{outcome['prompt_groups']:,}** independent prompt groups. "
            f"The original test sample accounted for {outcome['previous_sample_id_matches']:,} exact record IDs "
            "before prompt screening."
        )
        if outcome["status"] == "insufficient":
            holdout = (
                f"{screening}\n\nThe pre-set minimum of {MIN_HOLDOUT_GROUPS} independent "
                "prompt groups was unmet. A new independent evaluation dataset is required. "
                "The development gains remain unconfirmed on an independent holdout."
            )
        else:
            tested = pd.read_csv(HOLDOUT_CSV)
            test_rows = "\n".join(
                f"| {row.model} | {row.test_mae:.2f} | {row.test_rmse:.2f} | {row.test_r2:.4f} | {row.test_median_ae:.2f} |"
                for row in tested.itertuples()
            )
            picked = tested.loc[tested["model"].eq(selected)].iloc[0]
            comparisons = []
            for name, interval in outcome["mae_gain_95ci"].items():
                baseline = tested.loc[tested["model"].eq(name), "test_mae"].item()
                comparisons.append(
                    f"- Against {name}, the selected model's MAE gain was **{baseline - picked.test_mae:+.2f} tokens** "
                    f"(paired prompt-group bootstrap 95% interval **{interval[0]:+.2f} to {interval[1]:+.2f}**)."
                )
            forest_interval = outcome["mae_gain_95ci"]["original_random_forest"]
            if forest_interval[0] > 0:
                conclusion = "The fresh cohort supports lower MAE than the original selected Random Forest."
            elif forest_interval[1] < 0:
                conclusion = "The fresh cohort supports higher MAE than the original selected Random Forest."
            else:
                conclusion = "This fresh cohort does not resolve the MAE difference from the original selected Random Forest."
            holdout = f"""{screening}

| Model | Fresh MAE | Fresh RMSE | Fresh R² | Fresh median AE |
| --- | ---: | ---: | ---: | ---: |
{test_rows}

{chr(10).join(comparisons)}

{conclusion}

Intervals describe uncertainty on this remaining CASTILLO cohort. The
unused-record requirement can skew the holdout toward prompts represented by
fewer source rows. See [fresh holdout metrics](optimization_fresh_holdout.csv)."""

    REPORT.write_text(f"""# CASTILLO model optimization

**Frozen development selection:** `{selected}`, validation MAE
**{winner.validation_mae:.2f} tokens**. The selection was written before
opening the fresh holdout.

## Starting point

Phase 05 did not contain sample-size learning curves. Its training-to-validation
MAE gaps were **70.08 tokens** for Random Forest and **39.05 tokens** for
XGBoost. Earlier test MAEs were **{old_test.loc['random_forest', 'mae']:.2f}**
and **{old_test.loc['xgboost', 'mae']:.2f}**. Those test scores are historical
context. Earlier test prompt identities are used only to exclude them
from the fresh holdout.

## Method and cost

The [pinned CASTILLO sanitized training split](https://huggingface.co/datasets/danfperam/castillo)
contained {manifest['source_rows']:,} records. After removing
{exclusions['invalid']:,} invalid, {exclusions['duplicate']:,} duplicate, and
{exclusions['validation_overlap']:,} validation-connected records, the final
fits used all **{manifest['expanded_train_rows']:,} eligible rows**
across **{manifest['expanded_prompt_groups']:,} prompt groups**.
The unchanged **{manifest['validation_rows']:,}-row** Phase 05 development
validation cohort served as the common comparison set.

Three-fold grouped CV screened four configurations for each family and
feature mode using **{manifest['cv_rows']:,} rows** sampled by whole prompt
group with seed {SEED}. Fits and scoring folds kept transitive matches by
ID or identical prompt text together. TF-IDF adds up to {VOCABULARY} word
unigram/bigram columns. Vocabulary, IDF, and categorical encoding fit inside
each training fold or training-size subset. Decoding settings pass through
unchanged. The vocabulary cap keeps the dense training matrix bounded.
All pipelines share the Phase 05 nonnegative prediction rule.

Searches ran serially with up to {WORKERS} estimator workers.
Development took **{manifest['development_seconds']:.1f} s** excluding
source loading. Loading the source for the development run took
**{manifest['source_load_seconds']:.1f} s**. Timing is machine-dependent.
See the [frozen manifest](../models/optimized/metadata.json) for configurations,
CV variability, artifact hashes, and dependency versions.
{continuation}

## Before and after on development validation

| Model | Train rows | Train MAE | Val. MAE | Val. RMSE | Val. R² | Val. median AE | Val. − train MAE | CV s | Fit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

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
{curve_rows}

{effect_summary}

[Learning curves](figures/optimization_learning_curves.png) ·
[MAE comparison](figures/optimization_mae_comparison.png) ·
[RMSE comparison](figures/optimization_rmse_comparison.png) ·
[Comparison CSV](optimization_comparison.csv) ·
[Learning curve CSV](optimization_learning_curves.csv)

## Fresh holdout

{holdout}

## Remaining limits

Exact-text and ID grouping leaves possible semantic near-duplicates.
CASTILLO covers specific model versions, generation settings, and sanitized
benchmark outputs. These results leave live-provider behavior, unseen LLMs,
and Arabic prediction accuracy unvalidated.
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-train", action="store_true", help="Cache only the projected official training split.")
    mode.add_argument("--holdout", action="store_true", help="Screen and score a fresh holdout after development freeze.")
    mode.add_argument("--lightweight", action="store_true", help="Add one capped regularized candidate before holdout access.")
    args = parser.parse_args()
    if args.holdout:
        manifest = json.loads(FROZEN.read_text(encoding="utf-8"))
        started = perf_counter()
        outcome = evaluate_fresh(manifest)
        outcome["wall_seconds"] = perf_counter() - started
        (OPTIMIZED / "holdout_status.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    elif args.lightweight:
        manifest = lightweight_development()
        outcome = {"status": "pending"}
    else:
        started = perf_counter()
        source = training_source()
        elapsed = perf_counter() - started
        if args.prepare_train:
            print(f"Cached {len(source):,} projected training rows in {elapsed:.1f}s.")
            return
        manifest = develop(source, elapsed)
        outcome = {"status": "pending"}
    plot_results(pd.read_csv(DEV_CSV), pd.read_csv(CURVE_CSV), manifest, outcome)
    write_report(manifest, outcome)
    print(f"Wrote {REPORT}.")


if __name__ == "__main__":
    main()
