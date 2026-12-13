"""Evaluate the frozen Phase 05 pipelines on the official CASTILLO holdout."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.build_features import ASSIGNMENTS, CLEAN, FEATURE_TYPE
from scripts.download_dataset import COLUMNS, REPO, REVISION, SEED, save_sample, stratified_sample
from scripts.train_models import FIGURES, LABELS, MODELS, REPORTS
from src.features import BASE_FEATURES, FEATURE_COLUMNS, extract_features


RAW_TEST = ROOT / "data/raw/castillo_sanitized_test.parquet"
SOURCE = f"datasets/{REPO}@{REVISION}/sanitized/test/0000.parquet"
REPORT = REPORTS / "evaluation_report.md"
MAX_ROWS = 5_000
THRESHOLDS = (50, 100, 200)
SETTINGS = ("temp", "top_k", "top_p")
TARGET = "output_mean"
PLOT_NAMES = (
    "mae_comparison", "train_validation_test", "actual_vs_predicted",
    "residual_distribution", "error_by_llm", "error_by_output_length",
)


def frozen_selection():
    selection = json.loads((MODELS / "selected_model.json").read_text(encoding="utf-8"))
    metadata = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    previous = pd.read_csv(REPORTS / "model_comparison.csv")
    winner = previous.loc[previous["validation_mae"].idxmin()]
    if (
        selection["model"] != "random_forest"
        or not selection["frozen_before_test_acquisition"]
        or selection["selection_partition"] != "validation"
        or selection["selection_metric"] != "mae"
        or winner["model"] != selection["model"]
        or winner["model"] != metadata["provisional_best"]
        or not np.isclose(winner["validation_mae"], selection["validation_mae"])
    ):
        raise ValueError("The frozen selection does not match the Phase 05 validation winner.")
    artifact = MODELS / metadata["models"][selection["model"]]["artifact"]
    if artifact.name != selection["artifact"] or hashlib.sha256(artifact.read_bytes()).hexdigest() != selection["sha256"]:
        raise ValueError("The frozen model artifact has changed.")
    return selection, metadata, previous


def download_test():
    with HfFileSystem(token=False).open(SOURCE, "rb", cache_type="none") as remote:
        source = pq.ParquetFile(remote, pre_buffer=True).read(columns=COLUMNS).select(COLUMNS)
    count = min(MAX_ROWS, source.num_rows)
    return stratified_sample(source, count, SEED).replace_schema_metadata({
        "source": REPO, "revision": REVISION, "config": "sanitized", "split": "test",
        "source_rows": str(source.num_rows), "seed": str(SEED), "sample_rows": str(count),
    })


def load_test(verify_sampling):
    if not RAW_TEST.exists():
        save_sample(download_test(), RAW_TEST)
    table = pq.read_table(RAW_TEST)
    metadata = table.schema.metadata or {}
    expected = {
        b"source": REPO.encode(), b"config": b"sanitized", b"split": b"test",
        b"revision": REVISION.encode(), b"seed": str(SEED).encode(),
        b"sample_rows": str(table.num_rows).encode(),
    }
    if (table.column_names != COLUMNS or not 0 < table.num_rows <= MAX_ROWS
            or any(metadata.get(key) != value for key, value in expected.items())):
        raise ValueError("The saved test sample has unexpected schema or provenance.")
    if verify_sampling and not table.equals(download_test(), check_metadata=True):
        raise ValueError("Seeded sampling did not reproduce the saved test data.")
    return table.to_pandas(), int(metadata[b"source_rows"])


def exclude_seen(test, seen):
    by_id = test["prompt_id"].isin(seen["prompt_id"])
    by_text = test["prompt_text"].isin(seen["prompt_text"])
    overlap = {
        "id_only": int((by_id & ~by_text).sum()),
        "text_only": int((by_text & ~by_id).sum()),
        "both": int((by_id & by_text).sum()),
        "excluded": int((by_id | by_text).sum()),
    }
    retained = test.loc[~(by_id | by_text)].reset_index(drop=True)
    return retained, overlap


def prepare_features(frame, metadata):
    approved = {field.name: str(field.type) for field in FEATURE_TYPE}
    if metadata["feature_schema"] != approved:
        raise ValueError("The saved model feature schema differs from the Phase 04 contract.")
    values = frame[["prompt_text", *BASE_FEATURES]]
    if values.isna().any().any():
        raise ValueError("Test prompts or pre-generation metadata are missing.")
    unknown = set(values["model"]) - set(metadata["supported_models"])
    if unknown:
        raise ValueError(f"Test models absent from training: {sorted(unknown)}.")
    inputs = pd.DataFrame([extract_features(**row) for row in values.to_dict("records")])
    if (tuple(inputs.columns) != FEATURE_COLUMNS
            or not np.isfinite(inputs.drop(columns="model").to_numpy()).all()
            or any(pa.array(inputs[field.name]).type != field.type
                   for field in FEATURE_TYPE if field.name != "model")):
        raise ValueError("Test features do not match the fitted schema.")
    return inputs


def error_metrics(actual, predicted):
    signed = np.asarray(predicted) - np.asarray(actual)
    absolute = np.abs(signed)
    return {
        "mae": absolute.mean(), "rmse": np.sqrt(np.mean(signed ** 2)),
        "median_ae": np.median(absolute), "mean_signed_error": signed.mean(),
        **{f"within_{n}_pct": 100 * np.mean(absolute <= n) for n in THRESHOLDS},
    }


def analyze_errors(test, predicted):
    actual = test[TARGET]
    setting_label = test[list(SETTINGS)].apply(
        lambda row: f"temp={row.temp:g}, top_k={row.top_k:g}, top_p={row.top_p:g}", axis=1
    )
    groups = {
        "llm": test["model"],
        "input_length": pd.cut(test["input_size"], [-np.inf, 64, 128, 256, 512, np.inf],
                              labels=["≤64", "65–128", "129–256", "257–512", ">512"]),
        "output_length": pd.cut(actual, [-np.inf, 100, 250, 500, 1000, np.inf],
                               labels=["≤100", "(100, 250]", "(250, 500]", "(500, 1000]", ">1000"]),
        "decoding_settings": setting_label,
        "category": test["category"].fillna("(missing)"),
    }
    rows = []
    for dimension, labels in groups.items():
        for label, indices in labels.groupby(labels, observed=True, sort=True).groups.items():
            rows.append({
                "dimension": dimension, "group": str(label), "records": len(indices),
                "actual_mean": actual.iloc[indices].mean(),
                "predicted_mean": np.asarray(predicted)[indices].mean(),
                **error_metrics(actual.iloc[indices], np.asarray(predicted)[indices]),
            })
    return pd.DataFrame(rows)


def completion_analysis(test, predicted):
    expanded = test[["output_sizes"]].assign(prediction=predicted).explode("output_sizes")
    lengths = pd.to_numeric(expanded["output_sizes"], errors="raise")
    if (lengths.isna().any() or not np.isfinite(lengths.to_numpy(dtype=float)).all()
            or lengths.lt(0).any()):
        raise ValueError("Invalid retained completion counts in the evaluation sample.")
    ranges = lengths.groupby(level=0).agg(["max", "min"])
    return {
        "records": len(expanded),
        "median_completion_range": (ranges["max"] - ranges["min"]).median(),
        **error_metrics(lengths, expanded["prediction"]),
    }


def save_chart(fig, name):
    fig.savefig(FIGURES / f"evaluation_{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_charts(results, analysis, actual, predicted, selected):
    order = results.sort_values("mae")
    labels = order["model"].map(LABELS)
    colors = ["#6246a8" if model == selected else "#527eb6" for model in order["model"]]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    bars = ax.barh(labels, order["mae"], color=colors)
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.invert_yaxis()
    ax.set(xlim=(0, order["mae"].max() * 1.18), xlabel="MAE (tokens)",
           title="Official holdout · MAE by model")
    save_chart(fig, PLOT_NAMES[0])

    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    positions = np.arange(len(labels))
    for offset, (column, title, color) in enumerate((
        ("train_mae", "Train", "#9cb6d7"), ("validation_mae", "Validation", "#527eb6"),
        ("mae", "Test", "#6246a8"),
    )):
        ax.barh(positions + (offset - 1) * .24, order[column], height=.22, label=title, color=color)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xlabel="MAE (tokens)", title="Training, validation, and test MAE")
    ax.legend(frameon=False)
    save_chart(fig, PLOT_NAMES[1])

    fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained")
    limit = max(actual.max(), predicted.max()) * 1.05
    ax.scatter(actual, predicted, s=9, alpha=.21, color="#285db0", linewidths=0)
    ax.plot([0, limit], [0, limit], "--", color="#6246a8")
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
           xlabel="Actual mean tokens", ylabel="Predicted mean tokens",
           title="Random Forest · actual vs. predicted")
    save_chart(fig, PLOT_NAMES[2])

    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.hist(predicted - actual, bins=50, color="#527eb6", edgecolor="white", linewidth=.4)
    ax.axvline(0, linestyle="--", color="#6246a8")
    ax.set(xlabel="Prediction − actual (tokens)", ylabel="Records",
           title="Random Forest · holdout residuals")
    save_chart(fig, PLOT_NAMES[3])

    for dimension, title, name in (
        ("llm", "Signed error by LLM", PLOT_NAMES[4]),
        ("output_length", "Signed error by actual output length", PLOT_NAMES[5]),
    ):
        rows = analysis.loc[analysis["dimension"].eq(dimension)]
        if dimension == "llm":
            rows = rows.sort_values("mean_signed_error")
        names = rows["group"].str.split("--", n=1).str[-1] + rows["records"].map(lambda n: f" (n={n:,})")
        errors = rows["mean_signed_error"]
        fig, ax = plt.subplots(figsize=(9, 6 if dimension == "llm" else 4.2), layout="constrained")
        ax.barh(names, errors, color=np.where(errors < 0, "#285db0", "#7650a8"))
        ax.axvline(0, color="#243752", linewidth=.85)
        ax.set(xlabel="Mean signed error (tokens)", title=f"Random Forest · {title}")
        save_chart(fig, name)


def write_report(results, analysis, completion, selected, source_rows, raw_count, overlap, partition_overlap):
    chosen = results.set_index("model").loc[selected]
    lowest = results.loc[results["mae"].idxmin()]
    largest_gap = results.assign(gap=results["validation_mae"] - results["train_mae"]).nlargest(1, "gap").iloc[0]
    count = raw_count - overlap["excluded"]
    model_rows = "\n".join(
        f"| {LABELS[row.model]} | {row.mae:.2f} | {row.rmse:.2f} | {row.r2:.3f} | "
        f"{row.median_ae:.2f} | {row.mean_signed_error:+.2f} | {row.baseline_improvement_pct:+.2f}% | "
        f"{row.within_50_pct:.1f}% | {row.within_100_pct:.1f}% | {row.within_200_pct:.1f}% |"
        for row in results.itertuples()
    )
    group_sections = []
    for dimension, title in (
        ("llm", "LLM"), ("input_length", "Input token length"),
        ("output_length", "Actual mean output length"), ("decoding_settings", "Decoding settings"),
        ("category", "Task category"),
    ):
        rows = analysis.loc[analysis["dimension"].eq(dimension)]
        lines = [
            f"### {title}", "", "| Group | Records | Actual mean | Predicted mean | MAE | Signed error |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.extend(
            f"| {row.group} | {row.records:,} | {row.actual_mean:.1f} | {row.predicted_mean:.1f} | "
            f"{row.mae:.1f} | {row.mean_signed_error:+.1f} |" for row in rows.itertuples()
        )
        group_sections.append("\n".join(lines))
    group_tables = "\n\n".join(group_sections)
    output_groups = analysis.loc[analysis["dimension"].eq("output_length")]
    short, long = output_groups.iloc[0], output_groups.iloc[-1]
    llm_groups = analysis.loc[analysis["dimension"].eq("llm")].sort_values("mean_signed_error")
    llm_low, llm_high = llm_groups.iloc[0], llm_groups.iloc[-1]
    links = "\n".join(f"- [{name.replace('_', ' ').capitalize()}](figures/evaluation_{name}.png)"
                      for name in PLOT_NAMES)
    REPORT.write_text(f"""# TokenLens AI final holdout evaluation

## Frozen model and holdout

Random Forest was frozen by Phase 05 validation MAE before test acquisition.
The saved pipeline was checked against its recorded SHA-256 digest.
The lowest holdout MAE was **{lowest.mae:.2f}** from **{LABELS[lowest.model]}**.
Random Forest remains the selected pipeline.

The [CASTILLO sanitized test split](https://huggingface.co/datasets/danfperam/castillo)
contained **{source_rows:,}** source records at Parquet revision `{REVISION}`.
The unfiltered sample contains **{raw_count:,}** records, sampled without
replacement with seed **{SEED}** across model, source dataset, and category.
The raw Parquet preserves the 14 source fields from Phase 02. Sampling
uses the source strata and never uses observed token counts.

| Overlap with training or validation | Records excluded |
| --- | ---: |
| Prompt ID only | {overlap['id_only']:,} |
| Identical prompt text only | {overlap['text_only']:,} |
| Both | {overlap['both']:,} |
| Total | {overlap['excluded']:,} |

Matches by development partition were **{partition_overlap['train']:,} training**
and **{partition_overlap['validation']:,} validation**. Each partition count
uses either match rule. The exclusion total counts each test record once.

The final cohort contains **{count:,} records** with zero training or
validation overlap by prompt ID and exact prompt text. The screen detects exact
matches, so differently formatted or paraphrased prompts may remain similar.
All six existing fitted pipelines used the unchanged 17-field shared extractor.

## Test comparison

| Pipeline | MAE | RMSE | R² | Median AE | Signed error | MAE gain vs. dummy | ≤50 | ≤100 | ≤200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{model_rows}

Errors are in tokens. Signed error is prediction minus actual. Threshold
percentages use inclusive absolute error bounds. Baseline improvement is
relative to the dummy's test MAE. R² describes explained variation.

Random Forest's MAE was **{chosen.train_mae:.2f}** in training,
**{chosen.validation_mae:.2f}** in validation, and **{chosen.mae:.2f}**
on the official holdout. {LABELS[largest_gap.model]} had the largest earlier
train-to-validation gap at **{largest_gap.gap:.2f} tokens**. The gap indicates
that in-sample metrics are optimistic. The test reflects a separate prompt mix.

## Random Forest error analysis

Mean signed error was **{chosen.mean_signed_error:+.2f} tokens** overall.
The shortest actual-output bin ({short.group}, n={short.records:,}) had
signed error **{short.mean_signed_error:+.1f} tokens**. The longest bin
({long.group}, n={long.records:,}) had signed error **{long.mean_signed_error:+.1f} tokens**.
Across LLMs, mean signed error ranged from **{llm_low.mean_signed_error:+.1f}**
for `{llm_low.group}` (n={llm_low.records:,}) to **{llm_high.mean_signed_error:+.1f}**
for `{llm_high.group}` (n={llm_high.records:,}).
These bins condition on the observed outcome and describe where forecasts
miss. They are unavailable as inputs before generation. Other group
comparisons are descriptive and can reflect differences in prompt mix.

{group_tables}

## Individual completions

The primary target is `output_mean`, which weights each record once.
Repeating its forecast for each of the **{completion['records']:,} retained
completions** produces a completion-weighted MAE of **{completion['mae']:.2f}**,
RMSE of **{completion['rmse']:.2f}**, median absolute error of
**{completion['median_ae']:.2f}**, and mean signed error of
**{completion['mean_signed_error']:+.2f} tokens**. The completion-level
within-50, within-100, and within-200 shares are **{completion['within_50_pct']:.1f}%**,
**{completion['within_100_pct']:.1f}%**, and **{completion['within_200_pct']:.1f}%**.
The median within-record range from shortest to longest completion was
**{completion['median_completion_range']:.1f} tokens**.
Records with more retained completions carry more weight in this comparison.

## Integration assessment

Random Forest is suitable for **experimental integration as a labeled
expected-length estimate** for supported CASTILLO models. It beats the dummy
by **{chosen.baseline_improvement_pct:.2f}%** in test MAE and lands within 200
tokens for **{chosen.within_200_pct:.1f}%** of records. Long outputs can be
substantially underestimated. These results support displaying an estimate
in an experiment. They leave budget enforcement, per-request guarantees,
current live providers, unseen LLMs, and Arabic accuracy unvalidated.
Sanitized outcomes may underrepresent degenerate or capped live outputs.

## Artifacts

- [Test comparison CSV](test_model_comparison.csv)
- [Test predictions](test_predictions.parquet)
- [Per-group error analysis](model_error_analysis.csv)
{links}
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-sampling", action="store_true",
                        help="Independently replay the pinned download and compare to the saved sample.")
    args = parser.parse_args()
    selection, metadata, previous = frozen_selection()
    test, source_rows = load_test(args.verify_sampling)
    seen = pq.read_table(CLEAN, columns=["sample_id", "prompt_id", "prompt_text"]).to_pandas()
    assigned = pq.read_table(ASSIGNMENTS, columns=["sample_id", "prompt_id", "split"]).to_pandas()
    keys = ["sample_id", "prompt_id"]
    if not seen[keys].sort_values(keys, ignore_index=True).equals(
        assigned[keys].sort_values(keys, ignore_index=True)
    ):
        raise ValueError("The cleaned prompt identities do not match the development assignments.")
    retained, overlap = exclude_seen(test, seen)
    development = seen.merge(assigned, on=keys, validate="one_to_one")
    partition_overlap = {
        partition: exclude_seen(test, rows)[1]["excluded"]
        for partition, rows in development.groupby("split")
    }
    if (retained.empty or retained[["prompt_id", "sample_id"]].isna().any().any()
            or not retained["sample_id"].is_unique
            or any(set(retained[key]) & set(seen[key]) for key in ("prompt_id", "prompt_text"))):
        raise ValueError("Test overlap, invalid identifiers, or an empty evaluation cohort.")
    inputs = prepare_features(retained, metadata)
    actual = retained[TARGET].to_numpy()
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Invalid output_mean in the official holdout.")

    predictions = retained[["sample_id", "prompt_id", "model", "input_size", *SETTINGS, "category", TARGET]].copy()
    rows = []
    with threadpool_limits(limits=2):
        for name, details in metadata["models"].items():
            pipeline = joblib.load(MODELS / details["artifact"])
            predicted = pipeline.predict(inputs)
            if not np.isfinite(predicted).all() or (predicted < 0).any():
                raise ValueError(f"Invalid predictions from {name}.")
            predictions[name] = predicted
            rows.append({"model": name, **error_metrics(actual, predicted), "r2": r2_score(actual, predicted)})
    results = pd.DataFrame(rows).merge(
        previous[["model", "train_mae", "validation_mae"]], on="model", validate="one_to_one"
    )
    baseline = results.loc[results["model"].eq("dummy"), "mae"].item()
    results["baseline_improvement_pct"] = (baseline - results["mae"]) / baseline * 100
    selected = selection["model"]
    selected_predictions = predictions[selected].to_numpy()
    analysis = analyze_errors(retained, selected_predictions)
    completion = completion_analysis(retained, selected_predictions)

    FIGURES.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS / "test_model_comparison.csv", index=False)
    predictions.to_parquet(REPORTS / "test_predictions.parquet", index=False)
    analysis.to_csv(REPORTS / "model_error_analysis.csv", index=False)
    make_charts(results, analysis, actual, selected_predictions, selected)
    write_report(results, analysis, completion, selected, source_rows, len(test), overlap, partition_overlap)
    print(f"Evaluated {len(retained):,} of {len(test):,} sampled records. Overlap: {overlap}.")
    print(results.to_string(index=False))
    print(f"Frozen selection: {selected}. Wrote {REPORT}.")
    if args.verify_sampling:
        print("Independent seed-42 download and sampling matched the saved Parquet.")


if __name__ == "__main__":
    main()
