"""Measure the frozen Phase 06B predictor and exploratory interval coverage."""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.build_features import KEYS, load_partition
from scripts.evaluate_models import error_metrics
from scripts.optimize_models import FROZEN, SEED, fixed_validation, sha256
from src.model_pipeline import prompt_groups
from src.prediction_intervals import LEVELS, MIN_MODEL_GROUPS, TARGETS, apply_intervals, calibrate, residual_rows

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def frozen_model():
    metadata = json.loads(FROZEN.read_text(encoding="utf-8"))
    spec = metadata["models"]["xgboost_tfidf"]
    path = FROZEN.parent / spec["artifact"]
    if metadata["selection"] != "xgboost_tfidf" or sha256(path) != spec["sha256"]:
        raise ValueError("The frozen Phase 06B selection or model hash has changed.")
    return path, spec["sha256"]


def development_predictions():
    path, digest = frozen_model()
    keys, inputs, target = fixed_validation()
    records = load_partition("validation", ["output_sizes"])
    frame = keys.merge(records, on=KEYS, how="left", validate="one_to_one")
    frame["group"] = prompt_groups(frame["prompt_id"], frame["prompt_text"])
    for field in ("model", "input_size", "temp", "top_k", "top_p"):
        frame[field] = inputs[field]
    frame["output_mean"] = target
    with threadpool_limits(limits=2):
        frame["prediction"] = joblib.load(path).predict(inputs)
    reference = pd.read_csv(REPORTS / "optimization_comparison.csv").set_index("model")
    np.testing.assert_allclose(error_metrics(target, frame["prediction"])["mae"],
                               reference.loc["xgboost_tfidf", "validation_mae"])
    return frame, digest


def metric_table(frame, labels, label_name):
    rows = []
    for label, indices in labels.groupby(labels, observed=True).groups.items():
        part = frame.loc[indices]
        target = part["output_mean"]
        result = error_metrics(target, part["prediction"])
        result["r2"] = r2_score(target, part["prediction"]) if target.nunique() > 1 else np.nan
        rows.append({label_name: str(label), "records": len(part),
                     "prompt_groups": part["group"].nunique(), **result})
    return pd.DataFrame(rows)


def partition_intervals(frame):
    calibration_indices, assessment_indices = next(GroupShuffleSplit(
        n_splits=1, test_size=.5, random_state=SEED,
    ).split(frame, groups=frame["group"]))
    calibration, assessment = frame.iloc[calibration_indices], frame.iloc[assessment_indices]
    if any(set(calibration[column]) & set(assessment[column])
           for column in ("group", "prompt_id", "prompt_text")):
        raise ValueError("Prompt overlap in the interval split.")
    return calibration, assessment


def interval_summary(calibration, assessment):
    calibrations, results = {}, []
    for target in TARGETS:
        fitted = calibrate(residual_rows(calibration, target))
        calibrations[target] = fitted
        observations = residual_rows(assessment, target)
        for level in LEVELS:
            intervals = apply_intervals(observations, fitted, level)
            for scope, rows in [("overall", intervals), *intervals.groupby("model")]:
                results.append({
                    "target": target, "nominal_level": level, "scope": scope,
                    "observations": len(rows), "assessment_groups": rows["group"].nunique(),
                    "calibration_groups": fitted["models"].get(scope, fitted["pooled"])["groups"],
                    "coverage_pct": 100 * rows["covered"].mean(),
                    "all_in_group_coverage_pct": 100 * rows.groupby("group")["covered"].all().mean(),
                    "mean_width": rows["width"].mean(),
                    "pooled_fallback_observations": int(rows["pooled_fallback"].sum()),
                })
    return calibrations, pd.DataFrame(results)


def make_figures(llms, intervals):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    scores = llms.sort_values("mae", ascending=False)
    bars = ax.barh(scores["model"].str.split("--", n=1).str[-1], scores["mae"], color="#426caa")
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.set(title="Frozen model · development MAE by LLM", xlabel="MAE (tokens)",
           xlim=(0, scores["mae"].max() * 1.17))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "reliability_per_llm_mae.png", dpi=180)
    plt.close(fig)

    overall = intervals.loc[intervals["scope"].eq("overall")].reset_index(drop=True)
    labels = [
        f"{'Expected length' if row.target == 'output_mean' else 'Individual completion'} · {row.nominal_level:.0%}"
        for row in overall.itertuples()
    ]
    positions = np.arange(len(overall))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained",
                             gridspec_kw={"width_ratios": [1.3, 1]})
    bars = axes[0].barh(positions, overall["coverage_pct"], color="#426caa")
    axes[0].scatter(overall["nominal_level"] * 100, positions, marker="|", s=120,
                    color="#c95438", label="Nominal level")
    axes[0].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[0].set_yticks(positions, labels)
    axes[0].set(xlim=(0, 113), xlabel="Coverage (%)", title="Empirical coverage")
    axes[0].legend(frameon=False, loc="lower right")
    widths = axes[1].barh(positions, overall["mean_width"], color="#7152a4")
    axes[1].bar_label(widths, fmt="%.0f", padding=3)
    axes[1].set_yticks(positions, [])
    axes[1].set(xlim=(0, overall["mean_width"].max() * 1.18),
                xlabel="Tokens", title="Average interval width")
    fig.savefig(FIGURES / "reliability_interval_assessment.png", dpi=180)
    plt.close(fig)


def main():
    frame, digest = development_predictions()
    llms = metric_table(frame, frame["model"], "model").sort_values("mae")
    labels = {
        "Input token length": pd.cut(frame["input_size"], [-np.inf, 64, 128, 256, 512, np.inf]),
        "Actual mean output length": pd.cut(frame["output_mean"], [-np.inf, 100, 250, 500, 1000, np.inf]),
        "Decoding settings": frame[["temp", "top_k", "top_p"]].apply(
            lambda row: f"temp {row.temp:g}, top-k {row.top_k:g}, top-p {row.top_p:g}", axis=1
        ),
    }
    calibration, assessment = partition_intervals(frame)
    models, intervals = interval_summary(calibration, assessment)
    (REPORTS / "interval_calibration.json").write_text(
        json.dumps({"exploratory": True, "seed": SEED, "model_sha256": digest,
                    "targets": models}, indent=2) + "\n", encoding="utf-8",
    )
    llms.to_csv(REPORTS / "per_llm_metrics.csv", index=False)
    intervals.to_csv(REPORTS / "interval_evaluation.csv", index=False)
    make_figures(llms, intervals)

    llm_rows = "\n".join(
        f"| {r.model} | {r.records} | {r.prompt_groups} | {r.mae:.2f} | {r.rmse:.2f} | "
        f"{r.r2:.3f} | {r.median_ae:.2f} | {r.mean_signed_error:+.2f} | "
        f"{r.within_50_pct:.1f}% | {r.within_100_pct:.1f}% | {r.within_200_pct:.1f}% |"
        for r in llms.itertuples()
    )
    breakdowns, sliced = [], {}
    for label, values in labels.items():
        sliced[label] = metric_table(frame, values, "group")
        breakdowns.extend([
            f"### {label}", "", "| Group | Records | Prompt groups | MAE | Signed error |",
            "| --- | ---: | ---: | ---: | ---: |",
            *(f"| {r.group} | {r.records} | {r.prompt_groups} | {r.mae:.2f} | "
              f"{r.mean_signed_error:+.2f} |"
              for r in sliced[label].itertuples()), "",
        ])
    interval_rows = "\n".join(
        f"| {r.target} | {r.nominal_level:.0%} | {r.observations:,} | {r.coverage_pct:.1f}% | "
        f"{r.all_in_group_coverage_pct:.1f}% | {r.mean_width:.1f} | {r.pooled_fallback_observations:,} |"
        for r in intervals.loc[intervals["scope"].eq("overall")].itertuples()
    )
    candidates = ", ".join(llms["model"].head(3))
    output_bins = sliced["Actual mean output length"]
    worst_input = sliced["Input token length"].nlargest(1, "mae").iloc[0]
    worst_settings = sliced["Decoding settings"].nlargest(1, "mae").iloc[0]
    (REPORTS / "reliability_report.md").write_text(f"""# Phase 06D prediction reliability

## Frozen pipeline and per-LLM results

The unchanged Phase 06B XGBoost + TF-IDF pipeline reproduced **156.29 MAE**
on the existing **{len(frame):,}-row** development validation set. The run
verified the saved SHA-256 and performed no training.
Errors are in tokens. Signed error is prediction minus actual. Prompt
groups link transitive matches by prompt ID or exact prompt text. R² is
computed separately within each model.

| LLM | Records | Prompt groups | MAE | RMSE | R² | Median AE | Signed error | ≤50 | ≤100 | ≤200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{llm_rows}

**Candidates for a first independent trial:** {candidates}. These models
had the lowest development MAE. Their prompt and generation mixes can differ;
the ranking does not establish independently validated or causal differences.

## Error breakdowns

{chr(10).join(breakdowns)}
The smallest and largest actual-output bins had mean signed errors of
**{output_bins.iloc[0]['mean_signed_error']:+.2f}** and
**{output_bins.iloc[-1]['mean_signed_error']:+.2f} tokens**, respectively.
The highest input-bin MAE was **{worst_input.mae:.2f}** at {worst_input.group}
input tokens. The highest settings MAE was **{worst_settings.mae:.2f}**
for {worst_settings.group} across {worst_settings.records} records.

Actual output bins describe misses after generation. Settings are
observational combinations and their differences can reflect model and
prompt composition.

## Exploratory intervals

Seed {SEED} split complete prompt groups into **{len(calibration):,} calibration
records across {calibration['group'].nunique():,} groups** and
**{len(assessment):,} assessment records across {assessment['group'].nunique():,} groups**.
There was zero shared ID, text, or group. A group's score is its maximum
absolute residual. Radii use the one-based order statistic
ceil((group count + 1) × nominal coverage). Per-model calibration requires at
least {MIN_MODEL_GROUPS} groups, otherwise the pooled group-max radius applies.
Bounds center on the frozen prediction and clip the lower bound at zero.

Expected-length intervals use residuals against each published output mean.
Individual-response intervals use each retained output count separately and
take the maximum across completions and records in the calibration group.
These are empirical ranges for observed targets. The expected-length
interval is not a confidence interval for the latent generation mean.
Observation coverage weights records or completions equally. Group coverage
counts a group only when every observed target within it is covered.

| Target | Nominal | Assessment observations | Coverage | All-in-group coverage | Mean width (tokens) | Pooled observations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{interval_rows}

The development partition previously influenced model selection. These
intervals are exploratory and carry no coverage guarantee. Finite repeated
samples estimate the mean target, and CASTILLO sanitization can change the
completion-length distribution relative to live traffic. Coverage for future
requests and unsupported languages remains unverified.

## Independent evaluation

Use the offline collector to freeze new prompts, exact checkpoint and
tokenizer revisions, prompt-format contract, decoding settings, repeat count,
and metrics before any generation. It checks the cached full official
training projection, the project development data, and the existing test
sample for overlaps. Exact text and ID checks cannot detect all paraphrases.
The operator must verify prompt provenance, runtime/tokenizer compatibility,
and actual token counts before collecting authorized responses. This phase
collected no responses.

[Per-LLM metrics](per_llm_metrics.csv) · [Interval results](interval_evaluation.csv) ·
[Calibration radii](interval_calibration.json) ·
[Per-LLM chart](figures/reliability_per_llm_mae.png) ·
[Interval chart](figures/reliability_interval_assessment.png)
""", encoding="utf-8")
    print(llms.to_string(index=False))
    print(intervals.loc[intervals["scope"].eq("overall")].to_string(index=False))


if __name__ == "__main__":
    main()
