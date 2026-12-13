"""Generate training-only CASTILLO figures and exploratory findings."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .build_features import ROOT, TARGET, load_partition
else:
    from build_features import ROOT, TARGET, load_partition


REPORT = ROOT / "reports/eda_report.md"
FIGURES = REPORT.parent / "figures"
SETTINGS = ("temp", "top_k", "top_p")
NUMERIC = ("input_size", TARGET, *SETTINGS)
LABELS = {
    "input_size": "Input tokens", TARGET: "Mean output tokens",
    "temp": "Temperature", "top_k": "Top-k", "top_p": "Top-p",
}
CHARTS = {
    "input_distribution": "Input token distribution",
    "output_distribution": "Mean output token distribution",
    "input_vs_output": "Input tokens vs. mean output tokens",
    "average_by_model": "Average output tokens by LLM",
    "boxplots_by_model": "Output token distribution by LLM",
    "generation_settings": "Generation settings and output length",
    "correlation_heatmap": "Pearson correlation heatmap",
    "category_distribution": "Task category distribution",
}
BLUE, VIOLET = "#285db0", "#7150ad"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def distribution(series, name, label, color):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    # Log-scaled bins show both the dense lower range and the long tail.
    bins = np.geomspace(series.min(), series.max(), 36)
    ax.hist(series, bins=bins, color=color, edgecolor="white", linewidth=0.45)
    ax.axvline(series.median(), color="#172b4c", linestyle="--",
               label=f"Median {series.median():,.1f}")
    ax.set(xscale="log", title=CHARTS[name], xlabel=f"{label} (log scale)", ylabel="Records")
    ax.legend(frameon=False)
    save(fig, name)


def model_charts(frame, means):
    names = [name.split("--", 1)[-1] for name in means.index]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    bars = ax.barh(names, means, color=BLUE)
    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=8)
    ax.set(xlim=(0, means.max() * 1.15), title=CHARTS["average_by_model"],
           xlabel="Mean of per-record output token means")
    save(fig, "average_by_model")

    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    samples = [frame.loc[frame["model"].eq(name), TARGET] for name in means.index]
    ax.boxplot(samples, orientation="horizontal", tick_labels=names, patch_artist=True,
               boxprops={"facecolor": "#d8dffc", "edgecolor": VIOLET},
               medianprops={"color": "#3e216e", "linewidth": 1.6},
               flierprops={"markersize": 2, "alpha": 0.35})
    ax.set(xscale="log", title=CHARTS["boxplots_by_model"],
           xlabel="Mean output tokens per record (log scale)")
    save(fig, "boxplots_by_model")


def setting_chart(summaries):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharex=True, layout="constrained")
    for ax, (column, stats) in zip(axes, summaries.items()):
        labels = [f"{value:g} (n={int(count):,})"
                  for value, count in stats["size"].items()]
        ax.barh(labels, stats["mean"], color=VIOLET)
        ax.set(title=LABELS[column], xlabel="Mean output tokens")
    fig.suptitle(CHARTS["generation_settings"])
    save(fig, "generation_settings")


def correlation_chart(corr):
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [LABELS[column] for column in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for row, values in enumerate(corr.to_numpy()):
        for column, value in enumerate(values):
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.62 else "#172b4c")
    ax.grid(False)
    ax.set_title(CHARTS["correlation_heatmap"])
    fig.colorbar(image, ax=ax, label="Pearson r")
    save(fig, "correlation_heatmap")


def write_report(frame, means, summaries, corr, categories):
    chart_links = "\n".join(f"- [{label}](figures/{name}.png)" for name, label in CHARTS.items())
    setting_rows = "\n".join(
        f"| {LABELS[column]} | {value:g} | {int(row['size']):,} | {row['mean']:,.1f} |"
        for column, stats in summaries.items() for value, row in stats.iterrows()
    )
    output = frame[TARGET]
    inputs = frame["input_size"]
    combinations = frame.groupby(list(SETTINGS))[TARGET].agg(["size", "mean"])
    combination_rows = "\n".join(
        f"| {temp:g} | {top_k:g} | {top_p:g} | {int(row['size']):,} | {row['mean']:,.1f} |"
        for (temp, top_k, top_p), row in combinations.iterrows()
    )
    REPORT.write_text(f"""# CASTILLO training-set EDA

Analysis uses the **{len(frame):,} rows** assigned to training in Phase 03.
The plotted outcome, `output_mean`, is the mean token count of retained
completions per record. Every record receives equal weight.

## Findings

- Input length has a median of **{inputs.median():,.0f} tokens**, a 95th
  percentile of **{inputs.quantile(.95):,.1f}**, and a maximum of
  **{inputs.max():,}**. Output means have a median of **{output.median():,.1f}**,
  a 95th percentile of **{output.quantile(.95):,.1f}**, and a maximum of
  **{output.max():,.1f}**. The longer upper tails motivate showing log-scaled
  distributions while retaining all records.
- Pearson correlation between input length and output mean is
  **{corr.loc['input_size', TARGET]:+.3f}**. The scatter plot shows variation
  in output length among prompts of comparable token counts.
- Across the {len(means)} models, the lowest average is **{means.iloc[0]:,.1f}**
  tokens for `{means.index[0]}` and the highest is **{means.iloc[-1]:,.1f}**
  for `{means.index[-1]}`. The model boxplots show overlap in their
  distributions and retain visible outliers.
- The data contain **{len(combinations)}** observed decoding combinations.
  The setting chart shows marginal means and sample counts for each value.
  Settings, models, and benchmark composition may be associated. These
  comparisons do not establish causal effects or isolate each setting.
- `undefined` accounts for **{categories.get('undefined', 0):,} rows
  ({categories.get('undefined', 0) / len(frame):.1%})**. The category chart
  includes it as published. A task-label feature is unsuitable for live use
  without a compatible source of categories before generation.

## Generation-setting summaries

| Setting | Value | Records | Mean output tokens |
| --- | ---: | ---: | ---: |
{setting_rows}

### Joint decoding settings

| Temperature | Top-k | Top-p | Records | Mean output tokens |
| ---: | ---: | ---: | ---: | ---: |
{combination_rows}

## Figures

{chart_links}

## Limitations and feature choices

This is a stratified sample of the sanitized CASTILLO training data, so model
and task summaries depend on the benchmark and sampling mix. Repeated prompts
and related model settings limit the interpretation of aggregate comparisons.
Pearson correlations describe linear association. The underlying data aggregate
several completions per record, and sanitization can reduce representation of
degenerate or capped generations. Current deployment behavior, unseen models,
and multilingual prediction accuracy require separate validation. See the
[CASTILLO paper](https://arxiv.org/abs/2505.16881).

The candidate inputs are pre-generation metadata and deterministic lexical
descriptors. Length, formatting, and instruction cues are hypotheses for
later evaluation. Validation rows were reserved from this analysis.
""", encoding="utf-8")


def main():
    frame = load_partition("train", [*NUMERIC, "model", "category"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 14,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e1e7ef", "axes.axisbelow": True,
        "text.color": "#172b4c", "axes.labelcolor": "#172b4c",
    })
    distribution(frame["input_size"], "input_distribution", LABELS["input_size"], BLUE)
    distribution(frame[TARGET], "output_distribution", LABELS[TARGET], VIOLET)

    fig, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
    ax.scatter(frame["input_size"], frame[TARGET], s=9, alpha=0.20, color=BLUE, linewidths=0)
    ax.set(xscale="log", yscale="log", title=CHARTS["input_vs_output"],
           xlabel="Input tokens (log scale)", ylabel="Mean output tokens (log scale)")
    save(fig, "input_vs_output")

    means = frame.groupby("model")[TARGET].mean().sort_values()
    model_charts(frame, means)
    summaries = {column: frame.groupby(column)[TARGET].agg(["size", "mean"])
                 for column in SETTINGS}
    setting_chart(summaries)
    corr = frame[list(NUMERIC)].corr()
    correlation_chart(corr)

    categories = frame["category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    bars = ax.barh(categories.index, categories, color=[
        "#75849c" if category == "undefined" else BLUE for category in categories.index
    ])
    ax.bar_label(bars, labels=[f"{count:,}" for count in categories], padding=4)
    ax.set(xlim=(0, categories.max() * 1.15), title=CHARTS["category_distribution"],
           xlabel="Training records")
    save(fig, "category_distribution")
    write_report(frame, means, summaries, corr, categories)
    print(f"Wrote {len(CHARTS)} charts from {len(frame):,} training rows and {REPORT}.")


if __name__ == "__main__":
    main()
