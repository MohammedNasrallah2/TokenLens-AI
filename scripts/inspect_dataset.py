"""Read the local CASTILLO Parquet and regenerate its inspection report."""

import pandas as pd
import pyarrow.parquet as pq

from download_dataset import OUTPUT, ROOT


REPORT = ROOT / "reports/dataset_report.md"


def count_table(series):
    counts = series.value_counts(dropna=False)
    rows = ["| Value | Records |", "| --- | ---: |"]
    for value, count in counts.items():
        label = "(missing)" if pd.isna(value) else str(value).replace("|", r"\|")
        rows.append(f"| {label} | {count:,} |")
    return "\n".join(rows)


def token_statistics(frame):
    lengths = {
        "Input tokens per record": frame["input_size"],
        "Mean output tokens per record": frame["output_mean"],
        "Output tokens per completion": frame["output_sizes"].explode().astype("Float64"),
    }
    rows = [
        "| Token count | N | Min | P25 | Median | Mean | P75 | P95 | Max | SD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, values in lengths.items():
        stats = values.describe(percentiles=[0.25, 0.5, 0.75, 0.95])
        summary = " | ".join(
            f"{stats[key]:,.2f}"
            for key in ("min", "25%", "50%", "mean", "75%", "95%", "max", "std")
        )
        rows.append(f"| {name} | {int(stats['count']):,} | {summary} |")
    return "\n".join(rows)


def main():
    table = pq.read_table(OUTPUT)
    frame = table.to_pandas()
    source = {key.decode(): value.decode() for key, value in table.schema.metadata.items()}
    missing = frame.isna().sum()
    schema_rows = "\n".join(
        f"| `{field.name}` | `{field.type}` | {missing[field.name]:,} |"
        for field in table.schema
    )
    # Compare list contents and their order when checking whole-record duplicates.
    comparable = frame.assign(output_sizes=frame["output_sizes"].map(
        lambda values: tuple(values) if values is not None else None
    ))
    duplicate_rows = comparable.duplicated().sum()
    duplicate_ids = frame["sample_id"].duplicated().sum()
    repeated_prompts = frame["prompt_id"].value_counts().gt(1).sum()
    undefined_categories = frame["category"].eq("undefined").sum()
    completion_counts = count_table(frame["output_sizes"].map(
        lambda values: len(values) if values is not None else None
    ))
    parameter_counts = "\n".join(
        f"- `{column}` has **{frame[column].nunique()}** observed distinct values."
        for column in ("temp", "top_k", "top_p")
    )

    report = f"""# CASTILLO dataset inspection

## Source and collection

[CASTILLO](https://huggingface.co/datasets/danfperam/castillo) was published by
Daniel Perez-Ramirez, Dejan Kostic, and Magnus Boman under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
It aggregates repeated completions for each prompt, model, and decoding setup.

The Hub publishes `original`, `sanitized`, and `degenerate` configurations.
The [viewer split inventory](https://datasets-server.huggingface.co/splits?dataset=danfperam%2Fcastillo)
lists `train`, `test`, `validate`, and the combined `full` for each. This sample
uses only `sanitized/train`, leaving the upstream holdouts available for future
evaluation. Sanitization was performed by the source authors, who removed
detected degenerate generations and recomputed the statistics.

The source contained **{int(source['source_rows']):,} training rows** at
[Parquet revision `{source['revision']}`](https://huggingface.co/datasets/danfperam/castillo/tree/{source['revision']}/sanitized/train).
A 32-row projected preview was used to verify fields before collection. The
collection script reserves one row per observed model × source dataset ×
category stratum, including missing categories. It allocates the remaining
sample proportionally to the remaining counts and samples without replacement
with seed **{source['seed']}**. The sample covers training strata, with slight
overrepresentation of rare groups. Parquet projection excludes the longest
and shortest response texts and output percentiles. Selected values are
retained as published.

## Shape, schema, and missing values

**{len(frame):,} records × {len(frame.columns)} columns** in
`{OUTPUT.relative_to(ROOT).as_posix()}`. Missing values below count null
cells. Arrow list types preserve the ordered output token counts.

| Column | Parquet/Arrow type | Missing |
| --- | --- | ---: |
{schema_rows}

## Duplicate records and prompt groups

- Exact duplicate rows beyond the first occurrence across the saved columns: **{duplicate_rows:,}**.
- Repeated `sample_id` values beyond the first occurrence: **{duplicate_ids:,}**.
- Distinct non-null `prompt_id` values: **{frame['prompt_id'].nunique():,}**, of which **{repeated_prompts:,}** appear more than once.

## Model coverage

The sample includes **{frame['model'].nunique()}** distinct models.

{count_table(frame['model'])}

## Task coverage

The `category` field contains **{frame['category'].nunique()}** observed
non-null labels. The literal source value `undefined` accounts for
**{undefined_categories:,} records ({undefined_categories / len(frame):.1%})**.
It is preserved verbatim and counted separately from nulls. Source datasets
provide additional context for task coverage.

{count_table(frame['category'])}

### Source datasets

{count_table(frame['dataset'])}

## Input and output token statistics

Per-record means weight every record equally. The per-completion summary
weights every retained completion equally.

{token_statistics(frame)}

### Retained completions per record

{completion_counts}

## Language coverage

The dataset card tags the collection as **English** and **code**. There is no
row-level language column, so per-language counts and multilingual coverage
cannot be verified from these records. The source dataset counts above show
benchmark coverage, including programming tasks.

## Recommended regression target

Use `output_mean` to estimate the expected output token count before a
generation request. It averages the retained completions for a prompt and
generation setup. An individual completion can differ substantially from that
mean. Records with fewer retained completions provide noisier labels.

## Leakage risks

- Exclude `output_sizes`, `output_std`, and `gen_time` from all prediction
  inputs. Reserve `output_mean` for the target. Response text and output
  percentiles would also leak post-generation information.
- Retain the original `prompt_id` for grouped train/test splitting across
  models and settings. Keep IDs out of the feature set. Check for shared
  prompts before evaluating against an upstream holdout.
- Only use `dataset` or `category` features if equivalent values can be
  assigned before a live request. Benchmark identifiers can encode shortcuts
  that disappear in production.

## Limitations for live LLM integration

- Token counts depend on the model tokenizer, chat template, and request
  construction. Providers may count system instructions, tool messages,
  reasoning tokens, and billable tokens differently.
- Model versions, decoding defaults, output limits, stop sequences, and
  provider-specific behavior can shift length distributions. Benchmark prompts
  may underrepresent live conversations, tool use, and languages beyond the
  dataset card's coverage.
- Sanitized output lengths omit detected degeneration. The sample may
  underrepresent long, repetitive, or capped generations seen in production.
  The dataset has no live pricing or billing information.
{parameter_counts}
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(f"Loaded {len(frame):,} rows × {len(frame.columns)} columns from {OUTPUT}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
