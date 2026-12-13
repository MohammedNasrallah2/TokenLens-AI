"""Validate the local CASTILLO sample and assign prompt groups to partitions."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from download_dataset import COLUMNS, OUTPUT as RAW, ROOT


PROCESSED = ROOT / "data/processed"
CLEAN = PROCESSED / "castillo_clean.parquet"
ASSIGNMENTS = PROCESSED / "split_assignments.parquet"
REPORT = ROOT / "reports/preprocessing_report.md"
SEED = 42
VALIDATION_FRACTION = 0.2
MEAN_TOLERANCE = 1e-8
FEATURES = ("prompt_text", "model", "input_size", "temp", "top_k", "top_p")
TARGET = "output_mean"
METADATA = ("sample_id", "prompt_id", "dataset", "category")
AUDIT = ("output_sizes", "output_std", "gen_time")
INTEGER_COLUMNS = ("input_size", "top_k")
FLOAT_COLUMNS = (TARGET, "output_std", "temp", "top_p", "gen_time")


def verify_schema(table):
    text_columns = set(COLUMNS) - set(INTEGER_COLUMNS + FLOAT_COLUMNS + ("output_sizes",))
    expected = {
        **dict.fromkeys(text_columns, pa.string()),
        **dict.fromkeys(INTEGER_COLUMNS, pa.int64()),
        **dict.fromkeys(FLOAT_COLUMNS, pa.float64()),
        "output_sizes": pa.list_(pa.int64()),
    }
    actual = {field.name: field.type for field in table.schema}
    if actual != expected or table.num_columns != len(expected):
        raise ValueError(f"Unexpected CASTILLO schema. Expected {expected}, received {actual}.")
    if (table.schema.metadata or {}).get(b"split") != b"train":
        raise ValueError("Expected provenance identifying the upstream training split.")


def audit_rows(table, frame):
    lengths = table["output_sizes"].to_pylist()
    # Tuple keys preserve response order while supporting exact duplicate checks.
    comparable = frame.assign(output_sizes=[None if row is None else tuple(row) for row in lengths])
    float_values = frame[list(FLOAT_COLUMNS)].to_numpy(dtype=float)
    null_mask = np.column_stack([
        pc.is_null(table[column]).to_numpy() for column in COLUMNS
    ]).any(axis=1)
    nan_mask = np.column_stack([
        pc.fill_null(pc.is_nan(table[column]), False).to_numpy()
        for column in FLOAT_COLUMNS
    ]).any(axis=1)
    nested_null = pd.Series([row is not None and None in row for row in lengths])
    invalid_sizes = pd.Series([
        row is not None and (
            not 1 <= len(row) <= 10 or any(value is not None and value < 0 for value in row)
        )
        for row in lengths
    ])
    recomputed = np.array([
        np.mean(row) if row and None not in row else np.nan for row in lengths
    ])
    mean_error = (frame[TARGET] - recomputed).abs()
    finite_comparison = np.isfinite(recomputed) & np.isfinite(frame[TARGET])
    flags = pd.DataFrame({
        "Top-level null": null_mask,
        "Null completion count": nested_null,
        "Numeric NaN": nan_mask,
        "Numeric infinity": np.isinf(float_values).any(axis=1),
        "Empty or whitespace-only prompt": frame["prompt_text"].str.strip().eq("").fillna(False),
        "Blank identifier, model or source label": frame[
            ["sample_id", "prompt_id", "model", "dataset", "category"]
        ].apply(lambda column: column.str.strip().eq("").fillna(False)).any(axis=1),
        "Nonpositive input token count": frame["input_size"].le(0),
        "Invalid completion counts or list length": invalid_sizes,
        "Negative output mean, deviation or duration": frame[
            [TARGET, "output_std", "gen_time"]
        ].lt(0).any(axis=1),
        "Invalid decoding settings": (
            frame["temp"].lt(0) | frame["top_k"].lt(1)
            | frame["top_p"].le(0) | frame["top_p"].gt(1)
        ),
        "Target mean mismatch": finite_comparison & mean_error.gt(MEAN_TOLERANCE),
        "Exact duplicate beyond first occurrence": comparable.duplicated(),
    }).fillna(False)
    return flags, mean_error[finite_comparison]


def split_prompts(frame):
    # Connected components keep together transitive matches across ID and text.
    parents = list(range(len(frame)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    by_id, by_text = {}, {}
    for index, (prompt_id, text) in enumerate(
        frame[["prompt_id", "prompt_text"]].itertuples(index=False, name=None)
    ):
        for seen, key in ((by_id, prompt_id), (by_text, text)):
            left, right = sorted((root(index), root(seen.setdefault(key, index))))
            parents[right] = left

    groups, sizes = np.unique([root(index) for index in range(len(frame))], return_counts=True)
    if len(groups) < 2:
        raise ValueError("At least two independent prompt groups are required.")
    order = np.random.default_rng(SEED).permutation(len(groups))
    candidate_sizes = sizes[order].cumsum()[:-1]
    cut = np.abs(candidate_sizes - len(frame) * VALIDATION_FRACTION).argmin() + 1
    validation_groups = set(groups[order[:cut]])
    return [
        "validation" if root(index) in validation_groups else "train"
        for index in range(len(frame))
    ], len(groups)


def write_report(raw, clean, flags, errors, split, overlaps, groups):
    counts = pd.crosstab(clean["category"], split)
    coverage = "\n".join(
        f"| {label} | {row['train']:,} | {row['validation']:,} |"
        for label, row in counts.iterrows()
    )
    checks = "\n".join(f"| {name} | {value:,} |" for name, value in flags.sum().items())
    REPORT.write_text(f"""# CASTILLO preprocessing report

## Input and validation

Input `{RAW.relative_to(ROOT).as_posix()}` contains **{len(raw):,} rows × {len(raw.columns)} columns**.
The cleaned dataset contains **{len(clean):,} rows × {len(clean.columns)} columns**.
All 14 field names and Arrow types match the expected schema for the projected
[CASTILLO dataset](https://huggingface.co/datasets/danfperam/castillo#-schema).

Checks require positive integer input counts, one to ten nonnegative integer
completion counts, and finite numeric values. For the captured decoding
settings, temperature is nonnegative, top-k is a positive integer, and top-p
is greater than zero and at most one. Output deviation and generation time
must be nonnegative. Checks preserve valid lengths at both ends of the range.

| Validation check | Flagged rows |
| --- | ---: |
{checks}

**{len(raw) - len(clean):,} records removed**. Counts above may overlap.
The maximum absolute difference between `output_mean` and the recomputed
mean was **{errors.max():.10g} tokens** across {len(errors):,} comparable rows.
The absolute tolerance is {MEAN_TOLERANCE:g} tokens.

## Coverage and split

The validation target was 20% of the retained rows. Seed **{SEED}** shuffles
the {groups:,} connected prompt groups. A prefix of that order gives the row
count closest to the target while keeping each group intact. Matching either
the original prompt ID or exact prompt text links records into a group.

| Partition | Records | Prompt IDs | Exact prompt texts | Models |
| --- | ---: | ---: | ---: | ---: |
{partition_row(clean, split, "train")}
{partition_row(clean, split, "validation")}

Cross-partition overlap is **{overlaps['prompt_id']} prompt IDs** and
**{overlaps['prompt_text']} exact prompt texts**. The official upstream test
split is reserved for final evaluation. The script reads only the Phase 02
training sample.

Model coverage is **{raw['model'].nunique()} original / {clean['model'].nunique()} retained**.
Category coverage is **{raw['category'].nunique()} original / {clean['category'].nunique()} retained**.
The literal `undefined` is retained as the unknown category.

| Category | Train | Validation |
| --- | ---: | ---: |
{coverage}

## Feature contract

- Future prediction inputs are {column_list(FEATURES)}.
- The regression target is `{TARGET}`.
- Audit and evaluation fields are {column_list(AUDIT)}.
- Metadata fields are {column_list(METADATA)}. Source dataset and category
  require equivalent pre-generation data before any future feature use.

`data/processed/castillo_clean.parquet` retains the validated source fields
for auditing. Its `tokenlens.feature_columns` metadata is the explicit
feature allowlist. Target and audit fields have separate roles in its schema
metadata. `data/processed/split_assignments.parquet` maps each `sample_id`
and `prompt_id` to a partition. Join on unique `sample_id`.
""", encoding="utf-8")


def column_list(columns):
    return ", ".join(f"`{column}`" for column in columns)


def partition_row(frame, split, name):
    part = frame.loc[split.eq(name)]
    return (
        f"| {name} | {len(part):,} | {part['prompt_id'].nunique():,} | "
        f"{part['prompt_text'].nunique():,} | {part['model'].nunique():,} |"
    )


def main():
    table = pq.read_table(RAW)
    verify_schema(table)
    raw = table.to_pandas()
    flags, errors = audit_rows(table, raw)
    keep = ~flags.any(axis=1)
    clean = raw.loc[keep].reset_index(drop=True)
    if clean["sample_id"].duplicated().any():
        raise ValueError("Conflicting records share a sample_id after exact deduplication.")
    partitions, groups = split_prompts(clean)
    split = pd.Series(partitions, name="split")
    overlaps = {
        field: len(set(clean.loc[split.eq("train"), field])
                   & set(clean.loc[split.eq("validation"), field]))
        for field in ("prompt_id", "prompt_text")
    }
    if any(overlaps.values()):
        raise ValueError(f"Prompt leakage found across partitions: {overlaps}.")

    metadata = dict(table.schema.metadata)
    metadata.update({
        "tokenlens.feature_columns": json.dumps(FEATURES),
        "tokenlens.target": TARGET,
        "tokenlens.audit_columns": json.dumps(AUDIT),
        "tokenlens.metadata_columns": json.dumps(METADATA),
    })
    cleaned_table = table.filter(pa.array(keep.to_numpy())).replace_schema_metadata(metadata)
    assignments = pa.table({
        "sample_id": cleaned_table["sample_id"],
        "prompt_id": cleaned_table["prompt_id"],
        "split": pa.array(partitions),
    }).replace_schema_metadata({"seed": str(SEED)})

    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(cleaned_table, CLEAN, compression="zstd")
    pq.write_table(assignments, ASSIGNMENTS, compression="zstd")
    write_report(raw, clean, flags, errors, split, overlaps, groups)
    print(f"Kept {len(clean):,} of {len(raw):,} records across {table.num_columns} columns.")
    print(f"Partitions: {split.value_counts().to_dict()}. Overlap: {overlaps}.")
    print(f"Wrote {CLEAN}, {ASSIGNMENTS}, and {REPORT}.")


if __name__ == "__main__":
    main()
