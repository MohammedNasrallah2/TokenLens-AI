"""Build feature Parquet files using the existing prompt-group partitions."""

from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.features import BASE_FEATURES, FEATURE_COLUMNS, extract_features


PROCESSED = ROOT / "data/processed"
CLEAN = PROCESSED / "castillo_clean.parquet"
ASSIGNMENTS = PROCESSED / "split_assignments.parquet"
KEYS = ["sample_id", "prompt_id"]
TARGET = "output_mean"
PARTITIONS = {"train": 8001, "validation": 1999}
FLOATS = {"temp", "top_p", "average_word_length", "digit_ratio", "punctuation_ratio"}
FEATURE_TYPE = pa.struct([
    pa.field(name, pa.string() if name == "model" else
             pa.float64() if name in FLOATS else pa.int64(), nullable=False)
    for name in FEATURE_COLUMNS
])


def load_partition(partition, columns):
    assigned = pq.read_table(ASSIGNMENTS, filters=[("split", "=", partition)]).to_pandas()
    if len(assigned) != PARTITIONS[partition] or not assigned["sample_id"].is_unique:
        raise ValueError(f"Unexpected assignment count or repeated sample IDs for {partition}.")
    rows = pq.read_table(
        CLEAN, columns=[*KEYS, *columns],
        filters=[("sample_id", "in", assigned["sample_id"].tolist())],
    ).to_pandas()
    joined = assigned[KEYS].merge(rows, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if len(rows) != len(assigned) or not joined.pop("_merge").eq("both").all():
        raise ValueError(f"Cleaned dataset and assignments disagree for {partition}.")
    return joined


def build_partition(partition):
    rows = load_partition(partition, ["prompt_text", *BASE_FEATURES, TARGET])
    inputs = rows[["prompt_text", *BASE_FEATURES]].to_dict("records")
    extracted = [extract_features(**record) for record in inputs]
    features = pa.array(extracted, type=FEATURE_TYPE)
    for field in FEATURE_TYPE:
        values = features.field(field.name)
        if values.null_count or (
            pa.types.is_floating(field.type) and not np.isfinite(values.to_numpy()).all()
        ):
            raise ValueError(f"Missing or nonfinite feature in {partition}: {field.name}")
    target = rows[TARGET].to_numpy()
    if not np.isfinite(target).all():
        raise ValueError(f"Nonfinite target in {partition}.")
    return pa.table({
        "sample_id": pa.array(rows["sample_id"], type=pa.string()),
        "prompt_id": pa.array(rows["prompt_id"], type=pa.string()),
        TARGET: pa.array(target, type=pa.float64()),
        "features": features,
    })


def main():
    tables = {partition: build_partition(partition) for partition in PARTITIONS}
    train, validation = tables["train"], tables["validation"]
    if train.schema != validation.schema:
        raise ValueError("Feature partition schemas differ.")
    for key in KEYS:
        if set(train[key].to_pylist()) & set(validation[key].to_pylist()):
            raise ValueError(f"Unexpected partition overlap in {key}.")
    for partition, table in tables.items():
        path = PROCESSED / f"{partition}_features.parquet"
        pq.write_table(table, path, compression="zstd")
        print(f"{partition}: {table.num_rows:,} records, {len(FEATURE_COLUMNS)} inputs -> {path}")


if __name__ == "__main__":
    main()
