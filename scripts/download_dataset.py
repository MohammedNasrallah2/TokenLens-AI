"""Collect a reproducible, column-projected sample of CASTILLO."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem


ROOT = Path(__file__).resolve().parents[1]
REPO = "danfperam/castillo"
REVISION = "92db54f9a0227857b233f903929179e2f40b453e"
SOURCE = f"datasets/{REPO}@{REVISION}/sanitized/train/0000.parquet"
OUTPUT = ROOT / "data/raw/castillo_sanitized_train_10000.parquet"
SAMPLE_SIZE = 10_000
SEED = 42
STRATA = ["model", "dataset", "category"]
COLUMNS = [
    "sample_id", "prompt_id", "prompt_text", "model", "dataset", "input_size",
    "output_sizes", "output_mean", "output_std", "temp", "top_k", "top_p",
    "category", "gen_time",
]


def stratified_sample(table, sample_size=SAMPLE_SIZE, seed=SEED):
    if sample_size == table.num_rows:
        return table
    groups = table.select(STRATA).to_pandas().groupby(STRATA, dropna=False).indices
    if not len(groups) <= sample_size <= table.num_rows:
        raise ValueError("Sample size must cover every stratum and fit the source.")

    # Reserve one row per stratum. Allocate the rest proportionally using
    # largest remainders, with deterministic ties in group order.
    sizes = np.array([len(indices) for indices in groups.values()])
    capacity = sizes - 1
    quotas, remainders = np.divmod(
        capacity * (sample_size - len(groups)), capacity.sum()
    )
    quotas += 1
    extra = sample_size - quotas.sum()
    quotas[np.argsort(-remainders, kind="stable")[:extra]] += 1

    rng = np.random.default_rng(seed)
    selected = np.concatenate([
        rng.choice(indices, size=quota, replace=False)
        for indices, quota in zip(groups.values(), quotas)
    ])
    return table.take(np.sort(selected))


def save_sample(sample, output=OUTPUT):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        pq.write_table(sample, temporary_path, compression="zstd")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Check 32 rows only.")
    args = parser.parse_args()

    filesystem = HfFileSystem(token=False)
    with filesystem.open(SOURCE, "rb", cache_type="none") as remote:
        parquet = pq.ParquetFile(remote, pre_buffer=not args.preview)
        missing = set(COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing expected source columns: {sorted(missing)}")
        if args.preview:
            preview = next(parquet.iter_batches(batch_size=32, columns=COLUMNS))
            if not all(preview[field].null_count == 0 for field in (
                "prompt_id", "sample_id", "model", "output_mean",
            )):
                raise ValueError("Preview contains null identifiers, models or targets.")
            print(f"Verified {preview.num_rows} rows and {preview.num_columns} columns.")
            print(preview.schema)
            return

        print(f"Reading {parquet.metadata.num_rows:,} projected source rows.", flush=True)
        source = parquet.read(columns=COLUMNS).select(COLUMNS)

    sample = stratified_sample(source)
    sample = sample.replace_schema_metadata({
        "source": REPO,
        "revision": REVISION,
        "config": "sanitized",
        "split": "train",
        "seed": str(SEED),
        "source_rows": str(source.num_rows),
        "source_models": str(source["model"].unique().to_pylist()),
    })
    save_sample(sample)
    print(f"Saved {sample.num_rows:,} rows × {sample.num_columns} columns to {OUTPUT}")


if __name__ == "__main__":
    main()
