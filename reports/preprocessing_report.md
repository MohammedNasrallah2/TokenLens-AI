# CASTILLO preprocessing report

## Input and validation

Input `data/raw/castillo_sanitized_train_10000.parquet` contains **10,000 rows × 14 columns**.
The cleaned dataset contains **10,000 rows × 14 columns**.
All 14 field names and Arrow types match the expected schema for the projected
[CASTILLO dataset](https://huggingface.co/datasets/danfperam/castillo#-schema).

Checks require positive integer input counts, one to ten nonnegative integer
completion counts, and finite numeric values. For the captured decoding
settings, temperature is nonnegative, top-k is a positive integer, and top-p
is greater than zero and at most one. Output deviation and generation time
must be nonnegative. Checks preserve valid lengths at both ends of the range.

| Validation check | Flagged rows |
| --- | ---: |
| Top-level null | 0 |
| Null completion count | 0 |
| Numeric NaN | 0 |
| Numeric infinity | 0 |
| Empty or whitespace-only prompt | 0 |
| Blank identifier, model or source label | 0 |
| Nonpositive input token count | 0 |
| Invalid completion counts or list length | 0 |
| Negative output mean, deviation or duration | 0 |
| Invalid decoding settings | 0 |
| Target mean mismatch | 0 |
| Exact duplicate beyond first occurrence | 0 |

**0 records removed**. Counts above may overlap.
The maximum absolute difference between `output_mean` and the recomputed
mean was **0 tokens** across 10,000 comparable rows.
The absolute tolerance is 1e-08 tokens.

## Coverage and split

The validation target was 20% of the retained rows. Seed **42** shuffles
the 5,756 connected prompt groups. A prefix of that order gives the row
count closest to the target while keeping each group intact. Matching either
the original prompt ID or exact prompt text links records into a group.

| Partition | Records | Prompt IDs | Exact prompt texts | Models |
| --- | ---: | ---: | ---: | ---: |
| train | 8,001 | 4,591 | 4,591 | 13 |
| validation | 1,999 | 1,165 | 1,165 | 13 |

Cross-partition overlap is **0 prompt IDs** and
**0 exact prompt texts**. The official upstream test
split is reserved for final evaluation. The script reads only the Phase 02
training sample.

Model coverage is **13 original / 13 retained**.
Category coverage is **9 original / 9 retained**.
The literal `undefined` is retained as the unknown category.

| Category | Train | Validation |
| --- | ---: | ---: |
| brainstorming | 179 | 54 |
| classification | 227 | 46 |
| closed_qa | 190 | 42 |
| creative_writing | 82 | 9 |
| general_qa | 220 | 53 |
| information_extraction | 167 | 28 |
| open_qa | 365 | 103 |
| summarization | 129 | 27 |
| undefined | 6,442 | 1,637 |

## Feature contract

- Future prediction inputs are `prompt_text`, `model`, `input_size`, `temp`, `top_k`, `top_p`.
- The regression target is `output_mean`.
- Audit and evaluation fields are `output_sizes`, `output_std`, `gen_time`.
- Metadata fields are `sample_id`, `prompt_id`, `dataset`, `category`. Source dataset and category
  require equivalent pre-generation data before any future feature use.

`data/processed/castillo_clean.parquet` retains the validated source fields
for auditing. Its `tokenlens.feature_columns` metadata is the explicit
feature allowlist. Target and audit fields have separate roles in its schema
metadata. `data/processed/split_assignments.parquet` maps each `sample_id`
and `prompt_id` to a partition. Join on unique `sample_id`.
