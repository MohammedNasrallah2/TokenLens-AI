"""Freeze independent evaluation plans and ingest authorized responses offline."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.analyze_reliability import frozen_model
from scripts.build_features import CLEAN
from scripts.download_dataset import OUTPUT as ORIGINAL_TRAIN
from scripts.evaluate_models import RAW_TEST, error_metrics
from scripts.optimize_models import FRESH_TEST, TRAIN_CACHE
from src.features import FEATURE_COLUMNS, extract_features


CRITERIA = {
    "primary_target": "mean output tokens across exactly the frozen repeats",
    "primary_metric": "mae",
    "secondary_metrics": ["rmse", "r2", "median_ae", "mean_signed_error",
                          "within_50_pct", "within_100_pct", "within_200_pct"],
    "individual_target": "actual output tokens per completion",
    "weighting": "equal prompts for mean target; equal completions for individual target",
    "eligibility": "all frozen prompts and repeats must be present, with exact tokenizer counts and planned seeds",
}


def digest(data):
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def count(value, minimum):
    return type(value) is int and value >= minimum


def prompt_identities(rows):
    ids, texts = set(), set()
    for row in rows:
        key, raw, formatted = (row[name] for name in ("prompt_id", "prompt_text", "formatted_prompt"))
        if not all(map(nonblank, (key, raw, formatted))):
            raise ValueError("Prompt ID, original text, and formatted text are required.")
        # Collapse only surrounding whitespace to catch simple formatting variants.
        variants = {raw.strip(), formatted.strip()}
        if key in ids or variants & texts:
            raise ValueError("A prompt ID or text repeats within the requested evaluation.")
        ids.add(key)
        texts.update(variants)
    if not ids:
        raise ValueError("A nonempty independent prompt set is required.")
    return ids, texts


def reject_overlap(rows, historical):
    ids, texts = prompt_identities(rows)
    if any(row["prompt_id"] in ids or any(
        isinstance(row.get(name), str) and row[name].strip() in texts
        for name in ("prompt_text", "formatted_prompt")
    ) for row in historical):
        raise ValueError("A requested prompt overlaps historical data by ID or prompt text.")


def screen_prompts(rows, prior_paths):
    paths = [TRAIN_CACHE, ORIGINAL_TRAIN, CLEAN, RAW_TEST]
    if FRESH_TEST.exists():
        paths.append(FRESH_TEST)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required historical prompt inventory is missing: {path}")
        reject_overlap(rows, pq.read_table(path, columns=["prompt_id", "prompt_text"]).to_pylist())
    for path in prior_paths:
        previous = json.loads(path.read_text(encoding="utf-8"))["plan"]["prompts"]
        reject_overlap(rows, previous)


def validate_contract(contract):
    fields = ("model", "checkpoint", "model_revision", "tokenizer", "tokenizer_revision",
              "prompt_format", "runtime", "runtime_version", "prompt_provenance")
    if not all(nonblank(contract.get(key)) for key in fields):
        raise ValueError("Provide exact model, tokenizer, runtime, formatting, and provenance strings.")
    settings = contract["generation"]
    required = {"temp", "top_k", "top_p", "max_new_tokens", "stop_sequences"}
    if not required <= settings.keys() or not count(settings["max_new_tokens"], 1):
        raise ValueError("Freeze all decoding settings, the output cap, and stop sequences.")
    if (type(settings["top_k"]) is not int
            or any(type(settings[key]) not in (int, float) or not np.isfinite(settings[key])
                   for key in ("temp", "top_p"))):
        raise ValueError("Decoding settings must be finite numbers with an integer top-k.")
    if (not isinstance(settings["stop_sequences"], list)
            or not all(nonblank(value) for value in settings["stop_sequences"])):
        raise ValueError("Stop sequences must be a list of nonblank strings.")
    if not count(contract["repeat_count"], 2) or not count(contract["seed_base"], 0):
        raise ValueError("Freeze at least two repeats and a nonnegative base seed.")
    source = pq.read_table(
        TRAIN_CACHE, columns=["temp", "top_k", "top_p"], filters=[("model", "=", contract["model"])],
    ).to_pandas().drop_duplicates()
    if not any(
        row.top_k == settings["top_k"] and
        np.isclose(row.temp, settings["temp"], rtol=0, atol=1e-9) and
        np.isclose(row.top_p, settings["top_p"], rtol=0, atol=1e-9)
        for row in source.itertuples()
    ):
        raise ValueError("Choose a supported CASTILLO model and an observed decoding combination.")


def freeze(contract, prompts, prior):
    screen_prompts(prompts, prior)
    validate_contract(contract)
    if not all(count(row.get("input_tokens"), 1) for row in prompts):
        raise ValueError("Record positive actual input tokens with the configured tokenizer before freezing.")
    artifact, model_sha256 = frozen_model()
    features = pd.DataFrame([
        {"prompt_text": row["prompt_text"], **extract_features(
            row["prompt_text"], model=contract["model"], input_size=row["input_tokens"],
            **{name: contract["generation"][name] for name in ("temp", "top_k", "top_p")},
        )} for row in prompts
    ])
    predictions = joblib.load(artifact).predict(features[[*FEATURE_COLUMNS, "prompt_text"]])
    body = {
        "contract": contract, "contract_sha256": digest(contract),
        "criteria": CRITERIA, "model_sha256": model_sha256,
        "prompts": [{**row, "formatted_prompt_sha256": digest(row["formatted_prompt"]),
                     "prediction": float(prediction)}
                    for row, prediction in zip(prompts, predictions, strict=True)],
    }
    return {"plan": body, "sha256": digest(body)}


def score(plan, records):
    body = plan["plan"]
    if (digest(body) != plan["sha256"] or body["criteria"] != CRITERIA
            or body["contract_sha256"] != digest(body["contract"])):
        raise ValueError("Frozen plan or criteria digest mismatch.")
    if frozen_model()[1] != body["model_sha256"]:
        raise ValueError("Frozen predictor hash changed.")
    expected = {row["prompt_id"]: row for row in body["prompts"]}
    contract = body["contract"]
    repeats = contract["repeat_count"]
    seen, actual = set(), []
    for response in records:
        key, repeat = response["prompt_id"], response["repeat"]
        if (key not in expected or not count(repeat, 1) or repeat > repeats
                or (key, repeat) in seen or response.get("plan_sha256") != plan["sha256"]
                or response.get("contract_sha256") != digest(contract)
                or response.get("formatted_prompt_sha256") != digest(expected[key]["formatted_prompt"])
                or not count(response.get("input_tokens"), 1)
                or response["input_tokens"] != expected[key]["input_tokens"]
                or not count(response.get("seed"), 0)
                or response["seed"] != contract["seed_base"] + repeat - 1
                or not count(response.get("output_tokens"), 0)
                or response["output_tokens"] > contract["generation"]["max_new_tokens"]
                or not isinstance(response.get("response_text"), str)):
            raise ValueError(f"Response does not satisfy the frozen plan: {key}, repeat {repeat}.")
        seen.add((key, repeat))
        actual.append({"prompt_id": key, "prediction": expected[key]["prediction"],
                       "actual": response["output_tokens"]})
    if len(seen) != len(expected) * repeats:
        raise ValueError("Every planned prompt and repeat must be collected before scoring.")
    completions = pd.DataFrame(actual)
    means = completions.groupby("prompt_id")[["prediction", "actual"]].mean()
    results = {}
    for label, frame in (("expected_output_length", means), ("individual_response_length", completions)):
        results[label] = {
            "observations": len(frame),
            **error_metrics(frame["actual"], frame["prediction"]),
            "r2": float(r2_score(frame["actual"], frame["prediction"])) if frame["actual"].nunique() > 1 else None,
        }
    return {"plan_sha256": plan["sha256"], "prompt_count": len(means), **results}


def write_new(path, content):
    with path.open("x", encoding="utf-8") as file:
        json.dump(content, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    prepare = modes.add_parser("prepare", help="Validate a new prompt set and freeze the plan.")
    prepare.add_argument("--contract", type=Path, required=True)
    prepare.add_argument("--prompts", type=Path, required=True)
    prepare.add_argument("--prior-plan", type=Path, action="append", default=[])
    prepare.add_argument("--plan", type=Path, required=True)
    evaluate = modes.add_parser("score", help="Score response records collected with separate approval.")
    evaluate.add_argument("--plan", type=Path, required=True)
    evaluate.add_argument("--responses", type=Path, required=True)
    evaluate.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        contract = json.loads(args.contract.read_text(encoding="utf-8"))
        write_new(args.plan, freeze(contract, load_jsonl(args.prompts), args.prior_plan))
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        write_new(args.results, score(plan, load_jsonl(args.responses)))


if __name__ == "__main__":
    main()
