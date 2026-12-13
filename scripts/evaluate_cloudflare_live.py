"""Freeze, collect, and score a small independent Cloudflare evaluation."""

import argparse
from collections import Counter
import hashlib
import json
from math import ceil, sqrt
import os
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.collect_live_evaluation import digest, load_jsonl, reject_overlap, screen_prompts, write_new
from src.cloudflare_provider import CONTEXT_TOKENS, MODEL_ID, CloudflareLlama
from src.llm_provider import ProviderError
from src.predictor import LLAMA_LABEL, LLAMA_REVISION, LLAMA_SETTINGS, get_predictor
from src.storage import DATABASE, database

PROMPTS = (
    "Write a concise handover note for a park volunteer who will open a tool shed before a Saturday cleanup.",
    "Explain to a beginner how to tell whether a bicycle pump fits a Presta valve. Include a quick check before inflating.",
    "Give a step-by-step plan for cataloging a box of donated sheet music for a neighborhood choir. Explain each step.",
    "Rewrite this as a calm three-sentence bulletin: the courtyard gate sticks in wet weather and repairs are planned for Tuesday morning.",
    "Compare a paper visitor log and a shared spreadsheet for a small community workshop. Give advantages, trade-offs, and a recommendation.",
)
CAP = 1024
SEEDS = (91201, 91202)
RULES = {
    "primary": "Confirmed natural finish and exact input-token agreement. Equal prompt weighting for repeat means.",
    "mean_eligibility": "Every frozen repeat must satisfy the cohort condition.",
    "diagnostics": ["capped_or_likely_capped", "unconfirmed_below_cap", "input_count_mismatch"],
    "metrics": ["mae", "rmse", "median_absolute_error", "coverage_80_pct", "coverage_90_pct"],
}
# Official Neurons per million tokens for this model. Round each request up.
WORST_CASE_NEURONS = len(PROMPTS) * len(SEEDS) * ceil(
    (CONTEXT_TOKENS * 26668 + CAP * 204805) / 1_000_000
)


def prepare(prior_paths):
    predictor = get_predictor(LLAMA_LABEL)
    rows = []
    for index, prompt in enumerate(PROMPTS, 1):
        forecast = predictor.forecast(prompt)
        rows.append({
            "prompt_id": f"phase09-english-{index:02}", "prompt_text": prompt,
            "formatted_prompt": forecast.rendered_prompt, "input_tokens": forecast.input_tokens,
            "prediction": forecast.expected, "intervals": forecast.intervals,
        })
    screen_prompts(rows, prior_paths)
    draft = ROOT / "data/processed/mistral_live_draft.jsonl"
    if draft.is_file():
        reject_overlap(rows, load_jsonl(draft))
    if DATABASE.is_file():
        raw = {hashlib.sha256(row["prompt_text"].encode()).hexdigest() for row in rows}
        formatted = {hashlib.sha256(row["formatted_prompt"].encode()).hexdigest() for row in rows}
        with database(DATABASE) as connection:
            if any(a in raw or b in formatted for a, b in connection.execute(
                "SELECT prompt_sha256, rendered_sha256 FROM forecasts"
            )):
                raise ValueError("A pilot prompt overlaps a stored app forecast.")
    body = {
        "model": MODEL_ID, "castillo_model": LLAMA_LABEL, "tokenizer_revision": LLAMA_REVISION,
        "model_sha256": predictor.model_sha256, "calibration_sha256": predictor.calibration_sha256,
        "settings": LLAMA_SETTINGS, "raw": True, "cap": CAP, "seeds": SEEDS,
        "criteria": RULES, "quota_budget_neurons": WORST_CASE_NEURONS, "prompts": rows,
    }
    return {"plan": body, "sha256": digest(body)}


def collect(plan, path, *, approved, remaining_neurons, prior_paths):
    if not approved or remaining_neurons < WORST_CASE_NEURONS:
        raise ValueError(f"Explicit approval and at least {WORST_CASE_NEURONS:,} confirmed remaining Neurons are required.")
    if os.getenv("TOKENLENS_CLOUDFLARE_FREE_PLAN") != "1":
        raise ValueError("Confirm Workers Free in the dashboard and set TOKENLENS_CLOUDFLARE_FREE_PLAN=1.")
    frozen = prepare(prior_paths)
    if plan["sha256"] != frozen["sha256"] or digest(plan["plan"]) != frozen["sha256"]:
        raise ValueError("The plan differs from the frozen prompts, pipeline or criteria.")
    provider = CloudflareLlama.from_env()
    predictor = get_predictor(LLAMA_LABEL)
    # Create exclusively and flush each completed request. A failure stops the run.
    with path.open("x", encoding="utf-8") as output:
        for row in plan["plan"]["prompts"]:
            forecast = predictor.forecast(row["prompt_text"])
            for seed in SEEDS:
                response = provider.generate(forecast, requested=True, cloud_approved=True, max_output=CAP, seed=seed)
                entry = {
                    "plan_sha256": plan["sha256"], "prompt_id": row["prompt_id"], "seed": seed,
                    "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                    "seconds": response.seconds, "stop": response.stop_reason,
                    "input_token_delta": response.input_tokens - forecast.input_tokens,
                    "provider_finish_reason": response.provider["provider_finish_reason"],
                    "provider_finish_state": response.provider["provider_finish_state"],
                }
                output.write(json.dumps(entry, allow_nan=False) + "\n")
                output.flush()


def metrics(rows, target):
    if not rows:
        return {"observations": 0, **dict.fromkeys(RULES["metrics"])}
    errors = [abs(actual - row["prediction"]) for row, actual in rows]
    coverage = {}
    for level in ("0.8", "0.9"):
        bounds = [row["intervals"][target][level] for row, _ in rows]
        coverage[f"coverage_{int(float(level) * 100)}_pct"] = 100 * mean(
            bound["lower"] <= actual <= bound["upper"] for bound, (_, actual) in zip(bounds, rows, strict=True)
        )
    return {"observations": len(rows), "mae": mean(errors),
            "rmse": sqrt(mean(error ** 2 for error in errors)),
            "median_absolute_error": median(errors), **coverage}


def percentage_error(rows):
    """Supplemental MAPE for the existing eligible cohorts."""
    ratios = [100 * abs(actual - row["prediction"]) / actual for row, actual in rows if actual > 0]
    return {"mape_pct": mean(ratios) if ratios else None, "nonzero_actuals": len(ratios)}


def score(plan, records):
    body = plan["plan"]
    if digest(body) != plan["sha256"] or body["criteria"] != RULES:
        raise ValueError("Invalid frozen plan or evaluation criteria.")
    prompts = {row["prompt_id"]: row for row in body["prompts"]}
    required = {(key, seed) for key in prompts for seed in body["seeds"]}
    seen, stops, deltas = set(), Counter(), Counter()
    natural, by_prompt, capped, unknown, mismatch = [], {}, [], [], []
    for result in records:
        key, seed = result["prompt_id"], result["seed"]
        tokens, actual, stop = result["input_tokens"], result["output_tokens"], result["stop"]
        if ((key, seed) not in required or (key, seed) in seen
                or result["plan_sha256"] != plan["sha256"]
                or type(tokens) is not int or not 1 <= tokens <= CONTEXT_TOKENS
                or type(actual) is not int or not 0 <= actual <= body["cap"]
                or stop not in ("stop", "limit", "cap_hit", "unknown")
                or (stop == "cap_hit" and actual != body["cap"])
                or (stop == "unknown" and actual == body["cap"])):
            raise ValueError("Measurements do not satisfy the frozen plan.")
        seen.add((key, seed))
        row = prompts[key]
        pair = (row, actual)
        delta = tokens - row["input_tokens"]
        stops[stop] += 1
        deltas[delta] += 1
        if delta:
            mismatch.append(pair)
        if stop in ("limit", "cap_hit"):
            capped.append(pair)
        elif stop == "unknown":
            unknown.append(pair)
        elif delta == 0:
            natural.append(pair)
            by_prompt.setdefault(key, []).append(actual)
    if seen != required or not seen:
        raise ValueError(f"Only {len(seen)} of {len(required)} frozen measurements are present. No complete score.")
    means = [(prompts[key], mean(values)) for key, values in by_prompt.items() if len(values) == len(body["seeds"])]
    return {
        "plan_sha256": plan["sha256"], "prompts": len(prompts), "measurements": len(seen),
        "confirmed_truncation_pct": 100 * stops["limit"] / len(seen),
        "likely_cap_hit_pct": 100 * stops["cap_hit"] / len(seen),
        "unconfirmed_stop_pct": 100 * stops["unknown"] / len(seen),
        "tokenizer_mismatch_pct": 100 * len(mismatch) / len(seen),
        "input_token_deltas": dict(sorted(deltas.items())),
        "natural_expected_length": metrics(means, "output_mean"),
        "natural_individual_length": metrics(natural, "individual_completion"),
        "supplemental_percentage_error": {
            "natural_expected_length": percentage_error(means),
            "natural_individual_length": percentage_error(natural),
        },
        "diagnostics_individual": {
            name: metrics(cohort, "individual_completion") for name, cohort in (
                ("capped_or_likely_capped", capped), ("unconfirmed_below_cap", unknown),
                ("input_count_mismatch", mismatch),
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    freeze = actions.add_parser("prepare")
    run = actions.add_parser("collect")
    evaluate = actions.add_parser("score")
    for action in (freeze, run, evaluate):
        action.add_argument("--plan", type=Path, required=True)
    for action in (freeze, run):
        action.add_argument("--prior-plan", type=Path, action="append", default=[])
    for action in (run, evaluate):
        action.add_argument("--measurements", type=Path, required=True)
    run.add_argument("--approve-live", action="store_true", help="Explicitly approve the ten free-tier inference requests.")
    run.add_argument("--remaining-neurons", type=int, default=0)
    evaluate.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            write_new(args.plan, prepare(args.prior_plan))
            print(f"Plan frozen. 5 prompts × 2 seeds. Conservative quota budget: {WORST_CASE_NEURONS:,} Neurons.")
        else:
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            if args.action == "collect":
                collect(plan, args.measurements, approved=args.approve_live,
                        remaining_neurons=args.remaining_neurons, prior_paths=args.prior_plan)
            else:
                write_new(args.results, score(plan, load_jsonl(args.measurements)))
    except (OSError, ProviderError, ValueError) as error:
        parser.exit(1, f"Evaluation stopped: {error}\n")


if __name__ == "__main__":
    main()
