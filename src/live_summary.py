"""Read the local frozen pilot aggregate without accessing prompts or responses."""

import json
import math

from src.predictor import ROOT


PILOT_RESULTS = ROOT / "data/processed/cloudflare_phase09_results.json"


def read_pilot_summary(path=PILOT_RESULTS):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    diagnostic = payload["diagnostics_individual"]["unconfirmed_below_cap"]
    expected = payload["natural_expected_length"]
    individual = payload["natural_individual_length"]
    completed = payload["measurements"]
    prompts = payload["prompts"]
    counts = (completed, prompts, diagnostic["observations"], expected["observations"], individual["observations"])
    if (any(type(count) is not int or not 0 <= count <= completed for count in counts)
            or expected["observations"] > prompts):
        raise ValueError("Invalid pilot observation counts.")
    rates = {key: payload[key] for key in (
        "confirmed_truncation_pct", "likely_cap_hit_pct", "unconfirmed_stop_pct", "tokenizer_mismatch_pct",
    )}
    if any(type(rate) not in (float, int) or not 0 <= rate <= 100 for rate in rates.values()):
        raise ValueError("Invalid pilot rates.")
    if diagnostic["observations"]:
        errors = [diagnostic[key] for key in ("mae", "rmse", "median_absolute_error")]
        coverage = [diagnostic[key] for key in ("coverage_80_pct", "coverage_90_pct")]
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in errors)
                or any(type(value) not in (int, float) or not 0 <= value <= 100 for value in coverage)):
            raise ValueError("Invalid pilot diagnostic metrics.")
    return {"prompts": prompts, "completed": completed, "diagnostic": diagnostic,
            "eligible_means": expected["observations"], "eligible_responses": individual["observations"], **rates}
