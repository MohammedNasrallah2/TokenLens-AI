"""Exploratory symmetric intervals using one residual score per prompt group."""

from math import ceil

import numpy as np
import pandas as pd


LEVELS = (0.8, 0.9)
MIN_MODEL_GROUPS = 30
TARGETS = ("output_mean", "individual_completion")


def residual_rows(frame, target):
    """Expand genuine completions only for the individual-response target."""
    if target == "individual_completion":
        rows = frame.explode("output_sizes").rename(columns={"output_sizes": "actual"})
    elif target == "output_mean":
        rows = frame.rename(columns={"output_mean": "actual"})
    else:
        raise ValueError(f"Unknown interval target {target}.")
    rows = rows[["group", "model", "prediction", "actual"]].copy()
    rows["actual"] = pd.to_numeric(rows["actual"], errors="raise")
    values = rows[["prediction", "actual"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Interval inputs must be finite, nonnegative token counts.")
    rows["absolute_error"] = (rows["actual"] - rows["prediction"]).abs()
    return rows


def group_radius(scores, level):
    """Return the finite-sample adjusted order statistic of group maxima."""
    values = np.asarray(scores, dtype=float)
    rank = ceil((len(values) + 1) * level)
    if not 0 < level < 1 or rank > len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Too few valid calibration groups or invalid level.")
    return float(np.partition(values, rank - 1)[rank - 1])


def calibrate(rows, levels=LEVELS, min_model_groups=MIN_MODEL_GROUPS):
    pooled = rows.groupby("group")["absolute_error"].max()
    model_scores = rows.groupby(["model", "group"])["absolute_error"].max()
    models = {}
    for model in rows["model"].unique():
        scores = model_scores.loc[model]
        if len(scores) >= min_model_groups:
            models[model] = {
                "groups": len(scores),
                "radii": {str(level): group_radius(scores, level) for level in levels},
            }
    return {"pooled": {"groups": len(pooled),
                        "radii": {str(level): group_radius(pooled, level) for level in levels}},
            "models": models, "min_model_groups": min_model_groups}


def apply_intervals(rows, calibration, level):
    """Apply fixed radii and label all pooled fallback rows."""
    by_model = calibration["models"]
    fallback = ~rows["model"].isin(by_model)
    radius = rows["model"].map({
        model: settings["radii"][str(level)] for model, settings in by_model.items()
    }).fillna(calibration["pooled"]["radii"][str(level)])
    lower = (rows["prediction"] - radius).clip(lower=0)
    upper = rows["prediction"] + radius
    return rows.assign(lower=lower, upper=upper, width=upper - lower, radius=radius,
                       covered=rows["actual"].between(lower, upper), pooled_fallback=fallback)
