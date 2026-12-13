"""Reusable scikit-learn pipelines for output-token regression."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURE_COLUMNS


SEED = 42
SETTINGS = ("temp", "top_k", "top_p")


class TokenPipeline(Pipeline):
    """Return finite predicted token counts with a lower bound of zero."""

    def predict(self, X, **params):
        predictions = np.asarray(super().predict(X, **params), dtype=float)
        if not np.isfinite(predictions).all():
            raise ValueError("Regressor produced nonfinite token predictions.")
        return np.maximum(predictions, 0)


def make_pipeline(estimator, *, input_size_only=False, scale=False):
    """Select approved input fields by name and fit transforms within each fold."""
    if input_size_only:
        columns = [("input_tokens", StandardScaler() if scale else "passthrough", ["input_size"])]
    else:
        numeric = [name for name in FEATURE_COLUMNS if name not in ("model", *SETTINGS)]
        columns = [
            ("model", OneHotEncoder(handle_unknown="error", sparse_output=False), ["model"]),
            ("numeric", StandardScaler() if scale else "passthrough", numeric),
            ("settings", "passthrough", list(SETTINGS)),
        ]
    return TokenPipeline([
        ("preprocess", ColumnTransformer(columns, remainder="drop")),
        ("regressor", estimator),
    ])


def prompt_groups(prompt_ids, prompt_texts):
    """Group transitive matches on prompt ID or exact text."""
    pairs = list(zip(prompt_ids, prompt_texts, strict=True))
    parents = list(range(len(pairs)))
    seen_ids, seen_texts = {}, {}

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, (prompt_id, text) in enumerate(pairs):
        for seen, key in ((seen_ids, prompt_id), (seen_texts, text)):
            parents[root(index)] = root(seen.setdefault(key, index))
    return np.array([root(index) for index in range(len(pairs))])
