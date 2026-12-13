import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse

from scripts.advanced_optimization import (
    BASELINE, CHECKPOINTS, COMPARISON, MODELS, build_estimator, ensemble_weights,
    fixed_validation, fold_plan, input_columns, sha256,
)
from src.model_pipeline import prompt_groups
from src.semantic_features import DIMENSIONS, MiniLMEncoder, mean_pool, prompt_key


class AdvancedOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.inputs, cls.target = fixed_validation()

    def test_sparse_ridge_has_no_forbidden_inputs(self):
        name = "ridge_char_ngrams"
        matrix = self.inputs.iloc[:180][input_columns(name)]
        model = build_estimator(name, {"alpha": 12})
        model.fit(matrix, self.target[:180])
        prepared = model.named_steps["preprocess"].transform(matrix)
        self.assertTrue(sparse.issparse(prepared))
        forbidden = {"sample_id", "prompt_id", "output_mean", "output_std", "gen_time",
                     "output_sizes", "category", "dataset"}
        self.assertFalse(set(prepared_names := input_columns(name)) & forbidden)
        self.assertEqual(len(prepared_names), 18)

    def test_nested_group_splits(self):
        groups = prompt_groups(self.rows["prompt_id"], self.rows["prompt_text"])
        scores = []
        for fit, score, early_fit, early_stop in fold_plan(groups):
            for left, right in ((fit, score), (early_fit, early_stop), (early_stop, score)):
                self.assertFalse(set(groups[left]) & set(groups[right]))
            self.assertEqual(set(fit), set(early_fit) | set(early_stop))
            scores.extend(score)
        np.testing.assert_array_equal(np.sort(scores), np.arange(len(groups)))

    def test_attention_pooling_masks_padding(self):
        sequence = np.array([[[3., 4.], [999., 999.]]])
        pooled = mean_pool(sequence, np.array([[1, 0]]))
        np.testing.assert_allclose(pooled, [[.6, .8]])

    def test_encoder_truncation_and_cache(self):
        encoder = MiniLMEncoder()
        sample = self.rows["prompt_text"].iloc[0]
        long_prompt = " ".join([sample] * 256)
        with TemporaryDirectory(dir=CHECKPOINTS) as directory:
            path = Path(directory) / "test.sqlite3"
            first, counts = encoder.cached([long_prompt, sample, long_prompt], cache_path=path)
            second, repeat = encoder.cached([long_prompt, sample], cache_path=path)
        self.assertEqual(first.shape, (3, DIMENSIONS))
        self.assertEqual(counts["computed_prompts"], 2)
        self.assertGreaterEqual(counts["truncated_unique_prompts"], 1)
        self.assertEqual(repeat["computed_prompts"], 0)
        self.assertNotEqual(prompt_key(sample), prompt_key(sample + " "))
        np.testing.assert_array_equal(first[:2], second)
        np.testing.assert_array_equal(first[0], first[2])
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1, atol=1e-6)

    def test_saved_metrics_weights_and_artifacts(self):
        summary = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
        comparison = pd.read_csv(COMPARISON)
        chosen = comparison.loc[comparison["validation_mae"].idxmin()]
        self.assertEqual(summary["selection"]["candidate"], chosen["candidate"])
        self.assertEqual(summary["selection"]["stage"], chosen["stage"])
        self.assertEqual(comparison.loc[comparison["stage"].eq("reference"), "candidate"].item(), BASELINE)
        weights = np.array(list(summary["ensemble"]["members"].values()))
        self.assertTrue((weights >= 0).all())
        self.assertAlmostEqual(weights.sum(), 1)
        for row in comparison.loc[~comparison["candidate"].isin([BASELINE, "weighted_ensemble"])].itertuples():
            stem = f"{row.stage}_{row.candidate}"
            detail = json.loads((MODELS / f"{stem}.json").read_text(encoding="utf-8"))
            self.assertEqual(sha256(MODELS / detail["artifact"]), detail["artifact_sha256"])
            with np.load(CHECKPOINTS / f"{stem}.npz") as data:
                predictions = data["validation"]
                np.testing.assert_allclose(
                    np.abs(self.target - predictions).mean(), row.validation_mae,
                )
                self.assertTrue(np.isfinite(predictions).all() and (predictions >= 0).all())

    def test_oof_optimization_prefers_lower_mae_member(self):
        target = self.target[:20]
        predictions = np.column_stack([target, target + 100])
        weights, method = ensemble_weights(predictions, target)
        self.assertEqual(method, "OOF MAE optimization")
        np.testing.assert_allclose(weights, [1, 0])


if __name__ == "__main__":
    unittest.main()
