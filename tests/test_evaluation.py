import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.build_features import CLEAN
from scripts.evaluate_models import (
    RAW_TEST, REPORTS, SEED, completion_analysis, error_metrics, exclude_seen,
    frozen_selection, prepare_features, stratified_sample,
)
from src.features import FEATURE_COLUMNS


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = pq.read_table(RAW_TEST)
        cls.raw = cls.table.to_pandas()
        cls.seen = pq.read_table(CLEAN, columns=["prompt_id", "prompt_text"]).to_pandas()
        cls.test, cls.overlap = exclude_seen(cls.raw, cls.seen)
        cls.predictions = pd.read_parquet(REPORTS / "test_predictions.parquet")
        cls.selection, cls.metadata, _ = frozen_selection()

    def test_saved_holdout_has_no_overlap(self):
        self.assertEqual(len(self.raw) - len(self.test), self.overlap["excluded"])
        for key in ("prompt_id", "prompt_text"):
            self.assertFalse(set(self.test[key]) & set(self.seen[key]))
        self.assertEqual(self.test["sample_id"].tolist(), self.predictions["sample_id"].tolist())

    def test_overlap_detects_id_and_text_independently(self):
        example = self.test.drop_duplicates("prompt_id").drop_duplicates("prompt_text").head(4)
        id_one, id_two, id_three, _ = example["prompt_id"]
        _, text_two, text_three, _ = example["prompt_text"]
        seen = pd.DataFrame({"prompt_id": [id_one, id_three], "prompt_text": [text_two, text_three]})
        remaining, counts = exclude_seen(example, seen)
        self.assertEqual(counts, {"id_only": 1, "text_only": 1, "both": 1, "excluded": 3})
        self.assertEqual(remaining["sample_id"].item(), example["sample_id"].iloc[-1])

    def test_seeded_stratified_sampling(self):
        count = len(self.raw) // 2
        first = stratified_sample(self.table, count, SEED)
        second = stratified_sample(self.table, count, SEED)
        self.assertEqual(first.num_rows, count)
        self.assertTrue(first.equals(second, check_metadata=True))
        strata = ["model", "dataset", "category"]
        self.assertEqual(len(first.select(strata).to_pandas().drop_duplicates()),
                         len(self.raw[strata].drop_duplicates()))

    def test_feature_schema_and_pipeline_outputs(self):
        inputs = prepare_features(self.test, self.metadata)
        self.assertEqual(tuple(inputs.columns), FEATURE_COLUMNS)
        self.assertEqual(self.selection["model"], "random_forest")
        predictions = self.predictions[list(self.metadata["models"])].to_numpy()
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions >= 0).all())

    def test_metrics_match_saved_comparison(self):
        reported = pd.read_csv(REPORTS / "test_model_comparison.csv").set_index("model")
        target = self.predictions["output_mean"]
        for model in self.metadata["models"]:
            metrics = error_metrics(target, self.predictions[model])
            np.testing.assert_allclose(
                list(metrics.values()), reported.loc[model, list(metrics)].to_numpy(dtype=float)
            )
        selected = self.selection["model"]
        completions = completion_analysis(self.test, self.predictions[selected].to_numpy())
        self.assertEqual(completions["records"], sum(map(len, self.test["output_sizes"])))
        self.assertTrue(np.isfinite(completions["mae"]))


if __name__ == "__main__":
    unittest.main()
