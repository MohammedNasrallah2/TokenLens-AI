import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from scripts.train_models import load_features, training_folds
from src.features import FEATURE_COLUMNS, extract_features
from src.model_pipeline import make_pipeline, prompt_groups


class ModelPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys, cls.inputs, cls.target = load_features("train")

    def test_unpack_approved_features(self):
        self.assertEqual(tuple(self.inputs.columns), FEATURE_COLUMNS)
        self.assertEqual(self.inputs.shape, (8001, 17))

    def test_prompt_groups_are_transitive(self):
        labels = prompt_groups(["a", "a", "b", "c"], ["x", "y", "y", "z"])
        self.assertEqual(len(set(labels[:3])), 1)
        self.assertNotEqual(labels[0], labels[3])

    def test_cv_has_no_prompt_overlap_and_scores_every_training_row(self):
        folds, groups, _ = training_folds(self.keys, self.inputs, self.target)
        for fit, score in folds:
            self.assertFalse(set(groups[fit]) & set(groups[score]))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([score for _, score in folds])), np.arange(len(self.target))
        )

    def test_prediction_clips_negative_values(self):
        pipeline = make_pipeline(
            DummyRegressor(strategy="constant", constant=-1), input_size_only=True
        )
        pipeline.fit(self.inputs.iloc[:10], self.target[:10])
        np.testing.assert_array_equal(pipeline.predict(self.inputs.iloc[:2]), [0, 0])

    def test_live_request_and_unmodified_decoding_values(self):
        pipeline = clone(make_pipeline(LinearRegression(), scale=True))
        pipeline.fit(self.inputs.iloc[:128], self.target[:128])
        row = pd.DataFrame([extract_features(
            "Write a brief summary in 3 sentences.",
            model=self.inputs["model"].iloc[0], input_size=12, temp=0.0,
            top_k=-1, top_p=1.0,
        )])
        transformed = pipeline.named_steps["preprocess"].transform(row)
        np.testing.assert_array_equal(transformed[0, -3:], [0.0, -1, 1.0])
        prediction = pipeline.predict(row)
        self.assertTrue(np.isfinite(prediction).all())
        self.assertGreaterEqual(prediction.item(), 0)

        row["model"] = "unseen-model"
        with self.assertRaisesRegex(ValueError, "unknown categor"):
            pipeline.predict(row)


if __name__ == "__main__":
    unittest.main()
