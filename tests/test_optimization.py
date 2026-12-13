import json
import unittest

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts.optimize_models import (
    CLEAN, CV_ROWS, DEV_CSV, FOLDS, FRESH_TEST, FROZEN, HOLDOUT_CSV, IDENTITY, MIN_HOLDOUT_GROUPS, SEED,
    OPTIMIZED, RAW_TEST, fixed_validation, grouped_subsets, isolate,
    optimization_pipeline, sha256, training_source, valid_rows,
)
from src.features import FEATURE_COLUMNS
from src.model_pipeline import prompt_groups


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.inputs, cls.target = fixed_validation()
        cls.manifest = json.loads(FROZEN.read_text(encoding="utf-8"))

    def test_reproducible_nested_group_subsets(self):
        groups = prompt_groups(self.rows["prompt_id"], self.rows["prompt_text"])
        first = list(grouped_subsets(groups, [200, 700, 1400]))
        second = list(grouped_subsets(groups, [200, 700, 1400]))
        earlier = set()
        for indices, repeat in zip(first, second, strict=True):
            np.testing.assert_array_equal(indices, repeat)
            self.assertTrue(earlier.issubset(indices))
            self.assertFalse(set(groups[indices]) & set(groups[np.setdiff1d(np.arange(len(groups)), indices)]))
            earlier = set(indices)

    def test_quarantines_shared_id_or_exact_text(self):
        blocked = self.rows.iloc[:20]
        retained, _ = isolate(self.rows, blocked)
        for column in IDENTITY:
            self.assertFalse(set(retained[column]) & set(blocked[column]))

    def test_expanded_training_has_no_validation_overlap(self):
        usable, _ = valid_rows(training_source())
        training, groups = isolate(usable, self.rows)
        self.assertEqual(len(training), self.manifest["expanded_train_rows"])
        self.assertEqual(len(np.unique(groups)), self.manifest["expanded_prompt_groups"])
        for column in IDENTITY:
            self.assertFalse(set(training[column]) & set(self.rows[column]))
        (indices,) = grouped_subsets(groups, [CV_ROWS])
        subset = training.iloc[indices]
        cv = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        for fit, score in cv.split(subset, groups=groups[indices]):
            for column in IDENTITY:
                self.assertFalse(set(subset.iloc[fit][column]) & set(subset.iloc[score][column]))

    def test_tfidf_vocabulary_stays_fixed_at_prediction(self):
        pipeline = optimization_pipeline("random_forest", "tfidf", {"n_estimators": 2})
        pipeline.fit(self.inputs.iloc[:150], self.target[:150])
        tfidf = pipeline.named_steps["preprocess"].named_transformers_["tfidf"]
        vocabulary = tfidf.vocabulary_.copy()
        new_prompt = self.inputs.iloc[[0]].assign(prompt_text="novelwordheldfromfitting")
        prediction = pipeline.predict(new_prompt)
        self.assertTrue(np.isfinite(prediction).all() and (prediction >= 0).all())
        self.assertNotIn("novelwordheldfromfitting", tfidf.vocabulary_)
        self.assertEqual(vocabulary, tfidf.vocabulary_)

    def test_development_winner_and_all_saved_artifacts(self):
        manifest = self.manifest
        metrics = pd.read_csv(DEV_CSV).set_index("model")
        self.assertTrue(manifest["frozen_before_fresh_holdout"])
        self.assertEqual(manifest["selection"], metrics.loc[list(manifest["models"]), "validation_mae"].idxmin())
        self.assertEqual(manifest["feature_columns"], list(FEATURE_COLUMNS))
        self.assertEqual(len(manifest["models"]), 5 if "lightweight" in manifest else 4)
        with threadpool_limits(limits=2):
            for spec in manifest["models"].values():
                path = OPTIMIZED / spec["artifact"]
                self.assertEqual(sha256(path), spec["sha256"])
                prediction = joblib.load(path).predict(self.inputs.iloc[:10])
                self.assertTrue(np.isfinite(prediction).all() and (prediction >= 0).all())

    def test_lightweight_budget_and_group_isolation(self):
        light = self.manifest.get("lightweight")
        if light is None:
            self.skipTest("The optional lightweight continuation has not run.")
        self.assertLessEqual(light["train_rows"], 20_000)
        self.assertLessEqual(light["configurations"], 5)
        self.assertEqual(light["folds"], 3)
        train, groups = isolate(valid_rows(training_source())[0], self.rows)
        (indices,) = grouped_subsets(groups, [20_000], hard_cap=True)
        self.assertEqual(light["train_rows"], len(indices))
        self.assertEqual(light["groups"], len(set(groups[indices])))
        self.assertFalse(set(groups[indices]) & set(groups[np.setdiff1d(np.arange(len(train)), indices)]))
        self.assertEqual(set(train.iloc[indices]["model"]), set(train["model"]))

    def test_fresh_holdout_decision_and_optional_artifacts(self):
        status = json.loads((OPTIMIZED / "holdout_status.json").read_text(encoding="utf-8"))
        if status["status"] == "insufficient":
            self.assertLess(status["prompt_groups"], MIN_HOLDOUT_GROUPS)
            self.assertFalse(HOLDOUT_CSV.exists())
            return
        self.assertEqual(status["status"], "evaluated")
        self.assertGreaterEqual(status["prompt_groups"], MIN_HOLDOUT_GROUPS)
        holdout = pq.read_table(FRESH_TEST).to_pandas()
        early_test = pq.read_table(RAW_TEST, columns=["sample_id", *IDENTITY]).to_pandas()
        blocked = pd.concat([
            training_source()[IDENTITY], pq.read_table(CLEAN, columns=IDENTITY).to_pandas(),
            early_test[IDENTITY],
        ], ignore_index=True)
        self.assertEqual(len(holdout), status["eligible_rows"])
        self.assertFalse(set(holdout["sample_id"]) & set(early_test["sample_id"]))
        for column in IDENTITY:
            self.assertFalse(set(holdout[column]) & set(blocked[column]))
        self.assertEqual(set(pd.read_csv(HOLDOUT_CSV)["model"]), {
            "original_random_forest", "original_xgboost", self.manifest["selection"],
        })


if __name__ == "__main__":
    unittest.main()
