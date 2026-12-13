import unittest
from copy import deepcopy

import numpy as np
import pandas as pd

from scripts.analyze_reliability import development_predictions, frozen_model, interval_summary, partition_intervals
from scripts.collect_live_evaluation import CRITERIA, digest, reject_overlap, score
from src.prediction_intervals import apply_intervals, calibrate, group_radius


class ReliabilityTests(unittest.TestCase):
    def test_adjusted_group_quantile_and_fallback(self):
        self.assertEqual(group_radius(range(1, 11), .8), 9)
        rows = pd.DataFrame({"group": range(12), "model": ["known"] * 12,
                             "absolute_error": np.arange(12)})
        fitted = calibrate(rows, min_model_groups=12)
        observations = pd.DataFrame({"model": ["known", "unseen"], "prediction": [1., 1.],
                                     "actual": [0., 100.]})
        intervals = apply_intervals(observations, fitted, .9)
        self.assertEqual(intervals["pooled_fallback"].tolist(), [False, True])
        self.assertEqual(intervals["lower"].tolist(), [0., 0.])
        self.assertEqual(intervals["covered"].tolist(), [True, False])

    def test_development_split_and_interval_outputs(self):
        frame, _ = development_predictions()
        self.assertEqual(frame["model"].nunique(), 13)
        calibration, assessment = partition_intervals(frame)
        for field in ("group", "prompt_id", "prompt_text"):
            self.assertFalse(set(calibration[field]) & set(assessment[field]))
        _, evaluated = interval_summary(calibration, assessment)
        overall = evaluated[evaluated["scope"].eq("overall")]
        self.assertEqual(len(overall), 4)
        self.assertTrue(overall["coverage_pct"].between(0, 100).all())
        for _, levels in overall.groupby("target"):
            ordered = levels.sort_values("nominal_level")
            self.assertTrue(ordered["mean_width"].is_monotonic_increasing)
            self.assertTrue(ordered["coverage_pct"].is_monotonic_increasing)

    def test_overlap_checks_id_and_formatted_text(self):
        row = {"prompt_id": "new", "prompt_text": "new text", "formatted_prompt": "rendered text"}
        for seen in ({"prompt_id": "new", "prompt_text": "other"},
                     {"prompt_id": "old", "prompt_text": " rendered text "}):
            with self.assertRaisesRegex(ValueError, "overlap"):
                reject_overlap([row], [seen])
        with self.assertRaisesRegex(ValueError, "repeats"):
            reject_overlap([row, row], [])

    def test_offline_score_requires_frozen_contract_and_all_repeats(self):
        contract = {"repeat_count": 2, "seed_base": 42, "generation": {"max_new_tokens": 100}}
        body = {"contract": contract, "criteria": CRITERIA, "contract_sha256": digest(contract),
                "model_sha256": frozen_model()[1], "prompts": [
                    {"prompt_id": "fixture", "input_tokens": 12,
                     "formatted_prompt": "Fixture prompt.", "prediction": 15.},
                ]}
        plan = {"plan": body, "sha256": digest(body)}
        rows = [{"prompt_id": "fixture", "repeat": repeat, "seed": 41 + repeat,
                 "plan_sha256": plan["sha256"], "contract_sha256": digest(contract),
                 "formatted_prompt_sha256": digest("Fixture prompt."), "input_tokens": 12,
                 "output_tokens": length, "response_text": "Fixture response."}
                for repeat, length in ((1, 10), (2, 20))]
        result = score(plan, rows)
        self.assertEqual(result["expected_output_length"]["mae"], 0)
        self.assertEqual(result["individual_response_length"]["mae"], 5)
        with self.assertRaisesRegex(ValueError, "Every planned"):
            score(plan, rows[:1])
        changed = deepcopy(plan)
        changed["plan"]["contract"]["seed_base"] = 43
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            score(changed, rows)


if __name__ == "__main__":
    unittest.main()
