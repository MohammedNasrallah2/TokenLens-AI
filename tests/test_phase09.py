import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from scripts.collect_live_evaluation import digest
from scripts.evaluate_cloudflare_live import CAP, RULES, SEEDS, WORST_CASE_NEURONS, collect, score
from src.cloudflare_provider import completion_stop
from src.response_markdown import render_response


class Phase09Tests(unittest.TestCase):
    def test_finish_signal_wins_over_cap_heuristic(self):
        for entry, count, expected in [
            ({"finish_reason": "length"}, 900, ("limit", "length")),
            ({"finish_reason": "stop"}, CAP, ("stop", "stop")),
            ({}, CAP, ("cap_hit", None)),
            ({}, 900, ("unknown", None)),
            ({"finish_reason": "other"}, 900, ("unknown", None)),
        ]:
            self.assertEqual(completion_stop(entry, count, CAP), expected)

    def test_markdown_blocks_raw_html_and_links_and_images(self):
        html = render_response("**Text**\n\n<script>alert(1)</script>\n\n"
                               "![image](https://example.test/pixel) [link](https://example.test)")
        self.assertIn("<strong>Text</strong>", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("<a ", html)

    def test_collection_blocks_without_approval_and_quota(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "scripts.evaluate_cloudflare_live.CloudflareLlama.from_env"
        ) as provider:
            path = Path(folder) / "measurements.jsonl"
            for approved, quota in [(False, WORST_CASE_NEURONS), (True, WORST_CASE_NEURONS - 1)]:
                with self.assertRaisesRegex(ValueError, "Explicit approval"):
                    collect({}, path, approved=approved, remaining_neurons=quota, prior_paths=[])
            with patch.dict(os.environ, {"TOKENLENS_CLOUDFLARE_FREE_PLAN": "0"}):
                with self.assertRaisesRegex(ValueError, "Confirm Workers Free"):
                    collect({}, path, approved=True, remaining_neurons=WORST_CASE_NEURONS, prior_paths=[])
            provider.assert_not_called()
            self.assertFalse(path.exists())

    def test_metrics_separate_truncation_and_accounting(self):
        bounds = {"0.8": {"lower": 90, "upper": 110}, "0.9": {"lower": 80, "upper": 120}}
        rows = [{"prompt_id": key, "input_tokens": 50, "prediction": 100, "intervals": {
            "output_mean": bounds, "individual_completion": bounds
        }} for key in ("a", "b")]
        body = {"criteria": RULES, "cap": CAP, "seeds": SEEDS, "prompts": rows}
        plan = {"plan": body, "sha256": digest(body)}
        records = [{
            "plan_sha256": plan["sha256"], "prompt_id": key, "seed": seed,
            "input_tokens": inp, "output_tokens": out, "stop": stop,
        } for key, seed, inp, out, stop in (
            ("a", SEEDS[0], 50, 85, "stop"), ("a", SEEDS[1], 50, 105, "stop"),
            ("b", SEEDS[0], 51, CAP, "cap_hit"), ("b", SEEDS[1], 51, 90, "unknown"),
        )]
        result = score(plan, records)
        self.assertEqual(result["natural_expected_length"]["mae"], 5)
        self.assertAlmostEqual(result["supplemental_percentage_error"]["natural_expected_length"]["mape_pct"], 500 / 95)
        self.assertEqual(result["supplemental_percentage_error"]["natural_individual_length"]["nonzero_actuals"], 2)
        self.assertEqual(result["natural_individual_length"]["coverage_80_pct"], 50)
        self.assertEqual(result["natural_individual_length"]["coverage_90_pct"], 100)
        self.assertEqual(result["likely_cap_hit_pct"], 25)
        self.assertEqual(result["confirmed_truncation_pct"], 0)
        self.assertEqual(result["input_token_deltas"], {0: 2, 1: 2})
        with self.assertRaisesRegex(ValueError, "No complete score"):
            score(plan, records[:-1])


if __name__ == "__main__":
    unittest.main()
