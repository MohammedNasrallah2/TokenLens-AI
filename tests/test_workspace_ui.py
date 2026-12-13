import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.llm_provider import Generation
from src.predictor import LLAMA_LABEL, ROOT, get_predictor
from src.storage import database, read_analytics, save_forecast, save_generation


class WorkspaceUITests(unittest.TestCase):
    def test_blank_prompt_is_rejected_before_loading_predictor(self):
        with patch("src.predictor.get_predictor") as predictor:
            page = AppTest.from_file(str(ROOT / "views/forecast.py"), default_timeout=30).run()
            page.text_area[0].set_value("   ")
            page.button(key="predict_tokens").click().run()
            self.assertEqual(page.error[0].value, "Enter a prompt before predicting.")
            predictor.assert_not_called()

    def test_navigation_and_empty_analytics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.sqlite3"
            with patch("src.storage.read_analytics", side_effect=lambda: read_analytics(path)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.button(key="get_started").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox[0].label, "Model")
                app.button(key="forecast_analytics").click().run()
                self.assertFalse(app.exception)
                self.assertIn("No measured generations", app.info[0].value)
                self.assertEqual(len(app.dataframe[0].value), 6)
                app.button(key="analytics_forecast").click().run()
                self.assertEqual(app.text_area[0].label, "Prompt")
                app.button(key="forecast_home").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.button(key="get_started").label, "Get Started")
                self.assertFalse(path.exists())

    def test_cloudflare_approval_and_history(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "TOKENLENS_GENERATION_PROVIDER": "cloudflare", "TOKENLENS_CLOUDFLARE_FREE_PLAN": "0",
            "CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": "fixture-token",
        }):
            path = Path(folder) / "measurements.sqlite3"
            forecast = get_predictor(LLAMA_LABEL).forecast("Explain why the sky is blue.")
            generation = Generation("**Transport fixture.**", forecast.input_tokens, 20, 0.43, "stop", True, {})
            with patch("src.storage.save_forecast", side_effect=lambda f: save_forecast(f, path)), patch(
                "src.storage.save_generation", side_effect=lambda i, g: save_generation(i, g, path),
            ), patch("src.storage.read_analytics", side_effect=lambda: read_analytics(path)), patch(
                "src.cloud_provider.generation_provider",
            ) as provider:
                provider.return_value.generate.return_value = generation
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.button(key="get_started").click().run()
                self.assertEqual(app.selectbox[0].value, LLAMA_LABEL)
                app.text_area[0].set_value(forecast.prompt)
                app.button(key="predict_tokens").click().run()
                self.assertTrue(app.checkbox[0].disabled)
                self.assertTrue(app.button(key="generate_response").disabled)
                provider.assert_not_called()

                os.environ["TOKENLENS_CLOUDFLARE_FREE_PLAN"] = "1"
                app.run()
                self.assertFalse(app.checkbox[0].value)
                app.checkbox[0].check().run()
                app.number_input[0].set_value(128).run()
                self.assertFalse(app.checkbox[0].value)
                self.assertTrue(app.button(key="generate_response").disabled)
                app.checkbox[0].check().run()
                app.button(key="generate_response").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("<strong>Transport fixture.</strong>" in element.proto.body
                                    for element in app.get("html")))
                provider.assert_called_once_with(name="cloudflare")
                provider.return_value.generate.assert_called_once_with(
                    forecast, requested=True, max_output=128, cloud_approved=True,
                )
                self.assertEqual(len(app.get("vega_lite_chart")), 1)
                app.button(key="forecast_analytics").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("vega_lite_chart")), 1)
                metrics = {metric.label: metric.value for metric in app.metric}
                self.assertEqual(metrics["Total requests"], "1")
                self.assertEqual(metrics["Total measured tokens"], str(forecast.input_tokens + 20))
                app.button(key="analytics_home").click().run()
                self.assertEqual(app.button(key="get_started").label, "Get Started")

    def test_shared_pipeline_and_analytics_error_filter(self):
        mistral = get_predictor()
        llama = get_predictor(LLAMA_LABEL)
        self.assertIs(mistral.pipeline, llama.pipeline)
        forecast = llama.forecast("Explain why the sky is blue.")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.sqlite3"
            key = save_forecast(forecast, path)
            save_generation(key, Generation("", 43, 5, 1, "limit", True, {}), path)
            save_generation(key, Generation("", 42, 6, 1, "unknown", False, {}), path)
            save_generation(key, Generation("", 43, 20, 1, "stop", True, {}), path)
            summary, history = read_analytics(path)
            self.assertEqual(summary["error_count"], 1)
            self.assertAlmostEqual(summary["mae"], abs(forecast.expected - 20))
            self.assertEqual(len(history), 3)
            self.assertEqual(history[1][6:9], (-1, 43, 42))
            with database(path) as connection:
                delta, = connection.execute("""
                    SELECT json_extract(provider_json, '$.input_token_delta')
                    FROM generations WHERE input_tokens = 42
                """).fetchone()
            self.assertEqual(delta, -1)

    def test_live_pilot_is_separate_from_sqlite_history(self):
        pilot = {
            "prompts": 5, "completed": 10, "eligible_means": 0, "eligible_responses": 0,
            "diagnostic": {"observations": 10, "mae": 242.56, "rmse": 283.18,
                           "median_absolute_error": 251.57, "coverage_80_pct": 80, "coverage_90_pct": 100},
            "confirmed_truncation_pct": 0, "likely_cap_hit_pct": 0,
            "unconfirmed_stop_pct": 100, "tokenizer_mismatch_pct": 100,
        }
        with tempfile.TemporaryDirectory() as folder, patch(
            "src.storage.read_analytics", return_value=read_analytics(Path(folder) / "empty.sqlite3")
        ), patch("src.live_summary.read_pilot_summary", return_value=pilot):
            page = AppTest.from_file(str(ROOT / "views/analytics.py"), default_timeout=30).run()
            self.assertFalse(page.exception)
            metrics = {metric.label: metric.value for metric in page.metric}
            self.assertEqual(metrics["Total requests"], "0")
            self.assertEqual(metrics["Natural-length MAE"], "Unavailable")
            self.assertEqual(metrics["Diagnostic MAE"], "242.56 tokens")


if __name__ == "__main__":
    unittest.main()
