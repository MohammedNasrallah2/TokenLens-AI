import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.llm_provider import LocalMistral, ProviderError
from src.predictor import MODEL, REVISION, ROOT, file_sha256, get_predictor
from src.storage import prediction_error, save_forecast, save_generation


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompt = "Describe why some autumn leaves change color in one sentence."
        cls.forecast = get_predictor().forecast(cls.prompt)

    def test_offline_forecast_and_intervals(self):
        forecast = self.forecast
        self.assertEqual(forecast.rendered_prompt, f"<s>[INST] {self.prompt}[/INST]")
        self.assertEqual(forecast, get_predictor().forecast(self.prompt))
        self.assertGreater(forecast.input_tokens, 0)
        for intervals in forecast.intervals.values():
            self.assertGreaterEqual(intervals["0.8"]["lower"], 0)
            self.assertLessEqual(intervals["0.9"]["lower"], intervals["0.8"]["lower"])
            self.assertGreaterEqual(intervals["0.9"]["upper"], intervals["0.8"]["upper"])
        for prompt in ("   ", "[INST] internal marker", " word" * 3000):
            with self.assertRaises(ValueError):
                get_predictor().forecast(prompt)

    def test_provider_requires_opt_in_identity_and_matching_tokens(self):
        with TemporaryDirectory(dir=ROOT / "data/processed") as directory:
            weights = Path(directory) / "fixture.gguf"
            weights.write_bytes(b"unit-test fixture; no model weights")
            settings = {"source_model": MODEL, "source_revision": REVISION, "gguf": str(weights),
                        "gguf_sha256": file_sha256(weights), "quantization": "fixture"}
            with self.assertRaises(ProviderError):
                LocalMistral({**settings, "base_url": "http://example.com:8080"})
            provider = LocalMistral(settings)
            props = {"model_path": str(weights), "build_info": "fixture",
                     "default_generation_settings": {"n_ctx": 4096}}
            with patch.object(provider, "_json") as request:
                with self.assertRaisesRegex(ProviderError, "explicit"):
                    provider.generate(self.forecast)
                request.assert_not_called()
                request.side_effect = [props, {"tokens": [1]}]
                with self.assertRaisesRegex(ProviderError, "tokenizer"):
                    provider.generate(self.forecast, requested=True)
                self.assertEqual(request.call_count, 2)
            with patch.object(provider, "_json", side_effect=[
                props, {"tokens": list(self.forecast.token_ids)},
                {"content": "Transport fixture.", "tokens_evaluated": self.forecast.input_tokens,
                 "tokens": [10, 11, 12, 13], "stop_type": "eos", "truncated": False},
            ]) as request:
                generation = provider.generate(self.forecast, requested=True, max_output=16)
                self.assertEqual(request.call_args.args[0], "/completion")
                self.assertEqual(request.call_args.args[1]["prompt"], list(self.forecast.token_ids))
                self.assertTrue(generation.comparable_input)
            with patch.object(provider, "_json", return_value={**props, "model_path": str(weights) + ".other"}):
                with self.assertRaisesRegex(ProviderError, "GGUF"):
                    provider.verify()
            db = Path(directory) / "test.sqlite3"
            key = save_forecast(self.forecast, db)
            absolute, percentage = save_generation(key, generation, db)
            self.assertEqual((absolute, percentage), prediction_error(self.forecast.expected, 4))
            self.assertEqual(prediction_error(7, 0), (7, None))
            with self.assertRaises(ValueError):
                save_generation(key + 1, generation, db)
            with closing(sqlite3.connect(db)) as connection:
                self.assertEqual(connection.execute(
                    "SELECT forecast_id, input_tokens, output_tokens FROM generations"
                ).fetchall(), [(key, self.forecast.input_tokens, 4)])

    def test_forecast_view_fails_closed_without_provider(self):
        with patch("src.storage.save_forecast", return_value=1), patch.dict(
            "os.environ", {"TOKENLENS_LLAMA_CONFIG": "", "TOKENLENS_GENERATION_PROVIDER": "local"},
        ):
            page = AppTest.from_file(str(ROOT / "views/forecast.py"), default_timeout=25).run()
            self.assertFalse(page.exception)
            page.text_area[0].set_value(self.prompt)
            page.button(key="predict_tokens").click().run()
            self.assertFalse(page.exception)
            self.assertIn("Expected output tokens", [metric.label for metric in page.metric])
            self.assertFalse(page.error)
            self.assertTrue(page.button(key="generate_response").disabled)
            page.checkbox[0].check().run()
            page.button(key="generate_response").click().run()
            self.assertIn("Local generation is unavailable", page.error[0].value)


if __name__ == "__main__":
    unittest.main()
