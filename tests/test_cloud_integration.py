import unittest
from decimal import Decimal
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.cloud_provider import FeatherlessMistral, estimate_cost, generation_provider
from src.llm_provider import LocalMistral, ProviderError
from src.predictor import MODEL, ROOT, get_predictor


CATALOG = {
    "id": MODEL, "status": "active", "available_on_current_plan": True,
    "context_length": 4096, "max_completion_tokens": 4096,
    "pricing": {"prompt": "0.0000004", "completion": "0.0000008", "request": "0"},
}


class CloudIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompt = "Describe how a rain garden slows runoff in two sentences."
        cls.forecast = get_predictor().forecast(cls.prompt)

    def test_credentials_and_spend_controls_make_no_requests(self):
        with patch.dict("os.environ", {"FEATHERLESS_API_KEY": "",
                                        "TOKENLENS_GENERATION_PROVIDER": "featherless"}):
            with self.assertRaisesRegex(ProviderError, "FEATHERLESS_API_KEY"):
                generation_provider()
        cloud = FeatherlessMistral("test-placeholder")
        with patch.object(cloud, "_json") as transport, patch.dict(
            "os.environ", {"TOKENLENS_ALLOW_PAID_CLOUD": "0"},
        ):
            with self.assertRaisesRegex(ProviderError, "explicit request"):
                cloud.generate(self.forecast, requested=True)
            with self.assertRaisesRegex(ProviderError, "spending is disabled"):
                cloud.generate(self.forecast, requested=True, paid_approved=True)
            transport.assert_not_called()

    def test_declines_changed_model_price_and_tokenizer_before_completion(self):
        cloud = FeatherlessMistral("test-placeholder")
        with patch.dict("os.environ", {"TOKENLENS_ALLOW_PAID_CLOUD": "1"}):
            for invalid in ({**CATALOG, "id": "mistralai/Mistral-7B-Instruct-v0.2"},
                            {**CATALOG, "available_on_current_plan": False},
                            {**CATALOG, "pricing": {**CATALOG["pricing"], "prompt": "0.01"}}):
                with patch.object(cloud, "_json", return_value=invalid) as transport:
                    with self.assertRaises(ProviderError):
                        cloud.generate(self.forecast, requested=True, paid_approved=True)
                    transport.assert_called_once_with(f"/v1/models/{MODEL}")
            with patch.object(cloud, "_json", side_effect=[CATALOG, {"tokens": [1]}]) as transport:
                with self.assertRaisesRegex(ProviderError, "tokenizer IDs"):
                    cloud.generate(self.forecast, requested=True, paid_approved=True)
                self.assertEqual(transport.call_count, 2)

    def test_exact_raw_request_and_usage_accounting(self):
        cloud = FeatherlessMistral("test-placeholder")
        usage = {"prompt_tokens": self.forecast.input_tokens, "completion_tokens": 4,
                 "total_tokens": self.forecast.input_tokens + 4, "cost": .00002}
        response = {"id": "fixture", "model": MODEL, "usage": usage,
                    "choices": [{"text": "Transport fixture.", "finish_reason": "length"}]}
        tokens = {"tokens": list(self.forecast.token_ids)}
        with patch.dict("os.environ", {"TOKENLENS_ALLOW_PAID_CLOUD": "1"}):
            with patch.object(cloud, "_json", side_effect=[CATALOG, tokens, response]) as transport:
                result = cloud.generate(self.forecast, requested=True, paid_approved=True, max_output=4)
                endpoint, request = transport.call_args.args
                self.assertEqual(endpoint, "/v1/completions")
                self.assertEqual(request["model"], MODEL)
                self.assertEqual(request["prompt"], self.forecast.rendered_prompt)
                self.assertEqual((request["temperature"], request["top_k"], request["top_p"]), (1., 50, 1.))
                self.assertEqual((result.input_tokens, result.output_tokens, result.stop_reason),
                                 (self.forecast.input_tokens, 4, "limit"))
                self.assertTrue(result.comparable_input)
                self.assertEqual(result.provider["usage_cost_usd"], .00002)
            for invalid in ({**response, "usage": {}}, {**response, "model": "different"}):
                with patch.object(cloud, "_json", side_effect=[CATALOG, tokens, invalid]):
                    with self.assertRaises(ProviderError):
                        cloud.generate(self.forecast, requested=True, paid_approved=True)
            drift = {**response, "usage": {**usage, "prompt_tokens": usage["prompt_tokens"] + 1,
                                          "total_tokens": usage["total_tokens"] + 1}}
            with patch.object(cloud, "_json", side_effect=[CATALOG, tokens, drift]):
                result = cloud.generate(self.forecast, requested=True, paid_approved=True)
                self.assertFalse(result.comparable_input)

    def test_local_remains_default_and_cost_estimate(self):
        with patch.dict("os.environ", {"TOKENLENS_GENERATION_PROVIDER": "local"}):
            with patch.object(LocalMistral, "from_env") as local:
                generation_provider()
                local.assert_called_once()
        self.assertEqual(estimate_cost(1000, 1000), Decimal("0.0012"))

    def test_forecast_view_keeps_featherless_forecast_only(self):
        with patch.dict("os.environ", {"TOKENLENS_GENERATION_PROVIDER": "featherless",
                                        "FEATHERLESS_API_KEY": "test-placeholder"}), patch(
            "src.storage.save_forecast", return_value=9,
        ), patch.object(FeatherlessMistral, "_json") as transport:
            app = AppTest.from_file(str(ROOT / "views/forecast.py"), default_timeout=25).run()
            app.text_area[0].set_value(self.prompt)
            app.button(key="predict_tokens").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.button(key="generate_response").disabled)
            self.assertIn("forecast-only", app.info[0].value)
            transport.assert_not_called()


if __name__ == "__main__":
    unittest.main()
