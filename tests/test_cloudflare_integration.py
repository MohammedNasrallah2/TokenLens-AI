import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from streamlit.testing.v1 import AppTest

from scripts.smoke_test_integration import main as smoke_main
from src.cloud_provider import generation_provider
from src.cloudflare_provider import MODEL_ID, CloudflareLlama
from src.llm_provider import ProviderError
from src.predictor import LLAMA_DIR, LLAMA_LABEL, LLAMA_SETTINGS, ROOT, Forecast, get_predictor
from src.storage import database, save_forecast, save_generation


class CloudflareTests(unittest.TestCase):
    def setUp(self):
        self.forecast = Forecast("sample", "formatted sample", (1, 2), 7.5, {}, "frozen", "calibration", LLAMA_LABEL)
        self.account = "a" * 32
        self.provider = CloudflareLlama(self.account, "fixture-token")
        self.usage = {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}

    def response(self):
        body = {"success": True, "result": {"response": "example", "usage": self.usage}}
        return io.BytesIO(json.dumps(body).encode())

    def test_smoke_check_uses_account_catalog_and_hides_credentials(self):
        env = {"TOKENLENS_GENERATION_PROVIDER": "cloudflare",
               "CLOUDFLARE_ACCOUNT_ID": self.account, "CLOUDFLARE_API_TOKEN": "fixture-token"}
        output = io.StringIO()
        opener = self.provider.opener
        body = {"success": True, "result": [{"name": MODEL_ID}], "messages": ["fixture-token"]}
        with patch.dict(os.environ, env, clear=True), patch("sys.argv", ["smoke", "--check-cloud"]), \
                patch("src.cloudflare_provider.build_opener", return_value=opener), \
                patch.object(opener, "open", return_value=io.BytesIO(json.dumps(body).encode())) as send, \
                redirect_stdout(output):
            self.assertEqual(smoke_main(), 0)
        send.assert_called_once()
        request = send.call_args.args[0]
        self.assertEqual(request.get_method(), "GET")
        self.assertIn(f"/accounts/{self.account}/ai/models/search?", request.full_url)
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture-token")
        self.assertIsNone(request.data)
        self.assertNotIn("fixture-token", output.getvalue())
        self.assertNotIn(self.account, output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["model"], MODEL_ID)

    def test_smoke_check_legacy_default_and_local_rejection(self):
        with patch("sys.argv", ["smoke", "--check-cloud"]), redirect_stdout(io.StringIO()):
            with patch.dict(os.environ, {}, clear=True), \
                    patch("src.cloud_provider.FeatherlessMistral.from_env") as featherless:
                featherless.return_value.verify.return_value = {}
                self.assertEqual(smoke_main(), 0)
                featherless.return_value.verify.assert_called_once()
            with patch.dict(os.environ, {"TOKENLENS_GENERATION_PROVIDER": "local"}), \
                    patch("src.cloud_provider.LocalMistral.from_env") as local:
                self.assertEqual(smoke_main(), 1)
                local.assert_not_called()

    @patch.dict(os.environ, {"TOKENLENS_CLOUDFLARE_FREE_PLAN": "1"})
    def test_raw_request_and_storage(self):
        with patch.object(self.provider.opener, "open", return_value=self.response()) as send:
            result = self.provider.generate(self.forecast, requested=True, cloud_approved=True, max_output=4)
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, f"https://api.cloudflare.com/client/v4/accounts/{self.account}/ai/run/{MODEL_ID}")
        self.assertEqual(json.loads(request.data), {
            "prompt": self.forecast.rendered_prompt, "raw": True, "stream": False,
            "temperature": 0.6, "top_k": 50, "top_p": 0.9, "max_tokens": 4, "seed": 42,
        })
        self.assertEqual((result.input_tokens, result.output_tokens, result.stop_reason), (2, 4, "cap_hit"))
        self.assertTrue(result.comparable_input)
        self.assertGreaterEqual(result.seconds, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            forecast_id = save_forecast(self.forecast, path=path)
            self.assertEqual(save_generation(forecast_id, result, path=path), (3.5, 87.5))
            with database(path) as connection:
                provenance = json.loads(connection.execute("SELECT provenance_json FROM forecasts").fetchone()[0])
                tokens = connection.execute("SELECT input_tokens, output_tokens FROM generations").fetchone()
            self.assertEqual(provenance["castillo_model"], LLAMA_LABEL)
            self.assertEqual(provenance["settings"], LLAMA_SETTINGS)
            self.assertEqual(tokens, (2, 4))

    def test_invalid_requests_never_send(self):
        consent = {"requested": True, "cloud_approved": True}
        with patch.object(self.provider.opener, "open") as send:
            with patch.dict(os.environ, {"TOKENLENS_CLOUDFLARE_FREE_PLAN": "0"}):
                with self.assertRaisesRegex(ProviderError, "Workers Free"):
                    self.provider.generate(self.forecast, **consent)
            with patch.dict(os.environ, {"TOKENLENS_CLOUDFLARE_FREE_PLAN": "1"}):
                for options, message in [
                    ({"requested": True}, "approve"),
                    ({**consent, "settings": {**LLAMA_SETTINGS, "top_k": 51}}, "top_k"),
                    ({**consent, "settings": {**LLAMA_SETTINGS, "top_k": 49}}, "fixed Llama"),
                    ({**consent, "seed": 0}, "seed"),
                    ({**consent, "max_output": 1025}, "cap"),
                ]:
                    with self.subTest(options=options), self.assertRaisesRegex(ProviderError, message):
                        self.provider.generate(self.forecast, **options)
            send.assert_not_called()

    @patch.dict(os.environ, {"TOKENLENS_CLOUDFLARE_FREE_PLAN": "1"})
    def test_usage_mismatch_missing_usage_and_quota(self):
        consent = {"requested": True, "cloud_approved": True}
        self.usage.update(prompt_tokens=3, total_tokens=7)
        with patch.object(self.provider.opener, "open", return_value=self.response()):
            response = self.provider.generate(self.forecast, **consent)
            self.assertFalse(response.comparable_input)
            self.assertEqual(response.provider["input_token_delta"], 1)
            self.assertEqual(response.provider["provider_finish_state"], "missing")
        del self.usage["completion_tokens"]
        with patch.object(self.provider.opener, "open", return_value=self.response()):
            with self.assertRaisesRegex(ProviderError, "token usage"):
                self.provider.generate(self.forecast, **consent)
        error = HTTPError(self.provider.endpoint, 429, "quota", {}, None)
        with patch.object(self.provider.opener, "open", side_effect=error) as send:
            with self.assertRaisesRegex(ProviderError, "quota"):
                self.provider.generate(self.forecast, **consent)
            send.assert_called_once()

    @patch.dict(os.environ, {"TOKENLENS_CLOUDFLARE_FREE_PLAN": "1"})
    def test_finish_metadata_keeps_only_allowlisted_values(self):
        for reason, expected, state in (
            ("length", "limit", "recognized"),
            ("stop", "stop", "recognized"),
            ("unexpected private text", "unknown", "unrecognized"),
        ):
            envelope = {"success": True, "result": {
                "response": "example", "usage": self.usage, "finish_reason": reason,
            }}
            with patch.object(self.provider.opener, "open", return_value=io.BytesIO(json.dumps(envelope).encode())):
                response = self.provider.generate(self.forecast, requested=True, cloud_approved=True)
            self.assertEqual(response.stop_reason, expected)
            self.assertEqual(response.provider["provider_finish_state"], state)
            self.assertEqual(response.provider["provider_finish_reason"], reason if state == "recognized" else None)

    @patch.dict(os.environ, {"TOKENLENS_GENERATION_PROVIDER": "cloudflare",
                            "CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": ""})
    def test_no_fallback_on_absent_credentials(self):
        with self.assertRaisesRegex(ProviderError, "CLOUDFLARE_API_TOKEN"):
            generation_provider()

    @unittest.skipUnless((LLAMA_DIR / "tokenizer.json").is_file(), "Prepare the pinned Llama tokenizer first.")
    def test_real_forecast_without_network(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network call")):
            predictor = get_predictor(LLAMA_LABEL)
            forecast = predictor.forecast("Explain why the sky is blue.")
        self.assertEqual(forecast.input_tokens, 43)
        self.assertIn("Today Date: 26 Jul 2024", forecast.rendered_prompt)
        self.assertTrue(forecast.rendered_prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n"))
        self.assertGreaterEqual(forecast.expected, 0)
        self.assertEqual(set(forecast.intervals), {"output_mean", "individual_completion"})

    @unittest.skipUnless((LLAMA_DIR / "tokenizer.json").is_file(), "Prepare the pinned Llama tokenizer first.")
    @patch.dict(os.environ, {"TOKENLENS_GENERATION_PROVIDER": "cloudflare", "CLOUDFLARE_API_TOKEN": ""})
    def test_forecast_view_runs_without_cloud_credentials(self):
        with patch("src.storage.save_forecast", return_value=9), patch("src.cloudflare_provider.CloudflareLlama.from_env") as provider:
            app = AppTest.from_file(str(ROOT / "views/forecast.py"), default_timeout=25).run()
            app.text_area[0].set_value("Explain why the sky is blue.")
            app.button(key="predict_tokens").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Expected output tokens", [metric.label for metric in app.metric])
            self.assertFalse(app.checkbox[0].value)
            provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
