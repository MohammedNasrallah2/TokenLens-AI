"""Explicitly authorized Featherless requests for the exact Mistral v0.3 ID."""

import json
import math
import os
from decimal import Decimal, InvalidOperation
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.cloudflare_provider import CloudflareLlama
from src.llm_provider import Generation, LocalMistral, NoRedirect, ProviderError
from src.predictor import MODEL, SETTINGS


API = "https://api.featherless.ai"
INPUT_RATE = Decimal("0.0000004")
OUTPUT_RATE = Decimal("0.0000008")


def generation_provider_name(*, default="local"):
    name = os.environ.get("TOKENLENS_GENERATION_PROVIDER", default).strip().lower()
    if name not in ("local", "featherless", "cloudflare"):
        raise ProviderError("Choose local, featherless, or cloudflare for TOKENLENS_GENERATION_PROVIDER.")
    return name


def estimate_cost(input_tokens, output_tokens):
    """Estimate USD at the published uncached rates, before plan fees."""
    return input_tokens * INPUT_RATE + output_tokens * OUTPUT_RATE


class FeatherlessMistral:
    def __init__(self, api_key):
        if not api_key or not api_key.strip():
            raise ProviderError("Set FEATHERLESS_API_KEY in the environment.")
        self._api_key = api_key.strip()
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("FEATHERLESS_API_KEY"))

    def _json(self, endpoint, payload=None, timeout=15):
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json",
                   "Content-Type": "application/json", "X-Title": "TokenLens AI"}
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        try:
            with self.opener.open(Request(API + endpoint, data=data, headers=headers),
                                  timeout=timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            status = error.code
            error.close()
            raise ProviderError(f"Featherless returned HTTP {status}. Check account access or service status.") from None
        except (URLError, OSError, ValueError) as error:
            raise ProviderError("Featherless request failed. Review the account log before retrying.") from None
        if not isinstance(result, dict):
            raise ProviderError("Unexpected Featherless response format.")
        return result

    def verify(self):
        """Authenticate a metadata GET without submitting a prompt."""
        model = self._json(f"/v1/models/{MODEL}")
        if (model.get("id") != MODEL or model.get("status") != "active"
                or model.get("available_on_current_plan") is not True):
            raise ProviderError("Featherless did not confirm active access to the exact model on this plan.")
        context, maximum = model.get("context_length"), model.get("max_completion_tokens")
        if type(context) is not int or context < 1 or type(maximum) is not int or maximum < 1:
            raise ProviderError("Featherless did not report valid model limits.")
        try:
            pricing = model["pricing"]
            rates = [Decimal(pricing[key]) for key in ("prompt", "completion", "request")]
            if any(not rate.is_finite() or rate < 0 or rate > allowed
                   for rate, allowed in zip(rates, (INPUT_RATE, OUTPUT_RATE, 0), strict=True)):
                raise ValueError
        except (InvalidOperation, ValueError, TypeError, KeyError):
            raise ProviderError("Featherless pricing could not be verified within the quoted rates.") from None
        return {"runtime": "Featherless", "endpoint": "/v1/completions", "source_model": MODEL,
                "source_revision": None, "context": context, "max_completion_tokens": maximum,
                "usd_per_input_token": str(rates[0]), "usd_per_output_token": str(rates[1])}

    def generate(self, forecast, *, requested=False, paid_approved=False, max_output=256, seed=42):
        if requested is not True or paid_approved is not True:
            raise ProviderError("Cloud generation requires an explicit request and charge approval.")
        if os.environ.get("TOKENLENS_ALLOW_PAID_CLOUD") != "1":
            raise ProviderError("Cloud spending is disabled. Enable it only after reviewing your provider plan.")
        if type(max_output) is not int or not 1 <= max_output <= 1024 or type(seed) is not int or seed < 0:
            raise ProviderError("Use a 1–1,024 token generation limit and a nonnegative integer seed.")
        provider = self.verify()
        if (forecast.input_tokens + max_output > provider["context"]
                or max_output > provider["max_completion_tokens"]):
            raise ProviderError("The prompt plus output cap exceeds Featherless model limits.")
        cloud_tokens = self._json("/v1/tokenize", {
            "model": MODEL, "text": forecast.rendered_prompt,
        }).get("tokens")
        if (not isinstance(cloud_tokens, list) or any(type(token) is not int for token in cloud_tokens)
                or cloud_tokens != list(forecast.token_ids)):
            raise ProviderError("Featherless tokenizer IDs differ from the pinned Mistral tokenizer.")

        start = perf_counter()
        result = self._json("/v1/completions", {
            "model": MODEL, "prompt": forecast.rendered_prompt,
            "temperature": SETTINGS["temp"], "top_k": SETTINGS["top_k"], "top_p": SETTINGS["top_p"],
            "max_tokens": max_output, "seed": seed, "min_p": 0,
            "frequency_penalty": 0, "presence_penalty": 0, "repetition_penalty": 1,
            "stream": False,
        }, timeout=120)
        elapsed = perf_counter() - start
        if result.get("model") != MODEL:
            raise ProviderError("Featherless did not confirm the exact requested model in its response.")
        try:
            usage = result["usage"]
            actual_input, actual_output = usage["prompt_tokens"], usage["completion_tokens"]
            choice, = result["choices"]
            content, reason = choice["text"], choice["finish_reason"]
            if (type(actual_input) is not int or actual_input < 1
                    or type(actual_output) is not int or not 0 <= actual_output <= max_output
                    or not isinstance(content, str) or reason not in ("stop", "length")
                    or usage.get("total_tokens", actual_input + actual_output) != actual_input + actual_output):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ProviderError("Featherless did not return valid completion text and token usage.") from None
        cost = usage.get("cost")
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            cost = None
        return Generation(content, actual_input, actual_output, elapsed,
                          "limit" if reason == "length" else "stop",
                          actual_input == forecast.input_tokens,
                          {**provider, "seed": seed, "max_output": max_output,
                           "provider_finish_reason": reason, "provider_finish_state": "recognized",
                           "tokenizer_preflight_matched": True, "usage_cost_usd": cost,
                           "request_id": result.get("id")})


def generation_provider(*, default="local", cloud_only=False, name=None):
    if name is None:
        name = generation_provider_name(default=default)
    if cloud_only and name == "local":
        raise ProviderError("Choose cloudflare or featherless for --check-cloud.")
    if name == "featherless":
        return FeatherlessMistral.from_env()
    if name == "cloudflare":
        return CloudflareLlama.from_env()
    if name == "local":
        return LocalMistral.from_env()
    raise ProviderError("Unknown generation provider.")
