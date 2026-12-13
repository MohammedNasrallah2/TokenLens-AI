"""Opt-in Cloudflare Workers Free generation for CASTILLO's Llama 3.3 profile."""

import json
import os
import re
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from src.llm_provider import Generation, NoRedirect, ProviderError
from src.predictor import LLAMA_LABEL, LLAMA_MODEL, LLAMA_SETTINGS


MODEL_ID = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
API = "https://api.cloudflare.com/client/v4"
CONTEXT_TOKENS = 24_000


def usage_count(value, minimum, maximum):
    if type(value) not in (int, float) or not minimum <= value <= maximum or value != int(value):
        raise ValueError("Invalid token count")
    return int(value)


def completion_stop(result, output_tokens, cap):
    """Prefer a recognized provider finish signal and qualify cap-only evidence."""
    reason = result.get("finish_reason")
    if reason in ("length", "max_tokens"):
        return "limit", reason
    if reason in ("stop", "eos", "end_turn"):
        return "stop", reason
    return ("cap_hit" if output_tokens == cap else "unknown"), None


class CloudflareLlama:
    def __init__(self, account_id, api_token):
        if not re.fullmatch(r"[0-9a-fA-F]{32}", account_id or ""):
            raise ProviderError("Set a valid CLOUDFLARE_ACCOUNT_ID in the environment.")
        if not api_token or not re.fullmatch(r"[A-Za-z0-9_-]+", api_token):
            raise ProviderError("Set a valid CLOUDFLARE_API_TOKEN in the environment.")
        self._ai_endpoint = f"{API}/accounts/{account_id}/ai"
        self.endpoint = f"{self._ai_endpoint}/run/{MODEL_ID}"
        self._api_token = api_token
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    @classmethod
    def from_env(cls):
        return cls(os.getenv("CLOUDFLARE_ACCOUNT_ID"), os.getenv("CLOUDFLARE_API_TOKEN"))

    def verify(self):
        """Check account-scoped catalog access without calling inference."""
        query = urlencode({"search": MODEL_ID.rsplit("/", 1)[-1]})
        request = Request(f"{self._ai_endpoint}/models/search?{query}",
                          headers={"Authorization": f"Bearer {self._api_token}", "Accept": "application/json"})
        try:
            with self.opener.open(request, timeout=15) as response:
                envelope = json.load(response)
        except HTTPError as error:
            status = error.code
            error.close()
            raise ProviderError(f"Cloudflare catalog returned HTTP {status}. Check the account ID and token permissions.") from None
        except (URLError, OSError, ValueError):
            raise ProviderError("Cloudflare catalog request failed.") from None
        if not isinstance(envelope, dict) or envelope.get("success") is not True:
            raise ProviderError("Cloudflare did not confirm authenticated catalog access.")
        models = envelope.get("result")
        if not isinstance(models, list) or not any(
            isinstance(model, dict) and model.get("name") == MODEL_ID for model in models
        ):
            raise ProviderError("The Cloudflare catalog did not return the exact configured model.")
        return {"provider": "Cloudflare Workers AI", "model": MODEL_ID,
                "catalog_access": "verified", "inference_tested": False}

    def generate(self, forecast, *, requested=False, cloud_approved=False,
                 max_output=256, seed=42, settings=None):
        if requested is not True or cloud_approved is not True:
            raise ProviderError("Explicitly request generation and approve sending this prompt to Cloudflare.")
        if os.getenv("TOKENLENS_CLOUDFLARE_FREE_PLAN") != "1":
            raise ProviderError("Confirm this account is on Workers Free before enabling Cloudflare generation.")
        if forecast.model_label != LLAMA_LABEL:
            raise ProviderError("Create a Llama 3.3 forecast before requesting Cloudflare generation.")
        settings = LLAMA_SETTINGS if settings is None else settings
        top_k = settings.get("top_k")
        if type(top_k) is not int or not 1 <= top_k <= 50:
            raise ProviderError("Cloudflare top_k must be an integer from 1 through 50.")
        if settings != LLAMA_SETTINGS:
            raise ProviderError("Use the forecast's fixed Llama settings: temperature 0.6, top_k 50, top_p 0.9.")
        if type(max_output) is not int or not 1 <= max_output <= 1024:
            raise ProviderError("Use a generation cap from 1 through 1,024 tokens.")
        if type(seed) is not int or not 1 <= seed <= 9_999_999_999:
            raise ProviderError("Use an integer Cloudflare seed from 1 through 9,999,999,999.")
        if forecast.input_tokens + max_output > CONTEXT_TOKENS:
            raise ProviderError("The formatted prompt plus output cap exceeds the Cloudflare context limit.")

        payload = {"prompt": forecast.rendered_prompt, "raw": True, "stream": False,
                   "temperature": settings["temp"], "top_k": top_k, "top_p": settings["top_p"],
                   "max_tokens": max_output, "seed": seed}
        headers = {"Authorization": f"Bearer {self._api_token}", "Content-Type": "application/json",
                   "Accept": "application/json"}
        request = Request(self.endpoint, data=json.dumps(payload, allow_nan=False).encode(), headers=headers)
        start = perf_counter()
        try:
            with self.opener.open(request, timeout=120) as response:
                envelope = json.load(response)
        except HTTPError as error:
            status = error.code
            error.close()
            if status == 429:
                raise ProviderError("Cloudflare rate limit or free quota reached. Check Workers AI usage.") from None
            raise ProviderError(f"Cloudflare returned HTTP {status}. Check Workers AI access and quota.") from None
        except (URLError, OSError, ValueError):
            raise ProviderError("Cloudflare request failed. Check account usage before retrying.") from None
        elapsed = perf_counter() - start

        try:
            if envelope["success"] is not True:
                raise ValueError
            result = envelope["result"]
            content, usage = result["response"], result["usage"]
            actual_input = usage_count(usage["prompt_tokens"], 1, CONTEXT_TOKENS)
            actual_output = usage_count(usage["completion_tokens"], 0, max_output)
            total = actual_input + actual_output
            if not isinstance(content, str) or usage_count(usage["total_tokens"], 1, CONTEXT_TOKENS) != total:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ProviderError("Cloudflare did not return valid response text and token usage.") from None

        stop, finish = completion_stop(result, actual_output, max_output)
        finish_state = "recognized" if finish else (
            "unrecognized" if "finish_reason" in result and result["finish_reason"] is not None else "missing"
        )
        return Generation(
            content, actual_input, actual_output, elapsed, stop,
            actual_input == forecast.input_tokens,
            {"runtime": "Cloudflare Workers AI", "model_id": MODEL_ID, "source_model": LLAMA_MODEL,
             "source_revision": None, "quantization": "FP8", "raw": True, "settings": settings,
             "seed": seed, "max_output": max_output, "total_tokens": total,
             "provider_finish_reason": finish,
             "provider_finish_state": finish_state,
             "input_token_delta": actual_input - forecast.input_tokens,
             "plan_confirmation": "operator-confirmed Workers Free"},
        )
