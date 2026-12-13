"""Opt-in local llama.cpp inference for the exact Mistral v0.3 checkpoint."""

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from src.predictor import MODEL, REVISION, SETTINGS, file_sha256


class ProviderError(RuntimeError):
    """Local provider unavailable or failed a compatibility check."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float
    stop_reason: str
    comparable_input: bool
    provider: dict


@lru_cache(maxsize=2)
def checked_hash(path, size, modified_ns):
    # Stat fields invalidate the cached digest if the local GGUF changes.
    return file_sha256(path)


class LocalMistral:
    def __init__(self, config):
        url = urlsplit(config.get("base_url", "http://127.0.0.1:8080"))
        if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1")
                or url.username or url.password or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ProviderError("Set a loopback HTTP origin for llama.cpp.")
        if config.get("source_model") != MODEL or config.get("source_revision") != REVISION:
            raise ProviderError("Configure an exact conversion of the pinned Mistral v0.3 checkpoint.")
        self.path = Path(config["gguf"])
        self.hash = config["gguf_sha256"].lower()
        self.quantization = config["quantization"]
        if (not self.path.is_absolute() or self.path.suffix.lower() != ".gguf"
                or not re.fullmatch("[a-f0-9]{64}", self.hash)
                or not isinstance(self.quantization, str) or not self.quantization.strip()):
            raise ProviderError("Provide an absolute GGUF path, SHA-256, and quantization.")
        self.base_url = url.geturl().rstrip("/")
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    @classmethod
    def from_env(cls):
        config_path = os.environ.get("TOKENLENS_LLAMA_CONFIG")
        if not config_path:
            raise ProviderError("Local generation is unavailable. Set TOKENLENS_LLAMA_CONFIG to a verified provider manifest.")
        try:
            return cls(json.loads(Path(config_path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ProviderError("The local provider manifest is missing or invalid.") from error

    def _json(self, endpoint, payload=None, timeout=10):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("TOKENLENS_LLAMA_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        try:
            with self.opener.open(Request(self.base_url + endpoint, data=data, headers=headers),
                                  timeout=timeout) as response:
                result = json.load(response)
        except (HTTPError, URLError, OSError, ValueError) as error:
            raise ProviderError(f"Local llama.cpp request failed at {endpoint}.") from error
        if not isinstance(result, dict):
            raise ProviderError(f"Unexpected local provider response at {endpoint}.")
        return result

    def verify(self):
        props = self._json("/props")
        model_path = props.get("model_path")
        build = props.get("build_info")
        if (not isinstance(model_path, str) or not Path(model_path).is_absolute()
                or Path(model_path).resolve() != self.path.resolve()
                or not isinstance(build, str) or not build.strip()):
            raise ProviderError("The server did not identify the configured absolute GGUF and runtime build.")
        try:
            stat = self.path.stat()
            if checked_hash(self.path, stat.st_size, stat.st_mtime_ns) != self.hash:
                raise ProviderError("The loaded GGUF does not match the configured SHA-256.")
        except OSError as error:
            raise ProviderError("Cannot read the configured local GGUF.") from error
        defaults = props.get("default_generation_settings")
        context = defaults.get("n_ctx") if isinstance(defaults, dict) else None
        if type(context) is not int or context < 1 or defaults.get("speculative") is True:
            raise ProviderError("The server did not report its per-slot context limit.")
        return {"runtime": "llama.cpp", "runtime_build": build, "source_model": MODEL,
                "source_revision": REVISION, "gguf_sha256": self.hash,
                "quantization": self.quantization, "context": context}

    def generate(self, forecast, *, requested=False, max_output=256, seed=42):
        if requested is not True:
            raise ProviderError("Generation requires an explicit request.")
        if type(max_output) is not int or not 1 <= max_output <= 1024 or type(seed) is not int or seed < 0:
            raise ProviderError("Use a 1–1,024 token generation limit and a nonnegative integer seed.")
        provider = self.verify()
        if forecast.input_tokens + max_output >= provider["context"]:
            raise ProviderError("The forecast prompt and requested output cap exceed local context.")
        server_tokens = self._json("/tokenize", {
            "content": forecast.rendered_prompt, "add_special": False, "parse_special": True,
        }).get("tokens")
        if server_tokens != list(forecast.token_ids):
            raise ProviderError("Server tokenizer does not match the pinned Mistral token IDs for this prompt.")
        start = perf_counter()
        result = self._json("/completion", {
            "prompt": list(forecast.token_ids), "n_predict": max_output, "seed": seed,
            "temperature": SETTINGS["temp"], "top_k": SETTINGS["top_k"], "top_p": SETTINGS["top_p"],
            "samplers": ["temperature", "top_k", "top_p"],
            "stream": False, "return_tokens": True, "cache_prompt": False,
            "ignore_eos": False, "stop": [],
        }, timeout=300)
        elapsed = perf_counter() - start
        actual_input = result.get("tokens_evaluated")
        output_ids = result.get("tokens")
        content, reason = result.get("content"), result.get("stop_type")
        if (type(actual_input) is not int or actual_input < 1 or not isinstance(output_ids, list)
                or len(output_ids) > max_output
                or any(type(token) is not int or token < 0 for token in output_ids)
                or not isinstance(content, str)
                or reason not in ("eos", "limit", "word")):
            raise ProviderError("The provider did not return valid completion text and token measurements.")
        return Generation(content, actual_input, len(output_ids), elapsed, reason,
                          actual_input == forecast.input_tokens and result.get("truncated") is False,
                          {**provider, "max_output": max_output, "seed": seed,
                           "provider_finish_reason": reason, "provider_finish_state": "recognized",
                           "sampled_token_counter": result.get("tokens_predicted"),
                           "samplers": ["temperature", "top_k", "top_p"]})
