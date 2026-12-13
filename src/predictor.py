"""Offline forecasts using the frozen Phase 06B pipeline."""

import hashlib
import json
from threading import Lock
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from src.features import FEATURE_COLUMNS, extract_features
from src.prediction_intervals import LEVELS


ROOT = Path(__file__).resolve().parents[1]
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL_LABEL = MODEL.replace("/", "--")
REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
TOKENIZER_DIR = ROOT / "data/processed/mistral_v03_tokenizer"
TOKENIZER_HASH = "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49"
TEMPLATE_HASH = "0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2"
SETTINGS = {"temp": 1.0, "top_k": 50, "top_p": 1.0}
MAX_INPUT_TOKENS = 2502
MIN_INPUT_TOKENS = 4
LLAMA_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
LLAMA_LABEL = LLAMA_MODEL.replace("/", "--")
LLAMA_SETTINGS = {"temp": 0.6, "top_k": 50, "top_p": 0.9}
LLAMA_TOKENIZER_REPO = "unsloth/Llama-3.3-70B-Instruct"
LLAMA_REVISION = "99cd0d2c829e92a67c844f9144c2509632e5c87f"
LLAMA_DIR = ROOT / "data/processed/llama33_tokenizer"
LLAMA_TOKENIZER_HASH = "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"
LLAMA_TEMPLATE_HASH = "3883f05b7e0ecf2c0550ca08cc470a628e86bd0ccdd817df516e8d6a3cf02396"


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def load_pipeline(path, digest):
    if file_sha256(path) != digest:
        raise ValueError("Frozen forecasting artifact failed verification.")
    return joblib.load(path)


_predictor_lock = Lock()


def prepare_tokenizer(*, llama=False):
    from huggingface_hub import hf_hub_download

    repo, revision, directory = (LLAMA_TOKENIZER_REPO, LLAMA_REVISION, LLAMA_DIR) if llama else (
        MODEL, REVISION, TOKENIZER_DIR
    )
    for name in ("tokenizer.json", "tokenizer_config.json"):
        hf_hub_download(repo, name, revision=revision, local_dir=directory, token=False)


def forecast_provenance(model_label):
    if model_label == LLAMA_LABEL:
        return {"model": LLAMA_MODEL, "tokenizer_repo": LLAMA_TOKENIZER_REPO,
                "tokenizer_revision": LLAMA_REVISION, "tokenizer_sha256": LLAMA_TOKENIZER_HASH,
                "template_sha256": LLAMA_TEMPLATE_HASH, "settings": LLAMA_SETTINGS}
    if model_label != MODEL_LABEL:
        raise ValueError("Unknown forecasting model identity.")
    return {"model": MODEL, "model_revision": REVISION, "tokenizer_sha256": TOKENIZER_HASH,
            "template_sha256": TEMPLATE_HASH, "settings": SETTINGS}


@dataclass(frozen=True)
class Forecast:
    prompt: str
    rendered_prompt: str
    token_ids: tuple[int, ...]
    expected: float
    intervals: dict
    model_sha256: str
    calibration_sha256: str
    model_label: str = MODEL_LABEL

    @property
    def input_tokens(self):
        return len(self.token_ids)


class Predictor:
    def __init__(self, model_label=MODEL_LABEL):
        self.model_label = model_label
        provenance = forecast_provenance(model_label)
        self.settings = provenance["settings"]
        llama = model_label == LLAMA_LABEL
        self.min_tokens, self.max_tokens = (36, 2534) if llama else (MIN_INPUT_TOKENS, MAX_INPUT_TOKENS)
        models = ROOT / "models/optimized"
        metadata = json.loads((models / "metadata.json").read_text(encoding="utf-8"))
        self.model_sha256 = metadata["models"]["xgboost_tfidf"]["sha256"]
        path = models / metadata["models"]["xgboost_tfidf"]["artifact"]
        if (metadata["selection"] != "xgboost_tfidf"
                or tuple(metadata["feature_columns"]) != FEATURE_COLUMNS):
            raise ValueError("Frozen forecasting artifact or feature contract failed verification.")
        calibration_path = ROOT / "reports/interval_calibration.json"
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        if (calibration["model_sha256"] != self.model_sha256
                or calibration["exploratory"] is not True):
            raise ValueError("Phase 06D calibration does not match the frozen predictor.")
        self.calibration_sha256 = file_sha256(calibration_path)
        self.calibration = calibration["targets"]
        directory = LLAMA_DIR if llama else TOKENIZER_DIR
        tokenizer = directory / "tokenizer.json"
        config = directory / "tokenizer_config.json"
        if not tokenizer.is_file() or not config.is_file():
            command = "prepare_tokenizer(llama=True)" if llama else "prepare_tokenizer()"
            raise ValueError(f"Tokenizer files are missing. Run {command} from src.predictor as described in README.")
        if (file_sha256(tokenizer) != provenance["tokenizer_sha256"]
                or file_sha256(config) != provenance["template_sha256"]):
            raise ValueError("Tokenizer or template differs from the pinned files.")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        if llama:
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            template_config = json.loads(config.read_text(encoding="utf-8"))
            self.llama_template = ImmutableSandboxedEnvironment().from_string(template_config["chat_template"])
            self.llama_bos = template_config["bos_token"]
            self.control_markers = tuple(token["content"] for token in template_config["added_tokens_decoder"].values()
                                         if token["special"])
        self.pipeline = load_pipeline(path, self.model_sha256)

    def render_prompt(self, prompt):
        if self.model_label == LLAMA_LABEL:
            if any(marker in prompt for marker in self.control_markers):
                raise ValueError("Enter a plain, single-turn prompt without Llama control markers.")
            return self.llama_template.render(messages=[{"role": "user", "content": prompt}],
                                              bos_token=self.llama_bos, add_generation_prompt=True)
        if any(marker in prompt for marker in ("<s>", "</s>", "[INST]", "[/INST]",
                                               "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]",
                                               "[TOOL_RESULTS]", "[/TOOL_RESULTS]")):
            raise ValueError("Enter a plain, single-turn prompt without Mistral control markers.")
        return f"<s>[INST] {prompt}[/INST]"

    def forecast(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a nonblank prompt.")
        rendered = self.render_prompt(prompt)
        token_ids = tuple(self.tokenizer.encode(rendered, add_special_tokens=False).ids)
        if not self.min_tokens <= len(token_ids) <= self.max_tokens:
            raise ValueError(f"Keep the formatted prompt between {self.min_tokens:,} and {self.max_tokens:,} tokens.")
        features = extract_features(prompt, model=self.model_label, input_size=len(token_ids), **self.settings)
        inputs = pd.DataFrame([{**features, "prompt_text": prompt}])
        expected = float(self.pipeline.predict(inputs).item())
        if not np.isfinite(expected) or expected < 0:
            raise ValueError("The predictor returned an invalid token estimate.")
        intervals = {}
        for target, calibration in self.calibration.items():
            settings = calibration["models"].get(self.model_label)
            radii = (settings or calibration["pooled"])["radii"]
            intervals[target] = {
                str(level): {"lower": max(0., expected - radii[str(level)]),
                             "upper": expected + radii[str(level)],
                             "fallback": settings is None}
                for level in LEVELS
            }
        return Forecast(prompt, rendered, token_ids, expected, intervals, self.model_sha256,
                        self.calibration_sha256, self.model_label)


@lru_cache(maxsize=2)
def _cached_predictor(model_label):
    return Predictor(model_label)


def get_predictor(model_label=MODEL_LABEL):
    with _predictor_lock:
        return _cached_predictor(model_label)
