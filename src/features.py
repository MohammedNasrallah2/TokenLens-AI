"""Deterministic, pre-generation features for batch and live requests."""

import re
import unicodedata


BASE_FEATURES = ("model", "input_size", "temp", "top_k", "top_p")
TEXT_FEATURES = (
    "character_count", "word_count", "line_count", "sentence_count",
    "average_word_length", "digit_ratio", "punctuation_ratio",
    "question_mark_count", "code_indicators", "detail_indicators",
    "brevity_indicators", "explicit_length_request_indicators",
)
FEATURE_COLUMNS = BASE_FEATURES + TEXT_FEATURES

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
SENTENCE_BREAK = re.compile(r"[.!?؟。！？…]+")
CODE = re.compile(
    r"```|\b(?:def|class)\s+\w+\s*[(\:]"
    r"|\b(?:python|javascript|typescript|sql|pseudocode|source\s+code|code\s+snippet"
    r"|كود|برمجة|بايثون)\b",
    re.IGNORECASE,
)
DETAIL = re.compile(
    r"\b(?:detailed|in\s+detail|step[\s-]+by[\s-]+step|thorough|comprehensive"
    r"|بالتفصيل|مفصل|مفصلة|خطوة\s+بخطوة)\b",
    re.IGNORECASE,
)
BREVITY = re.compile(
    r"\b(?:brief|briefly|concise|concisely|succinct|short\s+answer"
    r"|باختصار|موجز|موجزة|مختصر|مختصرة)\b",
    re.IGNORECASE,
)
LENGTH = re.compile(
    r"\b\d+(?:\s*[-–]\s*\d+)?\s*"
    r"(?:words?|sentences?|paragraphs?|tokens?|characters?|lines?"
    r"|كلمات|كلمة|جمل|جملة|فقرات|فقرة|رموز|رمز|أحرف|حرف|أسطر|سطر)\b",
    re.IGNORECASE,
)


def extract_prompt_features(prompt_text: str | None) -> dict[str, int | float]:
    """Extract lexical counts, ratios and binary cues from one prompt."""
    text = "" if prompt_text is None else prompt_text
    words = WORD.findall(text)
    characters = len(text)
    denominator = characters or 1
    return {
        "character_count": characters,
        "word_count": len(words),
        "line_count": len(text.splitlines()),
        "sentence_count": sum(bool(WORD.search(part)) for part in SENTENCE_BREAK.split(text)),
        "average_word_length": sum(map(len, words)) / (len(words) or 1),
        "digit_ratio": sum(character.isdigit() for character in text) / denominator,
        "punctuation_ratio": sum(
            unicodedata.category(character).startswith("P") for character in text
        ) / denominator,
        "question_mark_count": text.count("?") + text.count("؟") + text.count("？"),
        "code_indicators": int(bool(CODE.search(text))),
        "detail_indicators": int(bool(DETAIL.search(text))),
        "brevity_indicators": int(bool(BREVITY.search(text))),
        "explicit_length_request_indicators": int(bool(LENGTH.search(text))),
    }


def extract_features(
    prompt_text: str | None, *, model: str, input_size: int, temp: float,
    top_k: int, top_p: float,
) -> dict[str, str | int | float]:
    """Build the same inputs for a new request or a historical record.

    The caller supplies the token count and provider-normalized settings.
    Settings, including sentinel values, are carried through as supplied.
    """
    return {
        "model": model,
        "input_size": input_size,
        "temp": temp,
        "top_k": top_k,
        "top_p": top_p,
        **extract_prompt_features(prompt_text),
    }
