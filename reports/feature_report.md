# CASTILLO feature engineering

## Inputs and outputs

Each record has **17 candidate inputs**. Five are carried through unchanged
and 12 are extracted from text. The same deterministic functions are used
by batch generation and available for future live requests.

| Partition | Records | Candidate inputs |
| --- | ---: | ---: |
| Train | 8,001 | 17 |
| Validation | 1,999 | 17 |

Both Parquet files use the same schema. The top-level `sample_id` and
`prompt_id` identify each record and grouping key. The top-level
`output_mean` is the regression target. The nested `features` struct
contains the entire model-input allowlist. It excludes identifiers, the
target, other output statistics, duration, dataset, and category. Raw prompt
text stays in the cleaned source. The existing split assignments are used
as published in Phase 03.

## Carried fields

The model identifier `model`, tokenizer count `input_size`, and decoding
settings `temp`, `top_k`, and `top_p` retain their source values. No settings
are clipped, normalized, imputed, or remapped, including boundary or
provider sentinel values when supplied. The live caller supplies token counts
and generation settings using the intended model/provider conventions.

## Exact prompt rules

Counts operate on Unicode code points or regular-expression matches. Prompts
are used as supplied, with `None` treated as an empty string. The extractor
does no Unicode normalization. Indicator values are binary and patterns are
Unicode-aware and case-insensitive.

| Field | Rule |
| --- | --- |
| `character_count` | Python string length, including whitespace and punctuation. |
| `word_count` | Count Unicode alphanumeric runs, excluding underscores. Straight or curly apostrophes can join adjacent runs within a word. Combining marks can split runs. |
| `line_count` | Number of lines returned by Python `splitlines()`. A single trailing newline adds no extra line. |
| `sentence_count` | Split on runs of `.`, `!`, `?`, `؟`, `。`, `！`, `？`, or `…`; count only segments containing a word match. This heuristic can split abbreviations or numbers. |
| `average_word_length` | Sum of matched word lengths divided by word count, or zero with no matches. |
| `digit_ratio` | Code points satisfying Python `isdigit()`, divided by character count, or zero for empty text. |
| `punctuation_ratio` | Code points with Unicode general category beginning with `P`, divided by character count, or zero for empty text. |
| `question_mark_count` | Count ASCII, Arabic, and fullwidth question marks. |
| `code_indicators` | Any triple backtick fence, `def` or `class` followed by whitespace, a word identifier and `(` or `:`, or a full-word cue: python, javascript, typescript, sql, pseudocode, source code, code snippet, كود, برمجة, بايثون. Multiword cues accept whitespace. |
| `detail_indicators` | Any full-word cue: detailed, in detail, step by step, thorough, comprehensive, بالتفصيل, مفصل, مفصلة, خطوة بخطوة. The English step phrase also accepts hyphens between words. |
| `brevity_indicators` | Any full-word cue: brief, briefly, concise, concisely, succinct, short answer, باختصار, موجز, موجزة, مختصر, مختصرة. |
| `explicit_length_request_indicators` | A standalone Unicode decimal digit sequence or a range using hyphen or en dash, followed by an optional gap and an English singular/plural unit (word, sentence, paragraph, token, character, line) or Arabic unit (كلمات، كلمة، جمل، جملة، فقرات، فقرة، رموز، رمز، أحرف، حرف، أسطر، سطر). This may match quoted or incidental quantities. |

These indicators detect lexical cues. They do not resolve intent,
morphology, negation, conflicting instructions, or quoted text. Arabic
patterns provide basic matching only. Arabic prediction accuracy has not
been validated. No learned transformations are fitted in this phase.

## Reuse

```python
from src.features import extract_features

inputs = extract_features(
    prompt_text,
    model=selected_model,
    input_size=pre_generation_token_count,
    temp=temperature,
    top_k=top_k,
    top_p=top_p,
)
```

The example demonstrates the interface. Supply an actual pre-generation
tokenizer count and the selected model and settings at runtime.
