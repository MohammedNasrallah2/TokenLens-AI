"""Verify offline forecasting and optionally run one authorized local completion."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.collect_live_evaluation import screen_prompts
from src.cloud_provider import generation_provider
from src.llm_provider import LocalMistral, ProviderError
from src.predictor import MODEL, get_predictor, prepare_tokenizer
from src.storage import save_forecast, save_generation


DRAFT_PROMPTS = (
    "Write a two-sentence note asking a ceramics studio to reserve a wheel near an accessible doorway.",
    "Give three ways to keep wind from scattering paper name tags at an outdoor seed exchange.",
    "Rewrite for a museum sign: The light tunnel is closed until the loose floor tiles are repaired.",
    "A repair café closes at 4:40 p.m. and needs 25 minutes to pack tools. When should packing begin?",
    "Draft a short explanation for a child of why a steel spoon feels cooler than a wooden one in the same room.",
    "Sort these lending-library messages into pickup, return, or repair: 'The zip is broken', 'I'll bring it back Friday', 'Can I collect it today?'",
    "Write a Python function that counts empty drawers represented by None in a list. Include one example.",
    "Summarize in one sentence: The ferry now leaves from the east ramp; posted departure times and ticket prices are unchanged.",
    "Suggest a practical checklist for moving a small home aquarium between rooms without stressing its fish.",
    "Turn these notes into a courteous reply: community choir, Tuesday rehearsal, newcomers welcome, bring water.",
    "Explain when a reusable ice pack would be preferable to a bag of loose ice for a bicycle lunch delivery.",
    "Write a four-line scene in which a night-shift caretaker discovers a paper boat in an empty greenhouse.",
)


def prepare_draft(path, prior_plans):
    model = get_predictor()
    drafts = []
    for index, prompt in enumerate(DRAFT_PROMPTS, 1):
        forecast = model.forecast(prompt)
        drafts.append({"prompt_id": f"phase07-draft-{index:02}", "prompt_text": prompt,
                       "formatted_prompt": forecast.rendered_prompt, "input_tokens": forecast.input_tokens})
    screen_prompts(drafts, prior_plans)
    with path.open("x", encoding="utf-8") as output:
        for draft in drafts:
            output.write(json.dumps(draft, ensure_ascii=False) + "\n")
    print(f"Prepared {len(drafts)} overlap-screened draft prompts at {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-tokenizer", action="store_true",
                      help="Download only the two small pinned tokenizer files.")
    mode.add_argument("--draft-prompts", type=Path, help="Write a screened candidate prompt JSONL.")
    mode.add_argument("--generate", action="store_true", help="Explicitly run one verified local generation.")
    mode.add_argument("--check-cloud", action="store_true",
                      help="Check the configured cloud provider without generating (default: Featherless).")
    parser.add_argument("--prior-plan", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.prepare_tokenizer:
        prepare_tokenizer()
        return 0
    if args.draft_prompts:
        prepare_draft(args.draft_prompts, args.prior_plan)
        return 0
    if args.check_cloud:
        try:
            provider = generation_provider(default="featherless", cloud_only=True)
            print(json.dumps(provider.verify(), indent=2))
        except ProviderError as error:
            print(f"Provider check: {error}")
            return 1
        return 0

    forecast = get_predictor().forecast(DRAFT_PROMPTS[0])
    forecast_id = save_forecast(forecast)
    print(json.dumps({"model": MODEL, "input_tokens": forecast.input_tokens,
                      "expected_output_tokens": forecast.expected, "intervals": forecast.intervals,
                      "forecast_id": forecast_id}, indent=2))
    try:
        provider = LocalMistral.from_env()
        if args.generate:
            response = provider.generate(forecast, requested=True, max_output=16)
            absolute, percent = save_generation(forecast_id, response)
            print(json.dumps({"response": response.text, "actual_input_tokens": response.input_tokens,
                              "actual_output_tokens": response.output_tokens, "seconds": response.seconds,
                              "absolute_error": absolute, "percentage_error": percent,
                              "stop_reason": response.stop_reason,
                              "comparable_input": response.comparable_input}, indent=2))
        else:
            print(json.dumps(provider.verify(), indent=2))
    except ProviderError as error:
        print(f"Provider check: {error}")
        return 1 if args.generate else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
