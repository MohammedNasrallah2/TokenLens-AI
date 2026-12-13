import unittest

from src.features import FEATURE_COLUMNS, TEXT_FEATURES, extract_features, extract_prompt_features


class PromptFeatureTests(unittest.TestCase):
    def test_empty_and_none(self):
        expected = dict.fromkeys(TEXT_FEATURES, 0)
        self.assertEqual(extract_prompt_features(""), expected)
        self.assertEqual(extract_prompt_features(None), expected)

    def test_lexical_counts_and_ratios(self):
        result = extract_prompt_features("Hi 42!\nWhy؟")
        self.assertEqual(result["character_count"], 11)
        self.assertEqual(result["word_count"], 3)
        self.assertEqual(result["line_count"], 2)
        self.assertEqual(result["sentence_count"], 2)
        self.assertAlmostEqual(result["average_word_length"], 7 / 3)
        self.assertAlmostEqual(result["digit_ratio"], 2 / 11)
        self.assertAlmostEqual(result["punctuation_ratio"], 2 / 11)
        self.assertEqual(result["question_mark_count"], 1)

    def test_blank_and_punctuation_only_segments(self):
        features = extract_prompt_features("  !؟\n")
        self.assertEqual(features["word_count"], 0)
        self.assertEqual(features["line_count"], 1)
        self.assertEqual(features["sentence_count"], 0)
        self.assertEqual(features["average_word_length"], 0)

    def test_english_length_and_instruction_cues(self):
        result = extract_prompt_features("Give a DETAILED Python example in 10–20 lines.")
        self.assertEqual(result["code_indicators"], 1)
        self.assertEqual(result["detail_indicators"], 1)
        self.assertEqual(result["brevity_indicators"], 0)
        self.assertEqual(result["explicit_length_request_indicators"], 1)
        self.assertEqual(extract_prompt_features("item 20")["explicit_length_request_indicators"], 0)

    def test_arabic_cues(self):
        result = extract_prompt_features("اشرح كود بايثون بالتفصيل ثم أجب باختصار في ٣ جمل؟")
        for name in TEXT_FEATURES[-4:]:
            self.assertEqual(result[name], 1)
        self.assertEqual(result["question_mark_count"], 1)

    def test_live_request_and_setting_passthrough(self):
        settings = dict(model="future-model", input_size=12, temp=0.0, top_k=-1, top_p=1.0)
        result = extract_features("Briefly explain the water cycle.", **settings)
        self.assertEqual(tuple(result), FEATURE_COLUMNS)
        self.assertEqual(result, extract_features("Briefly explain the water cycle.", **settings))
        self.assertEqual({key: result[key] for key in settings}, settings)
        self.assertEqual(result["brevity_indicators"], 1)


if __name__ == "__main__":
    unittest.main()
