"""Strict LLM output validation and evidence repair tests (units 32-34)."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.llm_client import (  # noqa: E402
    LLMClient,
    extract_evidence,
    extract_evidence_span,
)

TEXT = "出售论文答案，加微信"
MOCK_META = {"degraded": False, "source": "mock", "attempts": 0}
VALID_RESPONSE = {"label": "ad", "confidence": 0.87, "evidence": "论文答案"}
VALID_RESULT = {
    **VALID_RESPONSE,
    "evidence_span": [2, 6],
    "retries": 1,
    **MOCK_META,
}
FALLBACK = {
    "label": "normal",
    "confidence": 0.0,
    "evidence": "",
    "evidence_span": [0, 0],
    "retries": 1,
    **MOCK_META,
}


class ScriptedClient(LLMClient):
    """Fake chat: returns scripted responses and counts calls."""

    def __init__(self, responses):
        super().__init__(backend="mock", model="rule-mock", parse_retries=1)
        self.responses = list(responses)

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if not self.responses:
            raise AssertionError("unexpected extra chat call")
        response = self.responses.pop(0)
        if isinstance(response, str):
            return response
        return json.dumps(response, ensure_ascii=False)


class TestLLMValidation(unittest.TestCase):
    def test_valid_json_preserves_fields_and_number_types(self):
        responses = [
            VALID_RESPONSE,
            {"label": "normal", "confidence": 1, "evidence": ""},
        ]
        for response in responses:
            with self.subTest(response=response):
                client = ScriptedClient([response])
                result = client.moderate(TEXT)
                expected_span = [2, 6] if response["label"] == "ad" else [0, 0]
                self.assertEqual(
                    result,
                    {
                        **response,
                        "evidence_span": expected_span,
                        "retries": 0,
                        **MOCK_META,
                    },
                )
                self.assertIs(
                    type(result["confidence"]),
                    type(response["confidence"]),
                )
                self.assertEqual(client.calls, 1)

    def test_json_parse_failure_retries_once_then_uses_valid_response(self):
        client = ScriptedClient(["not json at all", VALID_RESPONSE])
        result = client.moderate(TEXT)
        self.assertEqual(result, VALID_RESULT)
        self.assertEqual(client.calls, 2)

    def test_invalid_label_retries_then_uses_second_response(self):
        for bad_label in ("docs", ""):
            with self.subTest(label=bad_label):
                first = {
                    "label": bad_label,
                    "confidence": 0.9,
                    "evidence": "论文答案",
                }
                second = {"label": "normal", "confidence": 0.4, "evidence": ""}
                client = ScriptedClient([first, second])
                result = client.moderate(TEXT)
                self.assertEqual(
                    result,
                    {
                        **second,
                        "evidence_span": [0, 0],
                        "retries": 1,
                        **MOCK_META,
                    },
                )
                self.assertEqual(client.calls, 2)

    def test_invalid_label_twice_falls_back(self):
        first = {"label": "docs", "confidence": 0.9, "evidence": "论文答案"}
        second = {"label": "", "confidence": 0.9, "evidence": "论文答案"}
        client = ScriptedClient([first, second])
        result = client.moderate(TEXT)
        self.assertEqual(result, FALLBACK)
        self.assertEqual(client.calls, 2)

    def test_invalid_confidence_retries_and_is_not_clamped(self):
        invalid = [
            {"label": "ad", "evidence": "论文答案"},
            {"label": "ad", "confidence": "0.9", "evidence": "论文答案"},
            {"label": "ad", "confidence": -0.1, "evidence": "论文答案"},
            {"label": "ad", "confidence": 1.5, "evidence": "论文答案"},
        ]
        second = {"label": "ad", "confidence": 0.42, "evidence": "论文答案"}
        for response in invalid:
            with self.subTest(response=response):
                client = ScriptedClient([response, second])
                result = client.moderate(TEXT)
                self.assertEqual(
                    result,
                    {
                        **second,
                        "evidence_span": [2, 6],
                        "retries": 1,
                        **MOCK_META,
                    },
                )
                self.assertEqual(result["confidence"], 0.42)
                self.assertEqual(client.calls, 2)

    def test_two_invalid_responses_fall_back_without_exception(self):
        client = ScriptedClient(
            ["not json", {"label": "docs", "confidence": 1.5, "evidence": "x"}]
        )
        result = client.moderate(TEXT)
        self.assertEqual(result, FALLBACK)
        self.assertEqual(client.calls, 2)

    def test_nonnormal_evidence_is_repaired_from_original_text(self):
        variants = [
            {"label": "ad", "confidence": 0.9},
            {"label": "ad", "confidence": 0.9, "evidence": ""},
            {"label": "ad", "confidence": 0.9, "evidence": "伪造证据"},
            {"label": "ad", "confidence": 0.9, "evidence": 123},
        ]
        for first in variants:
            with self.subTest(response=first):
                client = ScriptedClient([first])
                result = client.moderate(TEXT)
                self.assertEqual(result["label"], "ad")
                self.assertEqual(result["confidence"], 0.9)
                self.assertIsInstance(result["evidence"], str)
                self.assertTrue(result["evidence"])
                self.assertIn(result["evidence"], TEXT)
                self.assertNotEqual(result["evidence"], "伪造证据")
                self.assertEqual(client.calls, 1)
                self.assertEqual(result["evidence"], "论文答案")
                self.assertEqual(result["evidence_span"], [2, 6])
                self.assertEqual(TEXT[2:6], result["evidence"])
                self.assertEqual(result["retries"], 0)

    def test_normal_evidence_is_cleared_without_retry(self):
        variants = [
            {"label": "normal", "confidence": 0.5, "evidence": "伪造"},
            {"label": "normal", "confidence": 0.5, "evidence": 123},
            {"label": "normal", "confidence": 0.5},
        ]
        for response in variants:
            with self.subTest(response=response):
                client = ScriptedClient([response])
                result = client.moderate(TEXT)
                self.assertEqual(
                    result,
                    {
                        "label": "normal",
                        "confidence": 0.5,
                        "evidence": "",
                        "evidence_span": [0, 0],
                        "retries": 0,
                        **MOCK_META,
                    },
                )
                self.assertEqual(client.calls, 1)

    def test_legal_evidence_is_not_overwritten(self):
        response = {
            "label": "ad",
            "confidence": 0.87,
            "evidence": "答案",
        }
        client = ScriptedClient([response])
        result = client.moderate(TEXT)
        self.assertEqual(
            result,
            {
                **response,
                "evidence_span": [4, 6],
                "retries": 0,
                **MOCK_META,
            },
        )
        self.assertEqual(result["evidence"], "答案")
        self.assertEqual(client.calls, 1)

    def test_mock_backend_stays_rule_mock_and_offline(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "ml.llm_client._post_json",
                side_effect=AssertionError("network call"),
            ):
                client = LLMClient(backend="mock")
                result = client.moderate(TEXT)
        self.assertEqual(client.backend, "mock")
        self.assertEqual(client.model, "rule-mock")
        self.assertEqual(result["label"], "ad")
        self.assertTrue(result["evidence"])
        self.assertIn(result["evidence"], TEXT)
        start, end = result["evidence_span"]
        self.assertEqual(TEXT[start:end], result["evidence"])
        self.assertEqual(result["retries"], 0)
        self.assertEqual(client.calls, 1)

    def test_extract_evidence_is_label_specific(self):
        self.assertEqual(extract_evidence(TEXT, "normal"), "")
        self.assertEqual(extract_evidence(TEXT, "ad"), "论文答案")
        self.assertIn("身份证", extract_evidence("请提供身份证号码", "privacy"))
        self.assertIn("脑子", extract_evidence("你脑子有病", "abuse"))
        fallback = extract_evidence("普通文本没有触发词", "ad")
        self.assertEqual(fallback, "普通文本没有触发词"[:12])
        self.assertIn(fallback, "普通文本没有触发词")

    def test_evidence_spans_are_continuous_substrings(self):
        samples = [
            ("出售论文答案，加微信", "ad"),
            ("你脑子有病", "abuse"),
            ("请提供身份证号码", "privacy"),
            ("普通文本没有触发词", "ad"),
        ]
        for text, label in samples:
            with self.subTest(label=label):
                evidence, span = extract_evidence_span(text, label)
                start, end = span
                self.assertEqual(text[start:end], evidence)
                self.assertTrue(0 <= start < end <= len(text))

    def test_model_supplied_wrong_span_is_recomputed(self):
        response = {
            "label": "ad",
            "confidence": 0.87,
            "evidence": "论文答案",
            "evidence_span": [0, 1],
        }
        client = ScriptedClient([response])
        result = client.moderate(TEXT)
        self.assertEqual(result["evidence"], "论文答案")
        self.assertEqual(result["evidence_span"], [2, 6])
        self.assertEqual(TEXT[2:6], result["evidence"])
        self.assertEqual(result["retries"], 0)


if __name__ == "__main__":
    unittest.main()
