"""LLM parse-retry and corrective-prompt tests (commit unit 34)."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.llm_client import LLMClient  # noqa: E402

TEXT = "出售论文答案，加微信"
MOCK_META = {"degraded": False, "source": "mock", "attempts": 0}
VALID_RESPONSE = {"label": "ad", "confidence": 0.87, "evidence": "论文答案"}
VALID_RESULT = {
    **VALID_RESPONSE,
    "evidence_span": [2, 6],
    "retries": 1,
    **MOCK_META,
}
VALID_FIRST = {
    **VALID_RESPONSE,
    "evidence_span": [2, 6],
    "retries": 0,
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


class RecordingClient(LLMClient):
    """Fake chat that records a deep-enough snapshot of every message list."""

    def __init__(self, responses, parse_retries=1):
        super().__init__(
            backend="mock",
            model="rule-mock",
            parse_retries=parse_retries,
        )
        self.responses = list(responses)
        self.seen = []

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.seen.append([dict(message) for message in messages])
        if not self.responses:
            raise AssertionError("unexpected extra chat call")
        response = self.responses.pop(0)
        if isinstance(response, str):
            return response
        return json.dumps(response, ensure_ascii=False)


class TestLLMRetry(unittest.TestCase):
    def test_parse_failure_correction_prompt_and_original_messages(self):
        client = RecordingClient(["not json", VALID_RESPONSE], parse_retries=1)
        result = client.moderate(TEXT)
        self.assertEqual(result, VALID_RESULT)
        self.assertEqual(result["retries"], 1)
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.last_retries, 1)
        self.assertEqual(len(client.seen), 2)

        first_call, second_call = client.seen
        self.assertEqual(len(first_call), 2)
        self.assertEqual(first_call[1]["content"], TEXT)
        self.assertEqual(second_call[:2], first_call)
        self.assertEqual(len(second_call), 4)
        self.assertEqual(second_call[2], {"role": "assistant", "content": "not json"})
        self.assertEqual(second_call[3]["role"], "user")
        correction = second_call[3]["content"]
        for phrase in (
            "上一条输出未通过校验",
            "不是合法 JSON",
            "请只输出一个 JSON 对象",
            "label 只能是 normal/ad/abuse/privacy",
            "confidence 是 0-1 数值",
            "evidence 必须是原文连续片段",
            'normal 的 evidence 为 ""',
        ):
            self.assertIn(phrase, correction)
        self.assertNotIn(TEXT, correction)
        self.assertNotIn("论文答案", correction)

    def test_label_failure_correction_names_label(self):
        first = {"label": "docs", "confidence": 0.9, "evidence": "论文答案"}
        client = RecordingClient([first, VALID_RESPONSE], parse_retries=1)
        result = client.moderate(TEXT)
        self.assertEqual(result, VALID_RESULT)
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.last_retries, 1)
        second_call = client.seen[1]
        correction = second_call[3]["content"]
        self.assertIn("label 非法", correction)
        self.assertNotIn("confidence 非法", correction)
        self.assertIn("docs", second_call[2]["content"])

    def test_confidence_failure_correction_names_confidence(self):
        first = {"label": "ad", "confidence": 1.5, "evidence": "论文答案"}
        client = RecordingClient([first, VALID_RESPONSE], parse_retries=1)
        result = client.moderate(TEXT)
        self.assertEqual(result, VALID_RESULT)
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.last_retries, 1)
        second_call = client.seen[1]
        correction = second_call[3]["content"]
        self.assertIn("confidence 非法", correction)
        self.assertNotIn("label 非法", correction)
        self.assertIn("1.5", second_call[2]["content"])

    def test_parse_retries_zero_immediately_falls_back(self):
        client = RecordingClient(["not json"], parse_retries=0)
        result = client.moderate(TEXT)
        self.assertEqual(
            result,
            {
                "label": "normal",
                "confidence": 0.0,
                "evidence": "",
                "evidence_span": [0, 0],
                "retries": 0,
                **MOCK_META,
            },
        )
        self.assertEqual(client.calls, 1)
        self.assertEqual(client.last_retries, 0)
        self.assertEqual(len(client.seen), 1)

    def test_parse_retries_two_uses_third_valid_call(self):
        client = RecordingClient(
            ["bad one", "bad two", VALID_RESPONSE],
            parse_retries=2,
        )
        result = client.moderate(TEXT)
        self.assertEqual(
            result,
            {
                **VALID_RESPONSE,
                "evidence_span": [2, 6],
                "retries": 2,
                **MOCK_META,
            },
        )
        self.assertEqual(client.calls, 3)
        self.assertEqual(client.last_retries, 2)
        self.assertEqual([len(call) for call in client.seen], [2, 4, 6])
        self.assertIn("不是合法 JSON", client.seen[2][5]["content"])

    def test_exhausted_retries_return_fallback_with_actual_count(self):
        client = RecordingClient(
            ["bad one", "bad two", "bad three"],
            parse_retries=2,
        )
        result = client.moderate(TEXT)
        self.assertEqual(
            result,
            {
                "label": "normal",
                "confidence": 0.0,
                "evidence": "",
                "evidence_span": [0, 0],
                "retries": 2,
                **MOCK_META,
            },
        )
        self.assertEqual(client.calls, 3)
        self.assertEqual(client.last_retries, 2)

    def test_valid_first_response_has_zero_retries(self):
        client = RecordingClient([VALID_RESPONSE], parse_retries=2)
        result = client.moderate(TEXT)
        self.assertEqual(result, VALID_FIRST)
        self.assertEqual(result["retries"], 0)
        self.assertEqual(client.calls, 1)
        self.assertEqual(client.last_retries, 0)
        self.assertEqual(len(client.seen), 1)
        self.assertEqual(len(client.seen[0]), 2)

    def test_evidence_repair_failure_does_not_add_parse_retry(self):
        client = RecordingClient(
            [{"label": "ad", "confidence": 0.9, "evidence": "not in empty text"}],
            parse_retries=2,
        )
        result = client.moderate("")
        self.assertEqual(
            result,
            {
                "label": "normal",
                "confidence": 0.0,
                "evidence": "",
                "evidence_span": [0, 0],
                "retries": 0,
                **MOCK_META,
            },
        )
        self.assertEqual(client.calls, 1)
        self.assertEqual(client.last_retries, 0)

    def test_parse_retries_default_and_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            default_client = LLMClient(backend="mock")
        self.assertEqual(default_client.parse_retries, 1)
        with patch.dict(os.environ, {"LLM_PARSE_RETRIES": "2"}, clear=True):
            env_client = LLMClient(backend="mock")
            explicit_client = LLMClient(backend="mock", parse_retries=0)
        self.assertEqual(env_client.parse_retries, 2)
        self.assertEqual(explicit_client.parse_retries, 0)


if __name__ == "__main__":
    unittest.main()
