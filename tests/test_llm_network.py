"""Network retry, 4xx handling and degradation metadata tests (unit 35)."""
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.llm_client import LLMClient  # noqa: E402

TEXT = "出售论文答案，加微信"
VALID_BODY = {
    "label": "ad",
    "confidence": 0.87,
    "evidence": "论文答案",
}


def successful_response():
    return {
        "choices": [
            {"message": {"content": json.dumps(VALID_BODY, ensure_ascii=False)}}
        ]
    }


def http_error(code):
    return urllib.error.HTTPError(
        "http://example.invalid/v1/chat/completions", code, "error", {}, None
    )


class TestLLMNetworkRetry(unittest.TestCase):
    def test_500_retries_with_exponential_backoff_then_succeeds(self):
        client = LLMClient(
            backend="deepseek",
            network_retries=2,
            retry_backoff=0.25,
        )
        sleep_calls = []
        with patch(
            "ml.llm_client._post_json",
            side_effect=[http_error(500), http_error(502), successful_response()],
        ), patch("ml.llm_client.time.sleep", side_effect=sleep_calls.append):
            result = client.moderate(TEXT)
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["source"], "api")
        self.assertFalse(result["degraded"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(sleep_calls, [0.25, 0.5])
        self.assertEqual(client.last_network_attempts, 3)

    def test_timeout_retries_then_succeeds(self):
        client = LLMClient(
            backend="local",
            network_retries=2,
            retry_backoff=0.1,
        )
        sleep_calls = []
        with patch(
            "ml.llm_client._post_json",
            side_effect=[TimeoutError("slow"), successful_response()],
        ), patch("ml.llm_client.time.sleep", side_effect=sleep_calls.append):
            result = client.moderate(TEXT)
        self.assertEqual(result["source"], "api")
        self.assertFalse(result["degraded"])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(sleep_calls, [0.1])

    def test_4xx_does_not_retry_and_degrades(self):
        client = LLMClient(
            backend="deepseek",
            network_retries=2,
            retry_backoff=0.25,
        )
        sleep_calls = []
        with patch(
            "ml.llm_client._post_json",
            side_effect=http_error(401),
        ) as post, patch("ml.llm_client.time.sleep", side_effect=sleep_calls.append):
            result = client.moderate(TEXT)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(sleep_calls, [])
        self.assertEqual(result["source"], "mock")
        self.assertTrue(result["degraded"])
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["label"], "ad")

    def test_exhausted_retries_fall_back_with_metadata(self):
        client = LLMClient(
            backend="deepseek",
            network_retries=2,
            retry_backoff=0.25,
        )
        sleep_calls = []
        with patch(
            "ml.llm_client._post_json",
            side_effect=http_error(500),
        ), patch("ml.llm_client.time.sleep", side_effect=sleep_calls.append):
            result = client.moderate(TEXT)
        self.assertEqual(result["source"], "mock")
        self.assertTrue(result["degraded"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(len(sleep_calls), 2)
        self.assertEqual(result["label"], "ad")

    def test_mock_backend_still_has_no_network_attempt(self):
        client = LLMClient(backend="mock")
        with patch(
            "ml.llm_client._post_json",
            side_effect=AssertionError("network call"),
        ):
            result = client.moderate(TEXT)
        self.assertEqual(result["source"], "mock")
        self.assertFalse(result["degraded"])
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["label"], "ad")

    def test_network_attempts_sum_across_parse_retries(self):
        client = LLMClient(
            backend="deepseek",
            network_retries=1,
            retry_backoff=0.01,
            parse_retries=1,
        )
        bad = {
            "choices": [
                {"message": {"content": json.dumps({"label": "docs", "confidence": 0.5})}}
            ]
        }
        with patch(
            "ml.llm_client._post_json",
            side_effect=[bad, successful_response()],
        ), patch("ml.llm_client.time.sleep"):
            result = client.moderate(TEXT)
        self.assertEqual(result["retries"], 1)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["source"], "api")
        self.assertFalse(result["degraded"])

    def test_network_retry_defaults(self):
        with patch.dict(
            __import__("os").environ,
            {"LLM_BACKEND": "mock"},
            clear=True,
        ):
            client = LLMClient()
        self.assertEqual(client.network_retries, 2)
        self.assertEqual(client.retry_backoff, 0.25)


if __name__ == "__main__":
    unittest.main()
