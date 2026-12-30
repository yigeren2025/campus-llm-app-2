"""LLM mock-backend configuration tests (commit unit 31)."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.llm_client import LLMClient, PROFILES  # noqa: E402


class TestLLMMockProfile(unittest.TestCase):
    def test_mock_profile_is_registered(self):
        self.assertEqual(PROFILES["mock"], ("", "rule-mock"))

    def test_default_client_is_offline_rule_mock(self):
        with patch.dict(os.environ, {}, clear=True):
            client = LLMClient()
        self.assertEqual(client.backend, "mock")
        self.assertEqual(client.model, "rule-mock")
        self.assertEqual(client.base_url, "")

    def test_mock_chat_never_calls_network(self):
        with patch("ml.llm_client._post_json", side_effect=AssertionError("network call")):
            client = LLMClient(backend="mock")
            raw = client.chat([{"role": "user", "content": "代写论文 加微信"}])
        self.assertEqual(json.loads(raw)["label"], "ad")
        self.assertEqual(client.calls, 1)

    def test_moderate_uses_mock_profile(self):
        client = LLMClient(backend="mock")
        result = client.moderate("出售论文答案，加微信")
        self.assertEqual(result["label"], "ad")
        self.assertIn("evidence", result)

    def test_configured_backends_keep_their_own_default_model(self):
        self.assertEqual(LLMClient(backend="deepseek").model, "deepseek-chat")
        self.assertEqual(LLMClient(backend="local").model, "Qwen2.5-7B-Instruct")
        self.assertEqual(LLMClient(backend="ollama").model, "qwen2.5:7b")

    def test_report_model_matches_mock_backend(self):
        report = json.loads((ROOT / "reports" / "llm.json").read_text(encoding="utf-8"))
        self.assertEqual(report["backend"], "mock")
        self.assertEqual(report["model"], "rule-mock")


if __name__ == "__main__":
    unittest.main()
