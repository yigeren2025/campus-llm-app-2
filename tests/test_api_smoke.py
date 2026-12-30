"""API smoke, cache/batch and LLM degradation tests (commit unit 42)."""
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, DATA, ENGINE, N_I, N_U, R  # noqa: E402
from ml.llm_client import LLMClient  # noqa: E402

REQUIRED_FIELDS = {"item_id", "title", "category", "score", "reason"}
TEXT_NORMAL = "今晚七点图书馆自习，有人一起吗"
TEXT_AD = "出售论文答案，加微信"
TEXT_NORMAL_2 = "第二条审核记录"
USER_A = "u0318"
USER_B = "u0319"
USER_EMPTY = "u0320"


class SmokeBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._context = TestClient(app)
        cls.client = cls._context.__enter__()
        cls.original_llm = ENGINE["llm"]

    @classmethod
    def tearDownClass(cls):
        ENGINE["llm"] = cls.original_llm
        ENGINE["cache"].clear()
        ENGINE["explain_cache"].clear()
        ENGINE["audit"].clear()
        cls._context.__exit__(None, None, None)

    def setUp(self):
        self._saved_llm = ENGINE["llm"]
        ENGINE["llm"] = LLMClient(
            backend="mock", model="rule-mock", parse_retries=1
        )
        ENGINE["cache"].clear()
        ENGINE["explain_cache"].clear()
        ENGINE["audit"].clear()

    def tearDown(self):
        ENGINE["llm"] = self._saved_llm
        ENGINE["cache"].clear()
        ENGINE["explain_cache"].clear()
        ENGINE["audit"].clear()


class TestAPISmoke(SmokeBase):
    def test_login_success_404_and_empty_uid(self):
        response = self.client.post("/api/login", json={"user_id": "u0001"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(), {"user_id": "u0001", "name": "用户0001"}
        )
        for uid in ("u9999", ""):
            with self.subTest(uid=uid):
                bad = self.client.post("/api/login", json={"user_id": uid})
                self.assertEqual(bad.status_code, 404)
                self.assertIn("user not found", bad.json()["detail"])

    def test_publish_short_text_is_400(self):
        for text in ("", "abc", "   "):
            with self.subTest(text=text):
                response = self.client.post(
                    "/api/publish", json={"text": text}
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn("text too short", response.json()["detail"])
        self.assertEqual(self.client.get("/api/audit").json(), [])

    def test_publish_normal_text_creates_audit_with_metadata(self):
        response = self.client.post(
            "/api/publish", json={"text": TEXT_NORMAL}
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["published"])
        audit = payload["audit"]
        for key in (
            "label",
            "confidence",
            "evidence",
            "evidence_span",
            "source",
            "degraded",
            "retries",
            "attempts",
        ):
            self.assertIn(key, audit)
        self.assertEqual(audit["label"], "normal")
        self.assertEqual(audit["confidence"], 0.62)
        self.assertEqual(audit["evidence"], "")
        self.assertEqual(audit["evidence_span"], [0, 0])
        self.assertEqual(audit["source"], "mock")
        self.assertFalse(audit["degraded"])

        logs = self.client.get("/api/audit").json()
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["text"], TEXT_NORMAL)
        self.assertEqual(logs[0]["label"], "normal")

    def test_publish_ad_is_blocked_with_traceable_evidence(self):
        response = self.client.post(
            "/api/publish", json={"text": TEXT_AD}
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["published"])
        audit = payload["audit"]
        self.assertEqual(audit["label"], "ad")
        self.assertEqual(audit["source"], "mock")
        self.assertFalse(audit["degraded"])
        self.assertTrue(audit["evidence"])
        self.assertIn(audit["evidence"], TEXT_AD)
        start, end = audit["evidence_span"]
        self.assertEqual(TEXT_AD[start:end], audit["evidence"])
        logs = self.client.get("/api/audit").json()
        self.assertEqual(logs[-1]["text"], TEXT_AD)

    def test_recommend_filters_interacted_items_and_has_fields(self):
        user_id = USER_A
        response = self.client.get(
            "/api/recommend", params={"user_id": user_id, "k": 10}
        )
        self.assertEqual(response.status_code, 200, response.text)
        items = response.json()
        index = int(user_id[1:]) - 1
        available = int((R[index] == 0).sum())
        self.assertEqual(len(items), min(10, available))
        self.assertEqual(len({item["item_id"] for item in items}), len(items))
        for item in items:
            self.assertEqual(set(item), REQUIRED_FIELDS)
            self.assertIsInstance(item["item_id"], str)
            self.assertIsInstance(item["title"], str)
            self.assertIsInstance(item["category"], str)
            self.assertIsInstance(item["score"], (int, float))
            self.assertIsInstance(item["reason"], str)
        interacted = {
            f"i{j + 1:04d}" for j in np.where(R[index] > 0)[0]
        }
        self.assertEqual(
            {item["item_id"] for item in items} & interacted, set()
        )

    def test_recommend_k_larger_than_candidates_returns_all(self):
        response = self.client.get(
            "/api/recommend", params={"user_id": USER_EMPTY, "k": 70}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()), R.shape[1])

    def test_recommend_unknown_user_is_404(self):
        response = self.client.get(
            "/api/recommend", params={"user_id": "u9999", "k": 10}
        )
        self.assertEqual(response.status_code, 404)

    def test_batch_matches_single_user_requests(self):
        users = [USER_A, USER_B, USER_EMPTY]
        batch = self.client.post(
            "/api/recommend_batch", json={"user_ids": users, "k": 10}
        )
        self.assertEqual(batch.status_code, 200, batch.text)
        payload = batch.json()
        self.assertEqual(payload["k"], 10)
        self.assertEqual(set(payload["results"]), set(users))
        for user_id in users:
            with self.subTest(user_id=user_id):
                single = self.client.get(
                    "/api/recommend",
                    params={"user_id": user_id, "k": 10},
                )
                self.assertEqual(single.status_code, 200)
                self.assertEqual(payload["results"][user_id], single.json())

    def test_batch_empty_list_and_error_payloads(self):
        empty = self.client.post(
            "/api/recommend_batch", json={"user_ids": [], "k": 7}
        )
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json(), {"k": 7, "results": {}})

        bad_list = self.client.post(
            "/api/recommend_batch", json={"user_ids": USER_A, "k": 10}
        )
        self.assertEqual(bad_list.status_code, 400)
        unknown = self.client.post(
            "/api/recommend_batch",
            json={"user_ids": ["u9999"], "k": 10},
        )
        self.assertEqual(unknown.status_code, 404)
        bad_k = self.client.post(
            "/api/recommend_batch",
            json={"user_ids": [USER_A], "k": "not-an-int"},
        )
        self.assertEqual(bad_k.status_code, 400)

    def test_cache_hit_explain_reuse_and_clear(self):
        clear = self.client.post("/api/cache/clear")
        self.assertEqual(clear.status_code, 200)
        self.assertTrue(clear.json()["cleared"])

        calls_before = ENGINE["llm"].calls
        first = self.client.get(
            "/api/recommend", params={"user_id": USER_A, "k": 10}
        )
        self.assertEqual(first.status_code, 200)
        self.assertEqual(ENGINE["llm"].calls, calls_before + 10)
        self.assertIn("u0318:10", ENGINE["cache"])
        self.assertEqual(len(ENGINE["explain_cache"]), 10)

        calls_after_first = ENGINE["llm"].calls
        second = self.client.get(
            "/api/recommend", params={"user_id": USER_A, "k": 10}
        )
        self.assertEqual(second.json(), first.json())
        self.assertEqual(ENGINE["llm"].calls, calls_after_first)

        short = self.client.get(
            "/api/recommend", params={"user_id": USER_A, "k": 5}
        )
        self.assertEqual(short.status_code, 200)
        self.assertEqual(ENGINE["llm"].calls, calls_after_first)
        self.assertEqual(short.json(), first.json()[:5])

        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["cache_size"], 2)
        self.assertEqual(stats["explain_cache_size"], 10)
        self.assertTrue(stats["scores_ready"])

        cleared = self.client.post("/api/cache/clear")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["cache_size"], 0)
        self.assertEqual(cleared.json()["explain_cache_size"], 0)
        repeated = self.client.post("/api/cache/clear")
        self.assertEqual(repeated.status_code, 200)

        recovered = self.client.get(
            "/api/recommend", params={"user_id": USER_A, "k": 10}
        )
        self.assertEqual(recovered.status_code, 200)
        self.assertEqual(recovered.json(), first.json())

    def test_audit_limit_returns_newest_and_empty_is_list(self):
        self.assertEqual(self.client.get("/api/audit").json(), [])
        self.client.post("/api/publish", json={"text": TEXT_NORMAL})
        self.client.post("/api/publish", json={"text": TEXT_NORMAL_2})
        all_logs = self.client.get("/api/audit").json()
        self.assertEqual(len(all_logs), 2)
        limited = self.client.get("/api/audit", params={"limit": 1}).json()
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["text"], TEXT_NORMAL_2)

    def test_stats_fields(self):
        stats = self.client.get("/api/stats")
        self.assertEqual(stats.status_code, 200)
        payload = stats.json()
        self.assertEqual(payload["users"], N_U)
        self.assertEqual(payload["items"], N_I)
        self.assertEqual(payload["interactions"], len(DATA["inter"]))
        self.assertEqual(payload["llm_backend"], "mock")
        self.assertEqual(payload["llm_model"], "rule-mock")
        self.assertTrue(payload["scores_ready"])
        self.assertEqual(payload["cache_size"], 0)


class TestAPIDegradation(SmokeBase):
    def test_network_500_degrades_to_mock_with_evidence(self):
        failing = LLMClient(
            backend="deepseek",
            network_retries=0,
            retry_backoff=0.0,
            parse_retries=1,
        )
        ENGINE["llm"] = failing
        error = urllib.error.HTTPError(
            "http://127.0.0.1:8000/v1/chat/completions",
            500,
            "Server Error",
            {},
            None,
        )
        with patch("ml.llm_client._post_json", side_effect=error) as post:
            response = self.client.post(
                "/api/publish", json={"text": TEXT_AD}
            )
        self.assertEqual(post.call_count, 1)
        self.assertEqual(response.status_code, 200)
        audit = response.json()["audit"]
        self.assertTrue(audit["degraded"])
        self.assertEqual(audit["source"], "mock")
        self.assertEqual(audit["attempts"], 1)
        self.assertEqual(audit["label"], "ad")
        self.assertTrue(audit["evidence"])
        start, end = audit["evidence_span"]
        self.assertEqual(TEXT_AD[start:end], audit["evidence"])
        self.assertEqual(ENGINE["audit"][-1]["text"], TEXT_AD)
        self.assertEqual(ENGINE["audit"][-1]["source"], "mock")

    def test_http_4xx_is_not_retried_and_still_degrades(self):
        failing = LLMClient(
            backend="deepseek",
            network_retries=2,
            retry_backoff=0.0,
            parse_retries=1,
        )
        ENGINE["llm"] = failing
        error = urllib.error.HTTPError(
            "http://127.0.0.1:8000/v1/chat/completions",
            401,
            "Unauthorized",
            {},
            None,
        )
        with patch("ml.llm_client._post_json", side_effect=error) as post:
            response = self.client.post(
                "/api/publish", json={"text": TEXT_AD}
            )
        self.assertEqual(post.call_count, 1)
        self.assertEqual(response.status_code, 200)
        audit = response.json()["audit"]
        self.assertTrue(audit["degraded"])
        self.assertEqual(audit["source"], "mock")
        self.assertEqual(audit["attempts"], 1)

    def test_bad_json_retries_then_falls_back_without_500(self):
        bad = LLMClient(
            backend="mock", model="rule-mock", parse_retries=1
        )
        ENGINE["llm"] = bad
        with patch.object(bad, "chat", return_value="not json") as chat:
            response = self.client.post(
                "/api/publish", json={"text": TEXT_AD}
            )
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["published"])
        audit = payload["audit"]
        self.assertEqual(audit["label"], "normal")
        self.assertEqual(audit["confidence"], 0.0)
        self.assertEqual(audit["evidence"], "")
        self.assertEqual(audit["evidence_span"], [0, 0])
        self.assertEqual(audit["retries"], 1)


if __name__ == "__main__":
    unittest.main()
