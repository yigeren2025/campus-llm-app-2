"""API cache, precomputed scores and batch recommendation tests (unit 37)."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["LLM_BACKEND"] = "mock"
os.environ.pop("LLM_BASE_URL", None)
os.environ.pop("LLM_MODEL", None)
os.environ.pop("LLM_API_KEY", None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app, ENGINE, R  # noqa: E402


class TestRecommendCaching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._context = TestClient(app)
        cls.client = cls._context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._context.__exit__(None, None, None)

    def setUp(self):
        ENGINE["cache"].clear()
        ENGINE["explain_cache"].clear()

    def test_scores_and_items_are_precomputed_at_startup(self):
        self.assertEqual(ENGINE["scores"].shape, R.shape)
        self.assertTrue(ENGINE["items"])
        self.assertEqual(len(ENGINE["user_ids"]), R.shape[0])

    def test_recommend_does_not_recompute_score_matrix(self):
        with patch.object(
            ENGINE["rec"], "score", side_effect=AssertionError("score() called")
        ):
            response = self.client.get(
                "/api/recommend", params={"user_id": "u0320", "k": 10}
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()), 10)

    def test_repeated_request_hits_cache_and_does_not_reexplain(self):
        first = self.client.get(
            "/api/recommend", params={"user_id": "u0320", "k": 10}
        )
        self.assertEqual(first.status_code, 200, first.text)
        calls = ENGINE["llm"].calls
        second = self.client.get(
            "/api/recommend", params={"user_id": "u0320", "k": 10}
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json(), first.json())
        self.assertEqual(ENGINE["llm"].calls, calls)
        self.assertIn("u0320:10", ENGINE["cache"])

    def test_explanations_are_reused_across_k(self):
        first = self.client.get(
            "/api/recommend", params={"user_id": "u0318", "k": 10}
        )
        self.assertEqual(first.status_code, 200)
        calls = ENGINE["llm"].calls
        second = self.client.get(
            "/api/recommend", params={"user_id": "u0318", "k": 5}
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(ENGINE["llm"].calls, calls)
        self.assertEqual(second.json(), first.json()[:5])

    def test_batch_matches_single_user_results(self):
        users = ["u0318", "u0319", "u0320"]
        batch = self.client.post(
            "/api/recommend_batch", json={"user_ids": users, "k": 7}
        )
        self.assertEqual(batch.status_code, 200, batch.text)
        payload = batch.json()
        self.assertEqual(payload["k"], 7)
        self.assertEqual(set(payload["results"]), set(users))
        for uid in users:
            single = self.client.get(
                "/api/recommend", params={"user_id": uid, "k": 7}
            )
            self.assertEqual(single.status_code, 200)
            self.assertEqual(payload["results"][uid], single.json())

    def test_batch_rejects_bad_payload_and_unknown_user(self):
        bad = self.client.post(
            "/api/recommend_batch", json={"user_ids": "u0001", "k": 10}
        )
        self.assertEqual(bad.status_code, 400)
        unknown = self.client.post(
            "/api/recommend_batch", json={"user_ids": ["u9999"], "k": 10}
        )
        self.assertEqual(unknown.status_code, 404)

    def test_cache_clear_endpoint_empties_both_caches(self):
        self.client.get("/api/recommend", params={"user_id": "u0320", "k": 10})
        self.assertTrue(ENGINE["cache"])
        self.assertTrue(ENGINE["explain_cache"])
        response = self.client.post("/api/cache/clear")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["cleared"])
        self.assertEqual(ENGINE["cache"], {})
        self.assertEqual(ENGINE["explain_cache"], {})

    def test_stats_reports_cache_sizes_and_scores_ready(self):
        self.client.get("/api/recommend", params={"user_id": "u0320", "k": 10})
        stats = self.client.get("/api/stats").json()
        self.assertTrue(stats["scores_ready"])
        self.assertEqual(stats["cache_size"], 1)
        self.assertEqual(stats["explain_cache_size"], 10)


if __name__ == "__main__":
    unittest.main()
