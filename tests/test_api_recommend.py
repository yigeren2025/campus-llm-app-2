"""API tests for recommendation candidate filtering (commit unit 18)."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ["LLM_BACKEND"] = "mock"
os.environ.pop("LLM_BASE_URL", None)
os.environ.pop("LLM_MODEL", None)
os.environ.pop("LLM_API_KEY", None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app, ENGINE, R  # noqa: E402

REQUIRED_FIELDS = {"item_id", "title", "category", "score", "reason"}


class TestRecommendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._client_context = TestClient(app)
        cls.client = cls._client_context.__enter__()
        cls.user_ids = [f"u{i + 1:04d}" for i in range(R.shape[0])]

    @classmethod
    def tearDownClass(cls):
        cls._client_context.__exit__(None, None, None)

    def setUp(self):
        # Recommendations are memoized in the module-level ENGINE dict.
        ENGINE["cache"].clear()

    def test_uses_local_mock_llm(self):
        self.assertEqual(ENGINE["llm"].backend, "mock")

    def test_all_users_top10_never_returns_interacted_items(self):
        for i, user_id in enumerate(self.user_ids):
            response = self.client.get(
                "/api/recommend",
                params={"user_id": user_id, "k": 10},
            )
            self.assertEqual(
                response.status_code,
                200,
                f"{user_id} failed: {response.text}",
            )
            items = response.json()
            self.assertIsInstance(items, list)
            returned_ids = [item["item_id"] for item in items]
            self.assertEqual(len(returned_ids), len(set(returned_ids)))
            interacted_ids = {
                f"i{j + 1:04d}" for j in np.where(R[i] > 0)[0]
            }
            self.assertEqual(
                set(returned_ids) & interacted_ids,
                set(),
                f"{user_id} returned interacted items",
            )
            available = int((R[i] == 0).sum())
            self.assertEqual(len(items), min(10, available))

    def test_k_larger_than_available_returns_all_available_candidates(self):
        interaction_counts = R.sum(axis=1).astype(int)
        max_user_index = int(np.argmax(interaction_counts))
        user_id = self.user_ids[max_user_index]
        available = int(R.shape[1] - interaction_counts[max_user_index])
        k = available + 10
        response = self.client.get(
            "/api/recommend",
            params={"user_id": user_id, "k": k},
        )
        self.assertEqual(response.status_code, 200, response.text)
        items = response.json()
        self.assertIsInstance(items, list)
        self.assertEqual(len(items), available)

    def test_k_larger_than_all_candidates_returns_full_pool(self):
        # u0320 has no interactions, so all 60 items are candidates.
        user_id = self.user_ids[-1]
        response = self.client.get(
            "/api/recommend",
            params={"user_id": user_id, "k": 70},
        )
        self.assertEqual(response.status_code, 200, response.text)
        items = response.json()
        self.assertEqual(len(items), R.shape[1])

    def test_unknown_user_returns_404(self):
        response = self.client.get(
            "/api/recommend",
            params={"user_id": "u9999", "k": 10},
        )
        self.assertEqual(response.status_code, 404)

    def test_response_has_expected_fields(self):
        # u0320 has no interactions in the baseline data, so it can receive k items.
        user_id = self.user_ids[-1]
        response = self.client.get(
            "/api/recommend",
            params={"user_id": user_id, "k": 5},
        )
        self.assertEqual(response.status_code, 200, response.text)
        items = response.json()
        self.assertIsInstance(items, list)
        self.assertEqual(len(items), 5)
        for item in items:
            self.assertEqual(set(item), REQUIRED_FIELDS)
            self.assertIsInstance(item["item_id"], str)
            self.assertIsInstance(item["title"], str)
            self.assertIsInstance(item["category"], str)
            self.assertIsInstance(item["score"], (int, float))
            self.assertIsInstance(item["reason"], str)


if __name__ == "__main__":
    unittest.main()
