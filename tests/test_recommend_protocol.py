"""Unit tests for the recommendation holdout and candidate protocol (unit 25)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from exp_recommend import build_protocol  # noqa: E402


class TestRecommendationProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.rows, cls.Rtr, cls.Rte = build_protocol(ROOT / "data")

    def test_split_counts_and_disjoint(self):
        p = self.protocol
        self.assertEqual(p["data"]["n_users"], 320)
        self.assertEqual(p["data"]["n_items"], 60)
        self.assertEqual(p["split"]["n_train_interactions"], 4320)
        self.assertEqual(p["split"]["n_test_interactions"], 970)
        self.assertEqual(int((self.Rtr * self.Rte).sum()), 0)
        self.assertTrue(p["checks"]["train_test_disjoint"])
        self.assertTrue(p["checks"]["train_plus_test_equals_R"])

    def test_candidate_set_excludes_only_training_items(self):
        candidates = (self.Rtr == 0).sum(axis=1)
        self.assertEqual(int(candidates.sum()), 14880)
        self.assertEqual(int(candidates.min()), 12)
        self.assertEqual(int(candidates.max()), 60)
        self.assertAlmostEqual(float(candidates.mean()), 46.5, places=6)
        self.assertTrue(
            np.array_equal(
                (self.Rte > 0) & (self.Rtr == 0),
                (self.Rte > 0),
            )
        )

    def test_cold_start_definition_uses_training_interactions(self):
        cold = (self.Rtr > 0).sum(axis=1) < 3
        self.assertEqual(int(cold.sum()), 20)
        self.assertEqual(self.protocol["cold_start"]["cold_users"], 20)
        self.assertEqual(self.protocol["cold_start"]["warm_users"], 300)

    def test_checks_and_reproducibility(self):
        checks = self.protocol["checks"]
        self.assertTrue(checks["train_test_disjoint"])
        self.assertTrue(checks["train_plus_test_equals_R"])
        self.assertTrue(checks["all_test_positives_in_candidates"])
        self.assertTrue(checks["candidate_definition_uses_only_train"])
        self.assertFalse(checks["test_used_in_candidate_generation"])
        self.assertFalse(checks["test_used_in_model_training"])
        protocol2, rows2, Rtr2, Rte2 = build_protocol(ROOT / "data")
        self.assertEqual(protocol2, self.protocol)
        self.assertEqual(rows2, self.rows)
        self.assertTrue(np.array_equal(self.Rtr, Rtr2))
        self.assertTrue(np.array_equal(self.Rte, Rte2))

    def test_per_user_rows_and_candidate_counts(self):
        self.assertEqual(len(self.rows), 320)
        for row, i in zip(self.rows, range(320)):
            self.assertEqual(row["user_id"], f"u{i + 1:04d}")
            self.assertEqual(
                row["candidate_count"],
                self.protocol["data"]["n_items"] - row["train_interactions"],
            )
            self.assertEqual(
                row["all_test_in_candidates"],
                row["test_positive_in_candidates"] == row["test_interactions"],
            )
            self.assertEqual(row["cold_start"], row["train_interactions"] < 3)


if __name__ == "__main__":
    unittest.main()
