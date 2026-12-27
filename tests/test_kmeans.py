"""Unit tests for the K-Means first-iteration/convergence fix (commit unit 13)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from cluster import kmeans  # noqa: E402


class TestKMeansFix(unittest.TestCase):
    def setUp(self):
        self.X = np.array(
            [
                [0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
                [10.0, 10.0], [10.1, 10.0], [10.0, 10.1],
                [0.0, 10.0], [0.0, 10.1], [0.1, 10.0],
            ]
        )

    def test_fixed_seed_is_reproducible(self):
        first = kmeans(self.X, 3, seed=7, return_history=True)
        second = kmeans(self.X, 3, seed=7, return_history=True)
        self.assertTrue(np.array_equal(first[0], second[0]))
        np.testing.assert_allclose(first[1], second[1], atol=1e-12)
        self.assertAlmostEqual(first[2], second[2], places=12)
        self.assertEqual(first[3], second[3])

    def test_history_is_recorded_and_matches_final_inertia(self):
        labels, centers, inertia, history = kmeans(
            self.X, 3, seed=7, return_history=True
        )
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(history[-1], inertia)
        self.assertTrue(all(np.isfinite(value) for value in history))
        for before, after in zip(history, history[1:]):
            self.assertLessEqual(after, before + 1e-12)

    def test_default_return_keeps_three_values(self):
        result = kmeans(self.X, 3, seed=7)
        self.assertEqual(len(result), 3)

    def test_first_iteration_runs_even_when_all_points_share_cluster(self):
        # 所有点相同且 k=2 时，第一次分配必然全部是 cluster 0。
        # 旧实现用 0 初始化 labels，会在更新质心前直接 break。
        X = np.zeros((6, 2), dtype=float)
        labels, centers, inertia, history = kmeans(
            X, 2, seed=0, return_history=True
        )
        self.assertTrue((labels == 0).all())
        self.assertEqual(history[0], 0.0)
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(inertia, history[-1])


if __name__ == "__main__":
    unittest.main()
