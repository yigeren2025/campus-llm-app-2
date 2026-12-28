"""Unit tests for the SocialMF social-gradient sign fix (commit unit 15)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from recommend import SocialMF  # noqa: E402


class TestSocialMFGradient(unittest.TestCase):
    def setUp(self):
        self.R = np.zeros((2, 1), dtype=np.float64)
        self.W = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    def test_social_step_matches_negative_gradient_with_factor_two(self):
        # R 全 0 时没有交互更新，只剩社交项，便于精确核对公式。
        model = SocialMF(
            k=2, epochs=1, lr=0.1, lam=0.0, alpha=0.5, seed=0,
            social_factor=2.0,
        )
        model.fit(self.R, self.W)

        rng = np.random.default_rng(0)
        initial_p = rng.normal(0, 0.1, (2, 2))
        rng.normal(0, 0.1, (1, 2))  # 同一个 rng 还生成 Q；这里只用来对齐随机序列。
        expected_p = initial_p.copy()
        for i in range(2):
            diff = (self.W[i][:, None] * (expected_p[i] - expected_p)).sum(axis=0)
            expected_p[i] -= 0.1 * 0.5 * 2.0 * diff

        np.testing.assert_allclose(model.P_, expected_p, atol=1e-12)

    def test_connected_users_move_closer(self):
        model = SocialMF(
            k=2, epochs=1, lr=0.1, lam=0.0, alpha=0.5, seed=0,
            social_factor=2.0,
        )
        rng = np.random.default_rng(0)
        initial_p = rng.normal(0, 0.1, (2, 2))
        before = np.linalg.norm(initial_p[0] - initial_p[1])
        model.fit(self.R, self.W)
        after = np.linalg.norm(model.P_[0] - model.P_[1])
        self.assertLess(after, before)

    def test_default_social_factor_is_two(self):
        self.assertEqual(SocialMF().social_factor, 2.0)


if __name__ == "__main__":
    unittest.main()
