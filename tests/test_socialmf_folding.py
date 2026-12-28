"""Unit tests for SocialMF cold-start folding-in (commit unit 17)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from recommend import SocialMF  # noqa: E402


class TestSocialMFFolding(unittest.TestCase):
    def setUp(self):
        # 4 列：用户 0 无训练交互（冷启动），用户 1/2 各有 3 条交互（普通用户）。
        self.R = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
            ]
        )
        self.W = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        )
        self.params = dict(
            k=2, epochs=2, lr=0.1, lam=0.05, alpha=0.5, seed=0,
            social_factor=2.0, normalize_social=False,
        )

    def test_default_folding_is_off(self):
        self.assertFalse(SocialMF().folding_in)

    def test_only_cold_users_are_replaced(self):
        plain = SocialMF(**self.params, folding_in=False).fit(self.R, self.W)
        folded = SocialMF(**self.params, folding_in=True).fit(self.R, self.W)

        np.testing.assert_allclose(folded.P_[1:], plain.P_[1:], atol=1e-12)
        self.assertFalse(np.allclose(folded.P_[0], plain.P_[0]))

        cold_p = plain.P_[0]
        d0 = self.W[0].sum()
        expected = (self.W[0][:, None] * plain.P_).sum(axis=0) / (d0 + 1e-9)
        np.testing.assert_allclose(folded.P_[0], expected, atol=1e-12)
        self.assertFalse(np.array_equal(folded.P_[0], cold_p))

    def test_cold_set_uses_training_interaction_counts(self):
        model = SocialMF(**self.params, folding_in=True).fit(self.R, self.W)
        np.testing.assert_array_equal(
            model.train_interactions_, (self.R > 0).sum(axis=1)
        )
        self.assertEqual(int(model.train_interactions_[0]), 0)
        self.assertGreaterEqual(int(model.train_interactions_[1]), 3)

    def test_zero_degree_cold_user_is_unchanged(self):
        W = np.zeros_like(self.W)
        plain = SocialMF(**self.params, folding_in=False).fit(self.R, W)
        folded = SocialMF(**self.params, folding_in=True).fit(self.R, W)
        np.testing.assert_allclose(folded.P_, plain.P_, atol=1e-12)

    def test_folding_turns_cold_user_toward_a_neighbor(self):
        plain = SocialMF(**self.params, folding_in=False).fit(self.R, self.W)
        folded = SocialMF(**self.params, folding_in=True).fit(self.R, self.W)
        before = np.linalg.norm(plain.P_[0] - plain.P_[1])
        after = np.linalg.norm(folded.P_[0] - folded.P_[1])
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
