"""Unit tests for the SocialMF normalize_social switch (commit unit 16)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from recommend import SocialMF  # noqa: E402


def _reference_fit(
    R,
    W,
    normalize_social,
    k=2,
    epochs=1,
    lr=0.1,
    lam=0.05,
    alpha=0.5,
    seed=0,
    social_factor=2.0,
):
    """独立实现 #15 的更新顺序，作为 normalize_social 两分支的公式基准。"""
    rng = np.random.default_rng(seed)
    n, m = R.shape
    P = rng.normal(0, 0.1, (n, k))
    Q = rng.normal(0, 0.1, (m, k))
    D = W.sum(axis=1)
    for _ in range(epochs):
        for i in range(n):
            for j in np.where(R[i] > 0)[0]:
                err = R[i, j] - P[i] @ Q[j]
                P[i] += lr * (err * Q[j] - lam * P[i])
                Q[j] += lr * (err * P[i] - lam * Q[j])
            if D[i] > 0:
                diff = (W[i][:, None] * (P[i] - P)).sum(axis=0)
                if normalize_social:
                    diff = diff / (D[i] + 1e-9)
                P[i] -= lr * alpha * social_factor * diff
    return P, Q


class TestSocialMFNormalize(unittest.TestCase):
    def setUp(self):
        self.R = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        self.W = np.array([[0.0, 1.0], [1.0, 0.0]])
        self.params = {
            "k": 2,
            "epochs": 1,
            "lr": 0.1,
            "lam": 0.05,
            "alpha": 0.5,
            "seed": 0,
            "social_factor": 2.0,
        }

    def test_normalize_social_defaults_to_false(self):
        self.assertFalse(SocialMF().normalize_social)

    def test_default_path_matches_reference_without_normalization(self):
        model = SocialMF(**self.params).fit(self.R, self.W)
        expected_p, expected_q = _reference_fit(
            self.R, self.W, normalize_social=False
        )
        self.assertFalse(model.normalize_social)
        np.testing.assert_allclose(model.P_, expected_p, atol=1e-12)
        np.testing.assert_allclose(model.Q_, expected_q, atol=1e-12)

    def test_normalized_path_matches_degree_scaled_reference(self):
        model = SocialMF(
            **self.params, normalize_social=True
        ).fit(self.R, self.W)
        expected_p, expected_q = _reference_fit(
            self.R, self.W, normalize_social=True
        )
        self.assertTrue(model.normalize_social)
        np.testing.assert_allclose(model.P_, expected_p, atol=1e-12)
        np.testing.assert_allclose(model.Q_, expected_q, atol=1e-12)

    def test_high_degree_user_step_is_divided_by_degree(self):
        R = np.zeros((3, 1))
        W = np.array(
            [
                [0.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        )
        rng = np.random.default_rng(0)
        initial_p = rng.normal(0, 0.1, (3, 2))
        rng.normal(0, 0.1, (1, 2))

        base = SocialMF(
            k=2,
            epochs=1,
            lr=0.1,
            lam=0.0,
            alpha=0.5,
            seed=0,
            social_factor=2.0,
            normalize_social=False,
        ).fit(R, W)
        normalized = SocialMF(
            k=2,
            epochs=1,
            lr=0.1,
            lam=0.0,
            alpha=0.5,
            seed=0,
            social_factor=2.0,
            normalize_social=True,
        ).fit(R, W)

        step_base = base.P_[0] - initial_p[0]
        step_normalized = normalized.P_[0] - initial_p[0]
        degree = W[0].sum()
        np.testing.assert_allclose(
            step_normalized, step_base / (degree + 1e-9), atol=1e-12
        )
        self.assertLess(
            np.linalg.norm(step_normalized),
            np.linalg.norm(step_base),
        )

    def test_normalized_connected_users_move_closer(self):
        R = np.zeros((2, 1))
        W = np.array([[0.0, 1.0], [1.0, 0.0]])
        rng = np.random.default_rng(0)
        initial_p = rng.normal(0, 0.1, (2, 2))
        rng.normal(0, 0.1, (1, 2))

        model = SocialMF(
            k=2,
            epochs=1,
            lr=0.1,
            lam=0.0,
            alpha=0.5,
            seed=0,
            social_factor=2.0,
            normalize_social=True,
        ).fit(R, W)
        before = np.linalg.norm(initial_p[0] - initial_p[1])
        after = np.linalg.norm(model.P_[0] - model.P_[1])
        self.assertLess(after, before)

    def test_zero_degree_user_has_no_social_update(self):
        R = np.zeros((2, 1))
        W = np.zeros((2, 2))
        model = SocialMF(
            k=2,
            epochs=1,
            lr=0.1,
            lam=0.0,
            alpha=0.5,
            seed=0,
            normalize_social=True,
        ).fit(R, W)
        rng = np.random.default_rng(0)
        initial_p = rng.normal(0, 0.1, (2, 2))
        np.testing.assert_allclose(model.P_, initial_p, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
