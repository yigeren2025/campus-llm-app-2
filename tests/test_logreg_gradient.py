"""Unit tests for the logistic-regression gradient fix (commit unit 11)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from supervised import LogisticRegression  # noqa: E402


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _onehot(y, n_cls):
    out = np.zeros((len(y), n_cls))
    out[np.arange(len(y)), y] = 1.0
    return out


def _loss(model, X, y):
    proba = model.predict_proba(X)
    ce = -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)).mean()
    return ce + 0.5 * model.l2 * float((model.w_ ** 2).sum())


class TestLogisticGradient(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.y = np.array([0, 1, 2], dtype=int)
        self.n_cls = 3

    def test_default_is_mean_and_matches_hand_calculation(self):
        model = LogisticRegression(lr=1.0, epochs=1, l2=0.0).fit(self.X, self.y)
        proba = np.full((len(self.y), self.n_cls), 1.0 / self.n_cls)
        err = proba - _onehot(self.y, self.n_cls)
        expected_w = -(self.X.T @ err) / len(self.y)
        expected_b = -err.mean(axis=0)
        np.testing.assert_allclose(model.w_, expected_w, atol=1e-12)
        np.testing.assert_allclose(model.b_, expected_b, atol=1e-12)
        self.assertEqual(model.grad_reduction, "mean")

    def test_legacy_matches_old_buggy_update(self):
        model = LogisticRegression(
            lr=1.0, epochs=1, l2=0.0, grad_reduction="legacy"
        ).fit(self.X, self.y)
        proba = np.full((len(self.y), self.n_cls), 1.0 / self.n_cls)
        err = proba - _onehot(self.y, self.n_cls)
        expected_w = -(self.X.T @ err)
        expected_b = -err.mean(axis=0)
        np.testing.assert_allclose(model.w_, expected_w, atol=1e-12)
        np.testing.assert_allclose(model.b_, expected_b, atol=1e-12)

    def test_mean_gradient_matches_finite_difference(self):
        n, d = self.X.shape
        w0 = np.zeros((d, self.n_cls))
        b0 = np.zeros(self.n_cls)
        proba = np.full((n, self.n_cls), 1.0 / self.n_cls)
        err = proba - _onehot(self.y, self.n_cls)
        analytic_w = (self.X.T @ err) / n
        analytic_b = err.mean(axis=0)

        def loss(w, b):
            p = _softmax(self.X @ w + b)
            return -np.log(
                np.clip(p[np.arange(n), self.y], 1e-12, 1.0)
            ).mean()

        eps = 1e-6
        numeric_w = np.zeros_like(w0)
        numeric_b = np.zeros_like(b0)
        for i in range(d):
            for c in range(self.n_cls):
                wp = w0.copy()
                wm = w0.copy()
                wp[i, c] += eps
                wm[i, c] -= eps
                numeric_w[i, c] = (loss(wp, b0) - loss(wm, b0)) / (2 * eps)
        for c in range(self.n_cls):
            bp = b0.copy()
            bm = b0.copy()
            bp[c] += eps
            bm[c] -= eps
            numeric_b[c] = (loss(w0, bp) - loss(w0, bm)) / (2 * eps)

        np.testing.assert_allclose(analytic_w, numeric_w, atol=1e-6)
        np.testing.assert_allclose(analytic_b, numeric_b, atol=1e-6)

    def test_mean_loss_decreases(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 4))
        # 三个类别由第一维阈值决定，保证存在可学习信号。
        y = np.digitize(X[:, 0], [-0.5, 0.5]).astype(int)
        initial = LogisticRegression(
            lr=0.2, epochs=0, l2=0.001, grad_reduction="mean"
        ).fit(X, y)
        trained = LogisticRegression(
            lr=0.2, epochs=200, l2=0.001, grad_reduction="mean"
        ).fit(X, y)
        self.assertLess(_loss(trained, X, y), _loss(initial, X, y))

    def test_invalid_gradient_mode_rejected(self):
        with self.assertRaises(ValueError):
            LogisticRegression(grad_reduction="bogus")


if __name__ == "__main__":
    unittest.main()
