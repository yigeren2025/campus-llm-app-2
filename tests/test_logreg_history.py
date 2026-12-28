"""Unit tests for logistic-regression history and eval callback (commit unit 12)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from supervised import LogisticRegression  # noqa: E402


def _loss(model, X, y):
    proba = model.predict_proba(X)
    ce = -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)).mean()
    return float(ce + 0.5 * model.l2 * float((model.w_ ** 2).sum()))


class TestLogisticHistory(unittest.TestCase):
    def setUp(self):
        self.X = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.8, 0.2, 0.0],
                [0.0, 1.0, 0.0],
                [0.2, 0.8, 0.0],
                [0.0, 0.0, 1.0],
                [0.1, 0.0, 0.9],
            ]
        )
        self.y = np.array([0, 0, 1, 1, 2, 2], dtype=int)
        self.epochs = 8

    def test_default_does_not_record_history(self):
        model = LogisticRegression(
            lr=0.5, epochs=self.epochs, l2=0.01
        ).fit(self.X, self.y)
        self.assertFalse(model.record_history)
        self.assertEqual(model.loss_history_, [])

    def test_record_history_without_eval_fn_has_full_history(self):
        model = LogisticRegression(
            lr=0.5, epochs=self.epochs, l2=0.01, record_history=True
        ).fit(self.X, self.y)
        self.assertEqual(len(model.loss_history_), self.epochs)
        self.assertTrue(
            all(isinstance(value, float) for value in model.loss_history_)
        )

    def test_history_has_one_float_per_epoch_matching_current_weights(self):
        model = LogisticRegression(
            lr=0.5, epochs=self.epochs, l2=0.01, record_history=True
        )
        observed_epochs = []
        observed_values = []

        def eval_fn(epoch, current_model):
            observed_epochs.append(epoch)
            self.assertEqual(len(current_model.loss_history_), epoch + 1)
            self.assertIsInstance(current_model.loss_history_[epoch], float)
            observed_values.append(
                _loss(current_model, self.X, self.y)
            )
            self.assertAlmostEqual(
                current_model.loss_history_[epoch],
                observed_values[-1],
                places=12,
            )

        model.fit(self.X, self.y, eval_fn=eval_fn)

        self.assertEqual(len(model.loss_history_), self.epochs)
        self.assertTrue(
            all(isinstance(value, float) for value in model.loss_history_)
        )
        self.assertEqual(observed_epochs, list(range(self.epochs)))

    def test_eval_fn_called_once_per_epoch_without_history(self):
        calls = []
        model = LogisticRegression(
            lr=0.5, epochs=self.epochs, l2=0.01, record_history=False
        )

        def eval_fn(epoch, current_model):
            calls.append(epoch)
            self.assertEqual(current_model.loss_history_, [])

        model.fit(self.X, self.y, eval_fn=eval_fn)
        self.assertEqual(calls, list(range(self.epochs)))

    def test_history_does_not_change_training(self):
        plain = LogisticRegression(
            lr=0.5, epochs=self.epochs, l2=0.05, record_history=False
        ).fit(self.X, self.y)
        recorded = LogisticRegression(
            lr=0.5, epochs=self.epochs, l2=0.05, record_history=True
        ).fit(self.X, self.y)

        np.testing.assert_allclose(plain.w_, recorded.w_, atol=1e-12)
        np.testing.assert_allclose(plain.b_, recorded.b_, atol=1e-12)
        np.testing.assert_array_equal(plain.predict(self.X), recorded.predict(self.X))


if __name__ == "__main__":
    unittest.main()
