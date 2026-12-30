"""Quality-gate regression tests for algorithms and metrics (unit 41)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from cluster import kmeans  # noqa: E402
from data import stratified_holdout_indices  # noqa: E402
from llm_client import extract_evidence_span  # noqa: E402
from metrics import classification_metrics  # noqa: E402
from recommend import SocialMF  # noqa: E402
from supervised import LogisticRegression  # noqa: E402


class TestAlgorithmQuality(unittest.TestCase):
    def test_logistic_regression_converges_on_separable_toy_data(self):
        X = np.array([
            [-2.0, 0.0], [-1.0, 0.0], [-1.0, 1.0],
            [1.0, 0.0], [2.0, 0.0], [1.0, -1.0],
        ])
        y = np.array([0, 0, 0, 1, 1, 1], dtype=int)
        model = LogisticRegression(
            lr=0.5, epochs=300, l2=0.0, record_history=True
        ).fit(X, y)
        self.assertEqual(model.predict(X).tolist(), y.tolist())
        self.assertTrue(np.isfinite(model.loss_history_).all())
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])

    def test_kmeans_first_update_matches_hand_calculation(self):
        X = np.array([[0.0], [1.0], [10.0], [11.0]])
        labels, centers, inertia, history = kmeans(
            X, 2, seed=1, iters=1, return_history=True
        )
        # seed=1 初始质心是 X[1]=1 和 X[2]=10；首轮分配后均值应为 0.5 / 10.5。
        self.assertEqual(labels.tolist(), [0, 0, 1, 1])
        np.testing.assert_allclose(centers, [[0.5], [10.5]])
        np.testing.assert_allclose([inertia], [1.0], atol=1e-12)
        self.assertEqual(len(history), 1)

    def test_socialmf_social_step_matches_negative_gradient(self):
        R = np.zeros((2, 1), dtype=np.float64)
        W = np.array([[0.0, 1.0], [1.0, 0.0]])
        model = SocialMF(
            k=1, epochs=1, lr=0.1, lam=0.0, alpha=0.5, seed=0
        ).fit(R, W)
        rng = np.random.default_rng(0)
        P = rng.normal(0.0, 0.1, (2, 1))
        for i in range(2):
            diff = (W[i][:, None] * (P[i] - P)).sum(axis=0)
            P[i] -= 0.1 * 0.5 * 2.0 * diff
        np.testing.assert_allclose(model.P_, P, atol=1e-12)

    def test_socialmf_folding_replaces_only_cold_users_with_neighbor_mean(self):
        R = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        W = np.array([[0.0, 1.0], [1.0, 0.0]])
        model = SocialMF(
            k=2, epochs=0, seed=0, folding_in=True, cold_min_inter=3
        ).fit(R, W)
        np.testing.assert_allclose(model.P_[0], model.P_[1])

    def test_metrics_hand_calculation(self):
        result = classification_metrics(
            [0, 0, 1, 1, 2, 2],
            [0, 1, 1, 1, 2, 0],
        )
        self.assertEqual(result["accuracy"], 0.6667)
        self.assertEqual(result["macro_f1"], 0.6556)
        self.assertEqual(
            result["per_class_f1"],
            {"0": 0.5, "1": 0.8, "2": 0.6667},
        )

    def test_holdout_split_is_stratified_and_disjoint(self):
        y = np.array([0] * 10 + [1] * 5 + [2] * 5)
        train, test = stratified_holdout_indices(y, 0.2, 2026)
        self.assertEqual(len(train) + len(test), len(y))
        self.assertEqual(len(set(train.tolist()) & set(test.tolist())), 0)
        for label, expected_train, expected_test in ((0, 8, 2), (1, 4, 1), (2, 4, 1)):
            self.assertEqual(int((y[train] == label).sum()), expected_train)
            self.assertEqual(int((y[test] == label).sum()), expected_test)

    def test_evidence_extraction_returns_span_and_empty_for_normal(self):
        self.assertEqual(
            extract_evidence_span("出售论文答案，加微信", "ad"),
            ("论文答案", [2, 6]),
        )
        self.assertEqual(extract_evidence_span("普通文本", "normal"), ("", [0, 0]))
        evidence, span = extract_evidence_span("你脑子有病", "abuse")
        self.assertEqual(evidence, "脑子有病")
        self.assertEqual("你脑子有病"[span[0]:span[1]], evidence)


if __name__ == "__main__":
    unittest.main()
