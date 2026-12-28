"""Unit tests for shared classification and clustering metrics (commit unit 19)."""
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from metrics import (  # noqa: E402
    classification_metrics,
    mean_std,
    normalized_mutual_info,
    purity,
)


class TestClassificationMetrics(unittest.TestCase):
    def test_accuracy_macro_f1_and_per_class_f1(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 2, 2, 2])
        result = classification_metrics(y_true, y_pred)
        self.assertAlmostEqual(result["accuracy"], 0.8333, places=4)
        self.assertAlmostEqual(result["macro_f1"], 0.8222, places=4)
        self.assertEqual(result["per_class_f1"], {"0": 1.0, "1": 0.6667, "2": 0.8})

    def test_matches_legacy_formula_on_current_style_inputs(self):
        # 旧 train.metrics 只按 y_true 中出现类别平均；当 y_pred 的类别集合不超出
        # y_true 时，两者应一致。
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 2, 2, 2])
        f1s = []
        for c in set(y_true):
            tp = int(((y_true == c) & (y_pred == c)).sum())
            fp = int(((y_true != c) & (y_pred == c)).sum())
            fn = int(((y_true == c) & (y_pred != c)).sum())
            f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        legacy_macro = round(float(np.mean(f1s)), 4)
        result = classification_metrics(y_true, y_pred)
        self.assertEqual(result["macro_f1"], legacy_macro)
        self.assertEqual(result["accuracy"], round(float((y_true == y_pred).mean()), 4))

    def test_empty_input(self):
        result = classification_metrics(np.array([]), np.array([]))
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["macro_f1"], 0.0)
        self.assertEqual(result["per_class_f1"], {})


class TestClusteringMetrics(unittest.TestCase):
    def test_purity(self):
        y_true = np.array([0, 0, 1, 1, 2])
        y_pred = np.array([0, 0, 0, 1, 1])
        self.assertAlmostEqual(purity(y_true, y_pred), 0.6, places=12)

    def test_nmi_perfect_and_single_cluster(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        self.assertAlmostEqual(normalized_mutual_info(y_true, y_true), 1.0, places=12)
        self.assertEqual(
            normalized_mutual_info(y_true, np.zeros(len(y_true), dtype=int)),
            0.0,
        )

    def test_nmi_invariant_to_label_permutation(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([2, 2, 0, 0, 1, 1])
        self.assertAlmostEqual(normalized_mutual_info(y_true, y_pred), 1.0, places=12)

    def test_mean_std_population(self):
        mean, std = mean_std([1.0, 2.0, 3.0])
        self.assertAlmostEqual(mean, 2.0, places=12)
        self.assertAlmostEqual(std, float(np.std([1.0, 2.0, 3.0], ddof=0)), places=12)
        self.assertEqual(mean_std([]), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
