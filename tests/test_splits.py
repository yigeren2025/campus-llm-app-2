"""Tests for stratified holdout and stratified K-fold index helpers."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from data import (  # noqa: E402
    stratified_holdout_indices,
    stratified_kfold_indices,
)


class TestStratifiedSplits(unittest.TestCase):
    def setUp(self):
        # Mirrors the 900-row label counts and the 720-row training counts.
        self.y = np.repeat(
            np.array([0, 1, 2, 3]), [400, 190, 170, 140]
        )
        self.train_idx, self.test_idx = stratified_holdout_indices(
            self.y, test_ratio=0.2, seed=2026
        )
        self.y_train = self.y[self.train_idx]

    def test_holdout_is_stratified_and_covers_all_rows(self):
        self.assertEqual(len(self.train_idx), 720)
        self.assertEqual(len(self.test_idx), 180)
        self.assertEqual(len(np.intersect1d(self.train_idx, self.test_idx)), 0)
        self.assertTrue(
            np.array_equal(
                np.sort(np.concatenate([self.train_idx, self.test_idx])),
                np.arange(len(self.y)),
            )
        )
        self.assertEqual(
            np.bincount(self.y[self.test_idx], minlength=4).tolist(),
            [80, 38, 34, 28],
        )
        self.assertEqual(
            np.bincount(self.y[self.train_idx], minlength=4).tolist(),
            [320, 152, 136, 112],
        )

    def test_holdout_same_seed_is_reproducible(self):
        train2, test2 = stratified_holdout_indices(
            self.y, test_ratio=0.2, seed=2026
        )
        np.testing.assert_array_equal(self.train_idx, train2)
        np.testing.assert_array_equal(self.test_idx, test2)

    def test_kfold_is_stratified_and_covers_all_training_rows(self):
        folds = stratified_kfold_indices(self.y_train, n_splits=5, seed=42)
        self.assertEqual(len(folds), 5)
        all_val = []
        class_totals = np.bincount(self.y_train, minlength=4)
        for train_idx, val_idx in folds:
            self.assertEqual(len(train_idx), 576)
            self.assertEqual(len(val_idx), 144)
            self.assertEqual(len(np.intersect1d(train_idx, val_idx)), 0)
            self.assertTrue(
                np.array_equal(
                    np.sort(np.concatenate([train_idx, val_idx])),
                    np.arange(len(self.y_train)),
                )
            )
            val_classes = set(self.y_train[val_idx].tolist())
            self.assertEqual(val_classes, {0, 1, 2, 3})
            all_val.append(val_idx)

        flat_val = np.concatenate(all_val)
        self.assertTrue(
            np.array_equal(np.sort(flat_val), np.arange(len(self.y_train)))
        )

        for cls in range(4):
            counts = [
                int((self.y_train[val_idx] == cls).sum())
                for _, val_idx in folds
            ]
            self.assertEqual(sum(counts), int(class_totals[cls]))
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_kfold_same_seed_is_reproducible(self):
        folds1 = stratified_kfold_indices(
            self.y_train, n_splits=5, seed=42
        )
        folds2 = stratified_kfold_indices(
            self.y_train, n_splits=5, seed=42
        )
        for (train1, val1), (train2, val2) in zip(folds1, folds2):
            np.testing.assert_array_equal(train1, train2)
            np.testing.assert_array_equal(val1, val2)


if __name__ == "__main__":
    unittest.main()
