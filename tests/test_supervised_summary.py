"""Tests for the supervised-search summary (commit unit 22)."""
import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "reports" / "experiments" / "supervised"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TestSupervisedSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read_json(SUMMARY_DIR / "summary.json")
        cls.rows = read_csv(SUMMARY_DIR / "summary.csv")
        cls.markdown = (SUMMARY_DIR / "summary.md").read_text(encoding="utf-8")
        cls.candidates = cls.report["all_candidates"]
        cls.by_id = {c["config_id"]: c for c in cls.candidates}

    def test_required_fields_and_candidate_counts(self):
        required = {
            "protocol",
            "sources",
            "total_candidates",
            "per_model_selected",
            "validation_top_group",
            "recommended",
            "selection_reason",
            "all_candidates",
            "notes",
        }
        self.assertTrue(required <= set(self.report))
        self.assertEqual(self.report["total_candidates"], 31)
        self.assertEqual(len(self.rows), 31)
        self.assertEqual(len(self.candidates), 31)
        counts = {}
        for c in self.candidates:
            counts[c["model"]] = counts.get(c["model"], 0) + 1
        self.assertEqual(
            counts,
            {
                "LogisticRegression": 24,
                "KNN": 3,
                "DecisionTree": 3,
                "GaussianNB": 1,
            },
        )

    def test_low_score_configs_are_not_dropped(self):
        expected = {
            "lr_0.05_l2_0.5",
            "lr_0.1_l2_0.5",
            "lr_0.2_l2_0.5",
            "lr_0.5_l2_0.5",
            "lr_0.05_l2_1.0",
            "lr_0.1_l2_1.0",
            "lr_0.2_l2_1.0",
            "lr_0.5_l2_1.0",
            "tree_depth_3",
        }
        self.assertTrue(expected <= set(self.by_id))
        self.assertTrue(
            all(self.by_id[config_id]["mean_macro_f1"] < 0.8 for config_id in expected)
        )
        for config_id in expected:
            self.assertIn(config_id, self.markdown)
        self.assertEqual((SUMMARY_DIR / "summary.csv").read_text(encoding="utf-8").count("\n"), 32)

    def test_each_metric_row_traces_to_upstream_csv(self):
        lr_rows = read_csv(SUMMARY_DIR / "lr_search_summary.csv")
        model_rows = read_csv(SUMMARY_DIR / "models_search_summary.csv")
        for candidate in self.candidates:
            if candidate["model"] == "LogisticRegression":
                upstream = lr_rows[candidate["source_row"] - 1]
                self.assertEqual(candidate["source_file"], "reports/experiments/supervised/lr_search_summary.csv")
                self.assertEqual(upstream["config_id"], candidate["config_id"])
            else:
                upstream = model_rows[candidate["source_row"] - 1]
                self.assertEqual(candidate["source_file"], "reports/experiments/supervised/models_search_summary.csv")
                self.assertEqual(upstream["config_id"], candidate["config_id"])
                self.assertEqual(upstream["model"], candidate["model"])
            for key in ("mean_accuracy", "mean_macro_f1", "std_macro_f1", "mean_sec"):
                self.assertAlmostEqual(
                    float(upstream[key]), float(candidate[key]), places=9
                )

    def test_ranking_and_validation_top_group_are_preserved(self):
        ordered = sorted(
            self.candidates,
            key=lambda c: (
                -c["mean_macro_f1"],
                c["std_macro_f1"],
                c["mean_sec"],
                c["model"],
                c["config_id"],
            ),
        )
        self.assertEqual(
            [c["validation_rank"] for c in ordered],
            list(range(1, 32)),
        )
        self.assertEqual(
            [c["config_id"] for c in ordered],
            [c["config_id"] for c in self.candidates],
        )
        top = self.report["validation_top_group"]
        self.assertEqual(top["member_count"], 17)
        self.assertEqual(top["value"], 0.9152)
        self.assertIn("nb_baseline", top["members"])
        self.assertEqual(
            set(top["members"]),
            {c["config_id"] for c in self.candidates if c["validation_best"]},
        )
        self.assertEqual(
            sum(c["model"] == "LogisticRegression" and c["validation_best"] for c in self.candidates),
            16,
        )

    def test_recommendation_uses_validation_group_and_not_test_selection(self):
        recommended = self.report["recommended"]
        self.assertEqual(recommended["model"], "GaussianNB")
        self.assertEqual(recommended["config_id"], "nb_baseline")
        self.assertEqual(self.report["recommended_model"], "GaussianNB")
        self.assertIn("nb_baseline", self.report["validation_top_group"]["members"])
        self.assertTrue(recommended["validation_best"])
        self.assertFalse(self.report["protocol"]["ranking"]["test_metrics_used_for_ranking"])

        top_group = [
            c for c in self.candidates
            if c["model"] in {"LogisticRegression", "GaussianNB"}
            and c["validation_best"]
        ]
        self.assertEqual(
            recommended["mean_sec"],
            min(c["mean_sec"] for c in top_group),
        )
        selected = [c for c in self.candidates if c["selected_for_model"]]
        self.assertGreaterEqual(
            recommended["test_macro_f1"],
            max(c["test_macro_f1"] for c in selected if c["test_macro_f1"] is not None),
        )
        self.assertLess(
            recommended["mean_sec"],
            min(
                c["mean_sec"]
                for c in selected
                if c["model"] in {"LogisticRegression", "DecisionTree"}
            ),
        )
        reason = self.report["selection_reason"]
        for phrase in (
            "0.9152",
            "不是唯一最高",
            "网格无法给出唯一优势",
            "测试集不是选参依据",
            "0.8823",
            "0.002527",
        ):
            self.assertIn(phrase, reason)
        self.assertIn("0.9152", self.markdown)
        self.assertIn("不是唯一最高", self.markdown)
        self.assertIn("未选唯一最高分", self.markdown)
        self.assertIn("测试集不是选参依据", self.markdown)

    def test_test_metrics_only_exist_for_selected_configs(self):
        selected = [c for c in self.candidates if c["selected_for_model"]]
        self.assertEqual(len(selected), 4)
        for candidate in self.candidates:
            has_test = candidate["test_accuracy"] is not None
            self.assertEqual(has_test, candidate["test_macro_f1"] is not None)
            if candidate["selected_for_model"]:
                self.assertIsNotNone(candidate["test_accuracy"])
                self.assertIsNotNone(candidate["test_source_file"])
                self.assertIsNotNone(candidate["test_source_path"])
            else:
                self.assertIsNone(candidate["test_accuracy"])
                self.assertIsNone(candidate["test_macro_f1"])
                self.assertIsNone(candidate["test_source_file"])
                self.assertIsNone(candidate["test_source_path"])
        self.assertEqual(
            {c["model"] for c in selected},
            {"LogisticRegression", "KNN", "DecisionTree", "GaussianNB"},
        )

    def test_sources_and_test_sources_are_listed(self):
        self.assertEqual(
            [(s["rows"], s["line_count"]) for s in self.report["sources"]],
            [(24, 25), (7, 8)],
        )
        self.assertEqual(
            [(s["path"], s["records"]) for s in self.report["test_sources"]],
            [("final_test", 1), ("final_test_by_model", 3)],
        )
        self.assertTrue(self.report["protocol"]["no_timestamp"])


if __name__ == "__main__":
    unittest.main()
