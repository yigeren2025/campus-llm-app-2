"""Tests for the 200-text LLM evidence evaluation (commit unit 36)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from exp_llm_eval import (  # noqa: E402
    LEGACY_REPORT,
    build_report,
    is_traceable,
    load_legacy_reference,
    ratio_metric,
    summarize,
)

REPORT_JSON = ROOT / "reports" / "experiments" / "llm" / "eval.json"


class TestLLMEvalMetrics(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"text_id": "r1", "text": "alpha", "label": "ad"},
            {"text_id": "r2", "text": "buy now", "label": "ad"},
            {"text_id": "r3", "text": "hello", "label": "normal"},
            {"text_id": "r4", "text": "bad words", "label": "abuse"},
        ]
        self.preds = [
            {
                "label": "normal",
                "confidence": 0.9,
                "evidence": "",
                "evidence_span": [0, 0],
                "retries": 0,
                "degraded": False,
                "source": "mock",
                "attempts": 0,
            },
            {
                "label": "ad",
                "confidence": 0.8,
                "evidence": "buy",
                "evidence_span": [0, 3],
                "retries": 1,
                "degraded": False,
                "source": "mock",
                "attempts": 0,
            },
            {
                "label": "normal",
                "confidence": 0.7,
                "evidence": "",
                "evidence_span": [0, 0],
                "retries": 0,
                "degraded": False,
                "source": "mock",
                "attempts": 0,
            },
            {
                "label": "abuse",
                "confidence": 0.6,
                "evidence": "not-present",
                "evidence_span": [0, 11],
                "retries": 2,
                "degraded": True,
                "source": "api",
                "attempts": 3,
            },
        ]

    def test_traceable_requires_nonempty_string_in_original(self):
        self.assertTrue(is_traceable("buy", "buy now"))
        self.assertFalse(is_traceable("", "buy now"))
        self.assertFalse(is_traceable("sell", "buy now"))
        self.assertFalse(is_traceable(123, "buy now"))

    def test_summary_denominators_and_runtime_metadata(self):
        result = summarize(self.rows, self.preds)
        legacy = result["legacy"]
        metrics = result["new_metrics"]
        runtime = result["runtime_metadata"]

        self.assertEqual(
            (legacy["numerator"], legacy["denominator"], legacy["rate"]),
            (1, 4, 0.25),
        )
        self.assertEqual(metrics["pred_nonnormal"], 2)
        self.assertEqual(
            metrics["pred_nonnormal_traceable"],
            {"numerator": 1, "denominator": 2, "rate": 0.5},
        )
        self.assertEqual(metrics["pred_normal"], 2)
        self.assertEqual(
            metrics["pred_normal_empty"],
            {"numerator": 2, "denominator": 2, "rate": 1.0},
        )
        self.assertEqual(metrics["gold_nonnormal"], 3)
        self.assertEqual(
            metrics["gold_nonnormal_traceable"],
            {"numerator": 1, "denominator": 3, "rate": 0.3333},
        )
        self.assertEqual(metrics["degraded_count"], 1)
        self.assertEqual(
            metrics["degraded"],
            {"numerator": 1, "denominator": 4, "rate": 0.25},
        )
        self.assertEqual(metrics["parse_retries_total"], 3)
        self.assertEqual(metrics["network_attempts_total"], 3)
        self.assertEqual(metrics["source_counts"], {"api": 1, "mock": 3})
        self.assertEqual(runtime["degraded"], 1)
        self.assertEqual(runtime["parse_retries_total"], 3)
        self.assertEqual(runtime["network_attempts_total"], 3)
        self.assertEqual(
            result["label_counts"]["predicted"],
            {"normal": 2, "ad": 1, "abuse": 1, "privacy": 0},
        )
        self.assertEqual(
            result["label_counts"]["gold"],
            {"normal": 1, "ad": 2, "abuse": 1, "privacy": 0},
        )

    def test_zero_denominators_are_kept_as_null_rates(self):
        self.assertEqual(
            ratio_metric(0, 0),
            {"numerator": 0, "denominator": 0, "rate": None},
        )
        result = summarize([], [])
        self.assertEqual(result["legacy"]["denominator"], 0)
        self.assertIsNone(result["legacy"]["rate"])
        self.assertEqual(
            result["new_metrics"]["pred_nonnormal_traceable"],
            {"numerator": 0, "denominator": 0, "rate": None},
        )
        self.assertEqual(
            result["new_metrics"]["pred_normal_empty"],
            {"numerator": 0, "denominator": 0, "rate": None},
        )
        self.assertEqual(
            result["new_metrics"]["gold_nonnormal_traceable"],
            {"numerator": 0, "denominator": 0, "rate": None},
        )

    def test_build_report_keeps_legacy_reference_and_per_text(self):
        reference = {
            "path": "reports/llm.json",
            "value": "1/4",
            "numerator": 1,
            "denominator": 4,
            "backend": "mock",
            "model": "rule-mock",
        }
        report = build_report(
            self.rows,
            self.preds,
            legacy_reference=reference,
            dataset_total=900,
        )
        self.assertEqual(report["protocol"]["n_texts"], 4)
        self.assertEqual(report["protocol"]["dataset_total"], 900)
        self.assertEqual(report["protocol"]["backend"], "mock")
        self.assertTrue(report["protocol"]["no_timestamps"])
        self.assertTrue(report["legacy"]["matches_report"])
        self.assertEqual(report["legacy"]["report_reference"], reference)
        self.assertEqual(len(report["per_text"]), 4)
        self.assertTrue(report["per_text"][1]["evidence_traceable"])
        self.assertFalse(report["per_text"][3]["evidence_traceable"])
        self.assertEqual(report["per_text"][0]["evidence"], "")
        self.assertEqual(report["per_text"][3]["retries"], 2)
        self.assertEqual(report["per_text"][3]["source"], "api")

    def test_legacy_report_reference_is_96_over_200(self):
        self.assertTrue(LEGACY_REPORT.exists())
        reference = load_legacy_reference()
        self.assertEqual(reference["path"], "reports/llm.json")
        self.assertEqual(reference["value"], "96/200")
        self.assertEqual(reference["numerator"], 96)
        self.assertEqual(reference["denominator"], 200)
        self.assertEqual(reference["backend"], "mock")
        self.assertEqual(reference["model"], "rule-mock")


class TestGeneratedLLMEvalReport(unittest.TestCase):
    def test_committed_report_has_expected_counts(self):
        report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        legacy = report["legacy"]
        metrics = report["new_metrics"]
        runtime = report["runtime_metadata"]
        self.assertEqual(report["protocol"]["n_texts"], 200)
        self.assertEqual(report["protocol"]["backend"], "mock")
        self.assertEqual(report["protocol"]["model"], "rule-mock")
        self.assertTrue(report["protocol"]["no_timestamps"])
        self.assertEqual(
            (legacy["numerator"], legacy["denominator"], legacy["rate"]),
            (96, 200, 0.48),
        )
        self.assertTrue(legacy["matches_report"])
        self.assertEqual(metrics["pred_nonnormal"], 96)
        self.assertEqual(
            metrics["pred_nonnormal_traceable"],
            {"numerator": 96, "denominator": 96, "rate": 1.0},
        )
        self.assertEqual(metrics["pred_normal"], 104)
        self.assertEqual(
            metrics["pred_normal_empty"],
            {"numerator": 104, "denominator": 104, "rate": 1.0},
        )
        self.assertEqual(metrics["gold_nonnormal"], 107)
        self.assertEqual(
            metrics["gold_nonnormal_traceable"],
            {"numerator": 89, "denominator": 107, "rate": 0.8318},
        )
        self.assertEqual(metrics["degraded_count"], 0)
        self.assertEqual(metrics["parse_retries_total"], 0)
        self.assertEqual(metrics["network_attempts_total"], 0)
        self.assertEqual(metrics["source_counts"], {"mock": 200})
        self.assertEqual(runtime["degraded"], 0)
        self.assertEqual(runtime["parse_retries_total"], 0)
        self.assertEqual(runtime["network_attempts_total"], 0)
        self.assertEqual(runtime["source_counts"], {"mock": 200})
        self.assertEqual(len(report["per_text"]), 200)
        self.assertEqual(
            report["label_counts"]["predicted"],
            {"normal": 104, "ad": 35, "abuse": 42, "privacy": 19},
        )
        self.assertEqual(
            report["label_counts"]["gold"],
            {"normal": 93, "ad": 44, "abuse": 37, "privacy": 26},
        )

    def test_normal_results_are_empty_and_nonnormal_evidence_is_traceable(self):
        report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        for item in report["per_text"]:
            if item["pred_label"] == "normal":
                self.assertEqual(item["evidence"], "")
                self.assertFalse(item["evidence_traceable"])
            else:
                self.assertTrue(item["evidence"])
                self.assertIn(item["evidence"], item["text"])
                self.assertTrue(item["evidence_traceable"])
            self.assertEqual(item["source"], "mock")
            self.assertEqual(item["attempts"], 0)
            self.assertFalse(item["degraded"])
            self.assertEqual(item["retries"], 0)


if __name__ == "__main__":
    unittest.main()
