"""Tests for the recommendation API P95 benchmark (commit unit 38)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import DATA, R, app  # noqa: E402
import app.main as API  # noqa: E402
import exp_perf_benchmark as perf  # noqa: E402

REPORT_JSON = ROOT / "reports" / "experiments" / "perf" / "benchmark.json"


class TestBenchmarkHelpers(unittest.TestCase):
    def test_percentile_summary_uses_same_raw_samples(self):
        values = [5.0, 1.0, 3.0, 2.0, 4.0, 100.0]
        summary = perf.percentile_summary(values)
        expected = np.percentile(values, [50, 95, 99])
        self.assertEqual(summary["n"], len(values))
        self.assertEqual(summary["raw_ms"], values)
        self.assertAlmostEqual(summary["p50"], float(expected[0]), places=4)
        self.assertAlmostEqual(summary["p95"], float(expected[1]), places=4)
        self.assertAlmostEqual(summary["p99"], float(expected[2]), places=4)

    def test_user_sample_is_first_100_eligible_in_original_order(self):
        eligible = [
            row["user_id"]
            for index, row in enumerate(DATA["users"])
            if int((R[index] == 0).sum()) >= perf.MIN_CANDIDATES
        ]
        selected = perf.select_benchmark_users(DATA["users"], R)
        self.assertEqual(len(selected), 100)
        self.assertEqual(selected, eligible[:100])
        self.assertEqual(
            perf.select_benchmark_users(DATA["users"], R, limit=1),
            eligible[:1],
        )
        self.assertEqual(
            perf.select_benchmark_users(DATA["users"], R, limit=10),
            eligible[:10],
        )

    def test_machine_info_has_required_fields_and_no_wall_time(self):
        info = perf.machine_info()
        for key in ("os", "python", "numpy", "cpu_count"):
            self.assertIn(key, info)
        self.assertTrue(info["os"])
        self.assertTrue(info["python"])
        self.assertTrue(info["numpy"])
        self.assertIsInstance(info["cpu_count"], int)
        self.assertNotIn("timestamp", info)


class TestBenchmarkCurrentPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._context = TestClient(app)
        cls.client = cls._context.__enter__()
        cls.users = perf.select_benchmark_users(DATA["users"], R)[:2]

    @classmethod
    def tearDownClass(cls):
        cls._context.__exit__(None, None, None)

    def test_legacy_reference_matches_current_batch(self):
        API._clear_recommendation_cache()
        legacy, phases = perf.legacy_batch(
            self.users, k=10, collect_phases=True
        )
        API._clear_recommendation_cache()
        current = API.recommend_batch({"user_ids": self.users, "k": 10})
        self.assertEqual(legacy, current)
        self.assertEqual(legacy["k"], 10)
        self.assertIsNotNone(phases)
        self.assertGreaterEqual(phases["scoring_before_ms"], 0)
        self.assertGreaterEqual(phases["direct_total_ms"], 0)

    def test_current_payload_has_phase_breakdown(self):
        API._clear_recommendation_cache()
        payload, phases = perf.current_batch_with_phases(self.users, k=10)
        self.assertEqual(payload["k"], 10)
        self.assertEqual(set(payload["results"]), set(self.users))
        for key in (
            "sorting_ms",
            "explain_ms",
            "serialization_ms",
            "batch_overhead_ms",
            "direct_total_ms",
            "direct_plus_serialization_ms",
            "payload_bytes",
        ):
            self.assertIn(key, phases)
        self.assertGreater(phases["payload_bytes"], 0)
        self.assertAlmostEqual(
            phases["direct_total_ms"],
            phases["sorting_ms"]
            + phases["explain_ms"]
            + phases["batch_overhead_ms"],
            places=3,
        )

    def test_warm_batch_does_not_call_llm(self):
        API._clear_recommendation_cache()
        API.recommend_batch({"user_ids": self.users, "k": 10})
        calls = API.ENGINE["llm"].calls
        API.recommend_batch({"user_ids": self.users, "k": 10})
        self.assertEqual(API.ENGINE["llm"].calls, calls)


class TestGeneratedBenchmarkReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    def test_protocol_machine_and_sample(self):
        report = self.report
        protocol = report["protocol"]
        sample = report["sample"]
        self.assertTrue(protocol["no_timestamps"])
        self.assertFalse(protocol["network_used"])
        self.assertEqual(protocol["k"], 10)
        self.assertEqual(protocol["llm_backend"], "mock")
        self.assertEqual(protocol["llm_model"], "rule-mock")
        self.assertEqual(
            protocol["official_api_layer"],
            "FastAPI TestClient (in-process, no network)",
        )
        self.assertEqual(sample["selected_count"], 100)
        self.assertEqual(sample["k"], 10)
        self.assertEqual(len(sample["users"]), 100)
        self.assertEqual(sample["users_1"], sample["users"][:1])
        self.assertEqual(sample["users_10"], sample["users"][:10])
        self.assertEqual(len(set(sample["users"])), 100)
        for key in ("os", "python", "numpy", "cpu_count"):
            self.assertIn(key, report["machine"])

    def test_warmup_and_repeat_counts(self):
        report = self.report
        warmup = report["warmup"]
        self.assertEqual(warmup["users"], 100)
        self.assertFalse(warmup["recorded"])
        self.assertEqual(warmup["status_code"], 200)
        self.assertEqual(report["protocol"]["repeats"], {
            "1": 30, "10": 30, "100": 20
        })
        for count, repeats in ((1, 30), (10, 30), (100, 20)):
            case = report["cases"][str(count)]
            self.assertEqual(case["users"], count)
            self.assertEqual(case["k"], 10)
            self.assertEqual(case["repeats"], repeats)
            for cache in ("cold", "warm"):
                self.assertEqual(case[cache]["n"], repeats)
                self.assertEqual(len(case[cache]["raw_ms"]), repeats)
                self.assertLessEqual(
                    case[cache]["p50"],
                    case[cache]["p95"],
                )
                self.assertLessEqual(
                    case[cache]["p95"],
                    case[cache]["p99"],
                )

    def test_cache_semantics_and_llm_call_counts(self):
        for count in (1, 10, 100):
            case = self.report["cases"][str(count)]
            self.assertEqual(
                case["cold"]["llm_calls"], [count * 10] * case["repeats"]
            )
            self.assertEqual(case["warm"]["llm_calls"], [0] * case["repeats"])
            self.assertTrue(case["cold"]["cache_cleared_before_batch"])

    def test_phase_keys_and_before_after_layer(self):
        report = self.report
        startup = report["phases"]["startup"]
        for key in ("data_load_ms", "model_fit_ms", "score_precompute_ms"):
            self.assertIn(key, startup)
            self.assertGreaterEqual(startup[key], 0)
        for count in ("1", "10", "100"):
            for cache in ("cold", "warm"):
                phases = report["phases"]["current"][count][cache]
                for key in (
                    "sorting_ms",
                    "explain_ms",
                    "serialization_ms",
                    "batch_overhead_ms",
                    "direct_total_ms",
                    "direct_plus_serialization_ms",
                ):
                    self.assertIn(key, phases)
                self.assertIn("shares", phases)
                self.assertEqual(phases["samples"], report["protocol"]["repeats"][count])
            legacy = report["phases"]["legacy"][count]["no_cache"]
            for key in (
                "scoring_before_ms",
                "items_map_before_ms",
                "sorting_ms",
                "explain_ms",
                "batch_overhead_ms",
                "direct_total_ms",
            ):
                self.assertIn(key, legacy)
            self.assertIn("shares", legacy)
        before_after = report["before_after"]
        self.assertIn("Python direct", before_after["layer"])
        self.assertTrue(before_after["api_p95_is_separate"])
        self.assertTrue(before_after["same_sample"])
        for count in ("1", "10", "100"):
            case = before_after["cases"][count]
            for key in ("legacy", "current_cold", "current_warm"):
                self.assertIn(key, case)
                self.assertEqual(case[key]["n"], report["cases"][count]["repeats"])

    def test_report_has_no_generated_timestamp_fields(self):
        self.assertNotIn("generated_at", self.report)
        self.assertNotIn("timestamp", self.report)
        self.assertNotIn("started_at", self.report)
        self.assertNotIn("ended_at", self.report)
        self.assertNotIn("generated_at", self.report["protocol"])

    def test_committed_report_uses_mock_profile(self):
        self.assertEqual(self.report["protocol"]["llm_backend"], "mock")
        self.assertEqual(self.report["protocol"]["llm_model"], "rule-mock")
        self.assertEqual(self.report["protocol"]["warmup_users"], 100)


if __name__ == "__main__":
    unittest.main()
