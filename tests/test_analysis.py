from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np
from src.analysis import analyze_records, bank_metrics, bootstrap_means, select_checkpoints
from src.dataset import select_problems
from src.io_utils import read_jsonl
from src.protocol import load_config

ROOT = Path(__file__).resolve().parents[1]


class MetricTests(unittest.TestCase):
    def test_hand_computable_coverage_success_and_conditional_metrics(self):
        bank = [{"correct": True, "structure": "a"}, {"correct": True, "structure": "a"},
                {"correct": True, "structure": "b"}, {"correct": False, "structure": None}]
        metrics = bank_metrics(bank, 2, [2], [2, 4])
        self.assertAlmostEqual(metrics["pass@1"], .75)
        self.assertAlmostEqual(metrics["pass@2"], 1.)
        self.assertAlmostEqual(metrics["coverage@2"], 4/3)
        self.assertAlmostEqual(metrics["normalized_coverage@2"], 2/3)
        self.assertAlmostEqual(metrics["conditional@2"], 5/3)
        self.assertIsNone(metrics["conditional@4"])

    def test_checkpoint_subset_keeps_order_and_drops_other_records(self):
        config = {"checkpoints": [{"name": n} for n in ("s25", "s150", "s200", "s400")]}
        records = [{"checkpoint": n} for n in ("s25", "s150", "s200", "s400")]
        subset, kept = select_checkpoints(config, records, ["s150", "s400"])
        self.assertEqual([c["name"] for c in subset["checkpoints"]], ["s150", "s400"])
        self.assertEqual([r["checkpoint"] for r in kept], ["s150", "s400"])
        for names in (["s400", "s150"], ["s150"], ["s150", "missing"], ["s150", "s150"]):
            with self.assertRaises(ValueError):
                select_checkpoints(config, records, names)

    def test_all_failures_remain_in_denominator(self):
        metrics = bank_metrics([{"correct": False, "structure": None}] * 4, 2, [2], [2])
        self.assertEqual(metrics["coverage@2"], 0.)
        self.assertEqual(metrics["pass@1"], 0.)
        self.assertIsNone(metrics["conditional@2"])

    def test_bootstrap_random_denominator_and_empty_draws(self):
        means = bootstrap_means([2., 10.], [True, False], np.array([[0, 0], [0, 1], [1, 1]]))
        self.assertEqual(means[0], 2.)
        self.assertEqual(means[1], 2.)
        self.assertTrue(np.isnan(means[2]))


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/smoke.json")
        self.config.update(selection_pool_size=4, evaluation_pool_size=4, reuse_pool_size=4,
                           primary_k=2, coverage_ks=[2], conditional_correct_ks=[2],
                           selection_ns=[1, 4], minimum_corrects=[1], primary_rule=[4, 1])
        rows = read_jsonl(ROOT / "tests/fixtures/problems.jsonl")[:2]
        self.problems, _ = select_problems(rows, set(), 0, 2, 1)
        self.problems.sort(key=lambda p: p["nums"])
        self.records = []
        for i, p in enumerate(self.problems):
            for t, cp in enumerate(self.config["checkpoints"]):
                for pool in ("A", "B"):
                    for j in range(4):
                        correct = i == 0 or t == 2
                        structure = p["solutions"][1 if i == 0 and pool == "B" and t == 0 and j >= 2 else 0]["structure"] if correct else None
                        self.records.append({"problem_id": p["problem_id"], "checkpoint": cp["name"],
                            "pool": pool, "sample_index": j, "correct": correct, "structure": structure})

    def test_hand_computed_selection_and_reuse_effect(self):
        result = analyze_records(self.config, self.problems, self.records)
        row = next(r for r in result["thresholds"] if r["primary"])
        self.assertEqual(row["retained_count"], 1)
        self.assertAlmostEqual(row["delta_retained"], -2/3)
        self.assertAlmostEqual(row["delta_full"], 1/6)
        self.assertAlmostEqual(row["gamma"], -5/6)
        self.assertAlmostEqual(row["reuse_delta"], 2/3)
        self.assertEqual({r["responses_per_bank"] for r in result["reuse"]}, {4})

    def test_all_retained_gives_exact_zero_gamma_and_interval(self):
        records = deepcopy(self.records)
        for record in records:
            if record["pool"] == "A":
                p = next(p for p in self.problems if p["problem_id"] == record["problem_id"])
                record.update(correct=True, structure=p["solutions"][0]["structure"])
        row = analyze_records(self.config, self.problems, records)["thresholds"][0]
        self.assertEqual(row["gamma"], 0.)
        self.assertEqual(row["gamma_ci_low"], 0.)
        self.assertEqual(row["gamma_ci_high"], 0.)

    def test_empty_selected_set_is_missing_not_zero(self):
        records = deepcopy(self.records)
        for record in records:
            if record["pool"] == "A":
                record.update(correct=False, structure=None)
        row = analyze_records(self.config, self.problems, records)["thresholds"][0]
        self.assertEqual(row["retained_count"], 0)
        self.assertIsNone(row["gamma"])
        self.assertIsNone(row["reuse_delta"])
        self.assertEqual(row["bootstrap_nonempty"], 0)

    def test_missing_and_duplicate_samples_are_rejected(self):
        for records in (self.records[:-1], self.records + self.records[:1]):
            with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
                analyze_records(self.config, self.problems, records)

    def test_conditional_changes_use_same_eligible_problems(self):
        result = analyze_records(self.config, self.problems, self.records)
        full = next(r for r in result["conditional_changes"] if r["group"] == "full")
        self.assertEqual(full["n_problems"], 2)
        self.assertEqual(full["paired_eligible"], 1)


if __name__ == "__main__":
    unittest.main()
