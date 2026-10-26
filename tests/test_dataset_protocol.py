from copy import deepcopy
from pathlib import Path
import unittest
from src.dataset import select_problems
from src.io_utils import read_jsonl, semantic_key, validate_problems
from src.protocol import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_jsonl(ROOT / "tests/fixtures/problems.jsonl")

    def test_overlap_exclusion_uses_multiset_not_number_order(self):
        excluded = {semantic_key({"nums": [4, 3, 2, 1], "target": 24})}
        selected, stats = select_problems(self.rows, excluded, 2, 6, 42)
        self.assertTrue(all(semantic_key(p) not in excluded for p in selected))
        self.assertEqual(stats["overlap_rows_removed"], 2)
        self.assertEqual(len({semantic_key(p) for p in selected}), 8)
        self.assertEqual(sum(p["split"] == "dev" for p in selected), 2)

    def test_deterministic_semantically_disjoint_splits(self):
        first, _ = select_problems(self.rows, set(), 2, 6, 5)
        second, _ = select_problems(self.rows, set(), 2, 6, 5)
        self.assertEqual(first, second)
        dev = {semantic_key(p) for p in first if p["split"] == "dev"}
        evaluation = {semantic_key(p) for p in first if p["split"] == "eval"}
        self.assertFalse(dev & evaluation)
        self.assertTrue(all(len(p["nums"]) == 4 and p["solutions"] for p in first))

    def test_insufficient_solvable_population_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Only"):
            select_problems(self.rows, set(), 2, 100, 42)

    def test_duplicate_or_unsafe_problem_ids_rejected(self):
        selected, _ = select_problems(self.rows, set(), 0, 1, 42)
        with self.assertRaises(ValueError):
            validate_problems(selected + selected)
        selected[0]["problem_id"] = "../outside"
        with self.assertRaises(ValueError):
            validate_problems(selected)


class ProtocolTests(unittest.TestCase):
    def test_main_protocol_allows_selection_n_less_than_coverage_k(self):
        config = load_config(ROOT / "configs/audit.json")
        self.assertLess(min(config["selection_ns"]), config["primary_k"])
        validate_config(config)

    def test_unequal_reuse_banks_rejected(self):
        config = deepcopy(load_config(ROOT / "configs/audit.json"))
        config["reuse_pool_size"] = 128
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_threshold_exceeding_selection_bank_rejected(self):
        config = deepcopy(load_config(ROOT / "configs/audit.json"))
        config["minimum_corrects"] = [17]
        with self.assertRaises(ValueError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
