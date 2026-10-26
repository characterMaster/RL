"""Exercise file boundaries, interruption/resume, and integrity checks offline."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from src.analysis import analyze
from src.dataset import select_problems
from src.io_utils import read_json, read_jsonl, write_json
from src.protocol import load_config
from src.sampling import batch_seed, load_complete_run, run_status, sample
from src.scoring import load_scored, score_run

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/smoke.json")
        cls.problems, _ = select_problems(read_jsonl(ROOT / "tests/fixtures/problems.jsonl"), set(), 1, 2, 42)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)

    def test_end_to_end_mock_response_accounting(self):
        run = self.root / "raw"
        sample(self.config, self.problems, run)
        records = score_run(run, self.root / "scored")
        self.assertEqual(len(records), 2 * 3 * (8 + 16))
        result = analyze(self.root / "scored", self.root / "analysis", plots=False)
        self.assertEqual(len(result["thresholds"]), 6)
        self.assertTrue((self.root / "analysis/summary.md").exists())
        self.assertIn("模拟演示数据", (self.root / "analysis/summary.md").read_text())
        self.assertEqual(read_json(run / "manifest.json")["data_origin"], "synthetic_mock")

    def test_resume_matches_uninterrupted_sampling(self):
        resumed, full = self.root / "resumed", self.root / "full"
        first = sample(self.config, self.problems, resumed, max_batches=2)
        self.assertEqual(first["generated_batches"], 2)
        with self.assertRaisesRegex(ValueError, "Incomplete response bank"):
            load_complete_run(resumed)
        remaining = sample(self.config, self.problems, resumed)
        self.assertEqual(remaining["skipped_batches"], 2)
        sample(self.config, self.problems, full)
        self.assertEqual(load_complete_run(resumed)[1], load_complete_run(full)[1])
        def forbidden_backend(*args):
            raise AssertionError("A completed run should not load any model")
        last = sample(self.config, self.problems, resumed, backend_factory=forbidden_backend)
        self.assertEqual(last["generated_batches"], 0)

    def test_checkpoint_by_checkpoint_resume(self):
        run = self.root / "raw"
        for cp in self.config["checkpoints"]:
            sample(self.config, self.problems, run, checkpoint_names=[cp["name"]])
        _, records, _ = load_complete_run(run)
        self.assertEqual(len(records), 144)

    def test_changed_configuration_cannot_mix_with_existing_responses(self):
        run = self.root / "raw"
        sample(self.config, self.problems, run, max_batches=1)
        changed = deepcopy(self.config)
        changed["decoding"]["temperature"] = .8
        with self.assertRaisesRegex(ValueError, "changed"):
            sample(changed, self.problems, run)

    def test_corrupt_committed_batch_is_rejected(self):
        run = self.root / "raw"
        sample(self.config, self.problems, run, max_batches=1)
        path = next((run / "batches").rglob("*.json"))
        data = read_json(path)
        data["records"][1]["sample_index"] = 0
        write_json(path, data)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            sample(self.config, self.problems, run)

    def test_unexpected_batch_and_tampered_scores_rejected(self):
        run = self.root / "raw"
        sample(self.config, self.problems, run)
        extra = run / "batches/unexpected.json"
        write_json(extra, {})
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            load_complete_run(run)
        extra.unlink()
        score_run(run, self.root / "scored")
        path = self.root / "scored/responses.jsonl"
        path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "changed or is incomplete"):
            load_scored(self.root / "scored")

    def test_separate_pools_and_checkpoints_get_separate_rng_seeds(self):
        seeds = {batch_seed(42, cp, "p", pool, start)
                 for cp in ("early", "late") for pool in ("A", "B") for start in (0, 4)}
        self.assertEqual(len(seeds), 8)

    def test_problem_limit_only_applies_to_development(self):
        with self.assertRaisesRegex(ValueError, "only allowed"):
            sample(self.config, self.problems, self.root / "eval", problem_limit=1)
        sample(self.config, self.problems, self.root / "dev", split="dev", problem_limit=1)
        self.assertEqual(len(load_complete_run(self.root / "dev")[0]["problems"]), 1)

    def test_partial_run_status_reports_pending_data(self):
        run = self.root / "raw"
        sample(self.config, self.problems, run, max_batches=2)
        status = run_status(run)
        self.assertFalse(status["complete"])
        self.assertEqual(sum(cp["completed_responses"] for cp in status["checkpoints"]), 8)
        self.assertEqual(sum(cp["expected_responses"] for cp in status["checkpoints"]), 144)


if __name__ == "__main__":
    unittest.main()
