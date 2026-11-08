"""Integration checks for the native executable and the experiment verifier."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import load_run, verify_run  # noqa: E402

EXE = ROOT / "build" / "hpo"


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="prir_test_")
        self.directory = Path(self.temporary.name)
        self.config = self.directory / "configs.csv"
        self.config.write_text(
            "id,learning_rate,l2,max_epochs\n"
            + "".join(f"{i},{rate},{l2},{epochs}\n" for i, (rate, l2, epochs) in enumerate([
                (0.1, 0, 40), (0.1, 0.01, 20), (0.03, 0, 12),
                (0.2, 0.01, 7), (0.1, 0, 5), (0.03, 0, 3), (0.1, 0, 2),
            ])), encoding="utf-8",
        )
        self.counter = 0

    def tearDown(self):
        self.temporary.cleanup()

    def execute(self, mode="sequential", threads=4, budget=7, extra=(), expected_code=0):
        self.counter += 1
        directory = self.directory / f"run_{self.counter}"
        process = subprocess.run(
            [str(EXE), "--mode", mode, "--threads", str(threads), "--samples", "200", "--features", "4",
             "--budget", str(budget), "--config", str(self.config), "--out", str(directory), *extra],
            capture_output=True, text=True, cwd=ROOT,
        )
        self.assertEqual(process.returncode, expected_code, process.stdout + process.stderr)
        return load_run(directory) if (directory / "summary.csv").exists() else None

    def test_budgets_and_more_workers_than_trials(self):
        for budget in (1, 5, 7):
            reference = self.execute(budget=budget)
            verify_run(reference)
            self.assertEqual([int(t["id"]) for t in reference["trials"]], list(range(budget)))
            for mode in ("static", "dynamic"):
                for threads in (1, 4, 8):
                    with self.subTest(budget=budget, mode=mode, threads=threads):
                        verify_run(self.execute(mode, threads, budget), reference)

    def test_reproducible_data_and_seed_control(self):
        reference = self.execute()
        verify_run(self.execute(), reference)
        changed = self.execute(extra=("--seed", "43"))
        self.assertNotEqual(reference["summary"]["data_fingerprint"], changed["summary"]["data_fingerprint"])
        self.assertGreater(float(reference["summary"]["best_validation_accuracy"]), 0.5)
        self.assertEqual(reference["summary"]["reserved_test_samples"], "40")
        self.assertFalse(any("test_accuracy" in key for key in reference["summary"]))

    def test_invalid_arguments_and_excess_budget(self):
        for extra in (("--threads", "0"), ("--mode", "unknown"), ("--seed", "-1"),
                      ("--features", "0"), ("--budget", "8"), ("--seed", "42x")):
            with self.subTest(extra=extra):
                self.assertIsNone(self.execute(extra=extra, expected_code=1))

    def test_invalid_configuration_file(self):
        bad_rows = ["0,0.1,0,5\n0,0.2,0,5", "0,nan,0,5", "0,0.1,-1,5", "0,0.1,0,0",
                    "0,,0.1,0,5", "0,0.1,0,5,", "0,0.1,,5"]
        for row in bad_rows:
            with self.subTest(row=row):
                self.config.write_text("id,learning_rate,l2,max_epochs\n" + row + "\n", encoding="utf-8")
                self.assertIsNone(self.execute(budget=1, expected_code=1))

    def test_failed_trial_is_recorded_and_excluded_from_selection(self):
        self.config.write_text("id,learning_rate,l2,max_epochs\n10,1e308,1e308,5\n20,0.1,0,5\n", encoding="utf-8")
        for mode in ("sequential", "static", "dynamic"):
            run = self.execute(mode, budget=2, expected_code=2)
            self.assertEqual(run["summary"]["failed"], "1")
            self.assertEqual(run["summary"]["best_id"], "20")
            self.assertEqual(run["trials"][0]["status"], "failed")
            self.assertTrue(run["trials"][0]["error"])
            self.assertEqual(run["trials"][1]["status"], "ok")
        self.config.write_text("id,learning_rate,l2,max_epochs\n10,1e308,1e308,5\n", encoding="utf-8")
        failed = self.execute("dynamic", budget=1, expected_code=2)
        self.assertEqual(failed["summary"]["best_id"], "-1")

    def test_verifier_detects_wrong_metrics_or_missing_trial(self):
        import copy
        reference = self.execute()
        changed = copy.deepcopy(reference)
        changed["trials"][0]["validation_loss"] = "123"
        with self.assertRaises(ValueError):
            verify_run(changed, reference)
        incomplete = copy.deepcopy(reference)
        incomplete["trials"].pop()
        with self.assertRaises(ValueError):
            verify_run(incomplete, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=EXE)
    arguments, remaining = parser.parse_known_args()
    EXE = arguments.exe.resolve()
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
