"""Cross-backend integration, including real MPI communication and CUDA hardware."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import load_run, verify_run

BIN = ROOT / "build"
REQUIRE_ALL = False
MPIEXEC = "mpiexec"

class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="d10_backends_")
        self.directory = Path(self.temp.name)
        self.config = self.directory / "config.csv"
        self.rows = [f"{i},0.1,0.01,{epochs}" for i, epochs in enumerate((40, 20, 12, 7, 5, 3, 2))]
        self.write_config(self.rows)
        self.counter = 0

    def tearDown(self): self.temp.cleanup()

    def write_config(self, rows):
        self.config.write_text("id,learning_rate,l2,max_epochs\n" + "\n".join(rows) + "\n", encoding="utf-8")

    def available(self, backend):
        path = BIN / ("hpo" if backend == "cpu" else f"hpo_{backend}")
        if sys.platform == "win32": path = path.with_suffix(".exe")
        if not path.exists() or (backend == "mpi" and not shutil.which(MPIEXEC)):
            if REQUIRE_ALL: self.fail(f"Required backend missing: {backend}")
            self.skipTest(f"Backend unavailable: {backend}")
        return path

    def run_backend(self, backend="cpu", workers=1, budget=7, extra=(), expected=0, directory=None):
        exe = self.available(backend)
        self.counter += 1
        directory = directory or self.directory / f"run_{self.counter}"
        command = [str(exe), "--mode", "sequential" if backend == "cpu" else backend,
                   "--threads", str(workers), "--samples", "200", "--features", "4",
                   "--budget", str(budget), "--config", str(self.config), "--out", str(directory), *extra]
        if backend == "mpi": command = [MPIEXEC, "-n", str(workers), *command]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, expected, " ".join(command) + "\n" + result.stdout + result.stderr)
        return load_run(directory) if expected in (0, 2) else None

    def matrix(self, backend):
        for budget in (1, 3, 7):
            ref = self.run_backend(budget=budget)
            for workers in (1, 2, 4, 8):
                with self.subTest(backend=backend, budget=budget, workers=workers):
                    run = self.run_backend(backend, workers, budget)
                    verify_run(run, ref, tolerance=1e-9 if backend == "cuda" else 1e-12)
                    self.assertEqual(run["summary"]["actual_threads"], str(max(1, workers-1) if backend == "mpi" else workers))
                    if backend == "cuda":
                        self.assertEqual(run["summary"]["device_type"], "gpu")
                        self.assertGreater(sum(float(t["kernel_s"]) for t in run["trials"]), 0)
                    if backend == "mpi":
                        self.assertTrue(all(int(t["process_rank"]) >= (1 if workers > 1 else 0) for t in run["trials"]))

    def test_mpi_matrix(self): self.matrix("mpi")
    def test_cuda_matrix(self): self.matrix("cuda")

    def variations(self, backend):
        for extra in (("--seed", "43"), ("--train-fraction", "0.5", "--validation-fraction", "0.3"),
                      ("--order", "shuffled"), ("--features", "257")):
            with self.subTest(backend=backend, extra=extra):
                ref = self.run_backend(extra=extra)
                run = self.run_backend(backend, 4, extra=extra)
                verify_run(run, ref, tolerance=1e-9 if backend == "cuda" else 1e-12)
                verify_run(self.run_backend(backend, 4, extra=extra), run)
        ref = self.run_backend(budget=3)
        verify_run(self.run_backend(backend, 4, budget=3, extra=("--order", "shuffled")), ref, tolerance=1e-9)

    def test_mpi_variations(self): self.variations("mpi")
    def test_cuda_variations(self): self.variations("cuda")

    def errors(self, backend):
        for extra in (("--seed", "-1"), ("--features", "0"), ("--budget", "8"),
                      ("--mode", "invalid"), ("--train-fraction", "0.9"),
                      ("--validation-fraction", "nan"), ("--order", "unknown"), ("--missing", "1")):
            self.run_backend(backend, 4, extra=extra, expected=1)
        for row in ("0,nan,0,3", "0,0.1,0,0", "0,0.1,-1,2", "0,0.1,0,3\n0,0.2,0,2"):
            self.write_config([row]); self.run_backend(backend, 4, budget=1, expected=1)
        self.write_config(["10,1e308,1e308,5", "20,0.1,0,5"])
        run = self.run_backend(backend, 4, budget=2, expected=2)
        self.assertEqual(run["summary"]["best_id"], "20")
        self.assertEqual(run["summary"]["failed"], "1")
        self.assertTrue(run["trials"][0]["error"])
        self.write_config(["10,1e308,1e308,5"])
        run = self.run_backend(backend, 4, budget=1, expected=2)
        self.assertEqual(run["summary"]["best_id"], "-1")
        self.write_config(self.rows)
        directory = self.directory / "preserved"
        self.run_backend(backend, 4, directory=directory)
        original = (directory / "trials.csv").read_bytes()
        self.run_backend(backend, 4, directory=directory, expected=1)
        self.assertEqual((directory / "trials.csv").read_bytes(), original)

    def test_mpi_errors_and_shutdown(self): self.errors("mpi")
    def test_cuda_errors_and_shutdown(self): self.errors("cuda")

    def test_shuffled_budget_and_split_validation_cpu(self):
        reference = self.run_backend(budget=3)
        verify_run(self.run_backend(budget=3, extra=("--order", "shuffled")), reference)
        for extra in (("--train-fraction", "0"), ("--validation-fraction", "0.9"),
                      ("--order", "other"), ("--samples", "99"), ("--threads", "0")):
            self.run_backend(extra=extra, expected=1)

    def test_verifier_rejects_fabricated_records(self):
        ref = self.run_backend()
        mutations = (("epochs_completed", "1"), ("worker_id", "1000"), ("start_s", "nan"),
                     ("compute_s", "-1"), ("kernel_s", "inf"), ("validation_accuracy", "nan"),
                     ("id", ref["trials"][1]["id"]), ("duration_s", "100"))
        for key, value in mutations:
            changed = copy.deepcopy(ref); changed["trials"][0][key] = value
            with self.assertRaises(ValueError, msg=key): verify_run(changed, ref)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", type=Path, default=BIN)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--mpiexec", default=MPIEXEC)
    args, remaining = parser.parse_known_args()
    BIN, REQUIRE_ALL, MPIEXEC = args.bin_dir.resolve(), args.require_all, args.mpiexec
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
