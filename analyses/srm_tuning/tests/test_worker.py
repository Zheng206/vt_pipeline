"""Tiny official BrainIAK tests; run separately with .venv-srm, no real imaging."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

PIPELINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PIPELINE / "src"))
from vtclip._srm import fit_reference
from vtclip._srm_diagnostics import diagnose, mapping_changes


class WorkerTests(unittest.TestCase):
    def test_50_iteration_checkpoints_equal_independent_official_prefixes(self):
        from brainiak.funcalign.srm import SRM
        from mpi4py import MPI
        rng = np.random.RandomState(17)
        arrays = {sid: rng.normal(size=(8, 65)) for sid in ["r1", "r2", "r3"]}
        checkpoints = {}
        trace = []
        with threadpool_limits(limits=1):
            result = fit_reference(arrays, list(arrays), 3, 50, 42, diagnostics=trace,
                checkpoint_iterations=[10, 20, 30, 50], iteration_callback=lambda n, m: checkpoints.update({n: m}))
            for n, snapshot in checkpoints.items():
                original = SRM(n_iter=n, features=3, rand_seed=42, comm=MPI.COMM_SELF).fit(list(arrays.values()))
                for name in ["s_", "sigma_s_", "rho2_"]:
                    np.testing.assert_array_equal(getattr(snapshot, name), getattr(original, name))
                for a, b in zip(snapshot.w_, original.w_): np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(result.s_, checkpoints[50].s_)
        self.assertEqual(len(trace), 50)
        self.assertEqual(list(checkpoints), [10, 20, 30, 50])

    def test_mapping_diagnostics_remove_only_a_common_reference_gauge(self):
        rng = np.random.RandomState(81)
        refs, validation, k = ["r1", "r2"], ["v1"], 3
        previous = {sid: np.linalg.qr(rng.normal(size=(8, k)))[0] for sid in refs + validation}
        gauge = np.linalg.qr(rng.normal(size=(k, k)))[0]
        current = {sid: value @ gauge for sid, value in previous.items()}
        rows = mapping_changes(previous, current, refs, validation, k, 10, 20)
        self.assertTrue(all(r["raw_map_change"] > .1 for r in rows))
        self.assertTrue(all(r["gauge_aligned_map_change"] < 1e-12 for r in rows))
        self.assertTrue(all(r["subspace_change"] < 1e-7 for r in rows))
        current["v1"] = previous["v1"]
        rows = mapping_changes(previous, current, refs, validation, k, 10, 20)
        self.assertTrue(all(r["gauge_aligned_map_change"] < 1e-12 for r in rows if r["split_role"] == "reference"))
        self.assertGreater(rows[-1]["gauge_aligned_map_change"], .1)

    def test_streaming_worker_uses_one_temporary_archive_and_no_final_test(self):
        rng = np.random.RandomState(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); refs, ids = ["r1", "r2", "r3"], ["v1"]
            arrays = {"X_" + sid: rng.normal(size=(35, 8)) for sid in refs + ids}
            np.savez(root / "training.npz", cache_role=np.array("training_runs_01_02_only"), reference_ids=np.array(refs),
                     evaluation_ids=np.array(ids), X_final=np.array("protected"), **arrays)
            request = {"reference_ids": refs, "validation_ids": ids, "K": 3, "iterations": 12, "seed": 42,
                "checkpoint_iterations": [4, 8, 12], "evaluate_unconverged": True,
                "training_cache": str(root / "training.npz"), "relative_likelihood_tolerance": 1e-30,
                "convergence_patience": 3, "likelihood_decrease_tolerance": 1e-7,
                "historical_model": str(root / "missing.npz"), "historical_settings_match": False,
                "model_output": str(root / "model.npz"), "result_output": str(root / "qc.json")}
            (root / "request.json").write_text(json.dumps(request))
            command = [sys.executable, "-I", "-B", str(PIPELINE / "analyses/srm_tuning/scripts/worker.py"), str(root / "request.json")]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
                seen = []
                for line in process.stdout:
                    event = json.loads(line); seen.append(event["checkpoint"]["iteration"])
                    self.assertTrue(event["checkpoint"]["numerically_valid"])
                    self.assertFalse(event["checkpoint"]["converged"])
                    self.assertEqual(Path(event["model_path"]), root / "model.npz")
                    self.assertEqual(len(list(root.glob("model*.npz"))), 1)
                    with np.load(event["model_path"], allow_pickle=False) as f:
                        self.assertNotIn("shared_response", f.files)
                        self.assertNotIn("W_final", f.files)
                        self.assertIn("W_v1", f.files)
                    process.stdin.write("continue\n"); process.stdin.flush()
                self.assertEqual(process.wait(), 0, process.stderr.read())
            self.assertEqual(seen, [4, 8, 12])
            self.assertFalse((root / "model.npz").exists())
            result = json.loads((root / "qc.json").read_text())
            self.assertEqual(len(result["trace"]), 12)
            self.assertEqual(len(result["mapping_stability"]), 12)

    def test_observation_preserves_official_fit_and_seed(self):
        from brainiak.funcalign.srm import SRM
        from mpi4py import MPI
        rng = np.random.RandomState(42)
        arrays = {sid: rng.normal(size=(8, 35)) for sid in ["r1", "r2", "r3"]}
        refs = list(arrays)
        with threadpool_limits(limits=1):
            original = SRM(n_iter=6, features=3, rand_seed=42, comm=MPI.COMM_SELF).fit(list(arrays.values()))
            trace = []
            observed = fit_reference(arrays, refs, 3, 6, 42, diagnostics=trace)
            plain = fit_reference(arrays, refs, 3, 6, 42)
        for result in [plain, observed]:
            np.testing.assert_array_equal(original.s_, result.s_)
            np.testing.assert_array_equal(original.sigma_s_, result.sigma_s_)
            np.testing.assert_array_equal(original.rho2_, result.rho2_)
            for a, b in zip(original.w_, result.w_):
                np.testing.assert_array_equal(a, b)
                np.testing.assert_allclose(b.T @ b, np.eye(3), atol=1e-12)
        self.assertEqual([r["iteration"] for r in trace], list(range(1, 7)))
        self.assertTrue(np.isfinite([r["log_likelihood"] for r in trace]).all())

    def test_worker_calibration_only_and_exact_replay(self):
        rng = np.random.RandomState(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); refs, ids = ["r1", "r2", "r3"], ["v1"]
            training = root / "training.npz"
            latent = rng.normal(size=(35, 3))
            arrays = {"X_" + sid: latent @ rng.normal(size=(3, 8)) + .1 * rng.normal(size=(35, 8)) for sid in refs + ids}
            np.savez(training, cache_role=np.array("training_runs_01_02_only"), reference_ids=np.array(refs),
                     evaluation_ids=np.array(ids), X_final=np.zeros((1, 1)), **arrays)
            request = {"reference_ids": refs, "validation_ids": ids, "K": 3, "iterations": 12, "seed": 42,
                "training_cache": str(training), "relative_likelihood_tolerance": .01, "convergence_patience": 3,
                "likelihood_decrease_tolerance": 1e-7, "historical_model": str(root / "missing.npz"),
                "historical_settings_match": True, "model_output": str(root / "model.npz"), "result_output": str(root / "qc.json")}
            getitem = np.lib.npyio.NpzFile.__getitem__
            def guard(archive, key):
                if key == "X_final": raise AssertionError("Final-test response access")
                return getitem(archive, key)
            with patch.object(np.lib.npyio.NpzFile, "__getitem__", guard):
                result = diagnose(request)
            self.assertTrue(result["converged"], result)
            self.assertGreater(result["mean_reference_relative_reconstruction_sse"], 0)
            request["historical_model"] = request["model_output"]
            request["model_output"] = str(root / "unnecessary.npz")
            again = diagnose(request)
            self.assertTrue(again["historical_model_exact_match"])
            self.assertFalse(Path(request["model_output"]).exists())
            self.assertEqual(json.loads((root / "qc.json").read_text())["iterations_completed"], 12)
            with patch("vtclip._srm_diagnostics.fit_reference", side_effect=ValueError("synthetic numerical failure")):
                failed = diagnose(request)
            self.assertFalse(failed["converged"])
            self.assertEqual(failed["status"], "numerical_failure")


if __name__ == "__main__": unittest.main()
