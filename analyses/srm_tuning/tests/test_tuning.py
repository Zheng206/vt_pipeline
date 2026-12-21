"""Small synthetic inputs only; no real cohort response arrays are accessed."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PIPELINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PIPELINE / "src"))
from vtclip import srm_tuning as tuning
from vtclip._srm_diagnostics import convergence
from vtclip._cortical_geometry import HEMIS
from vtclip._vt_features import identity_hash
from vtclip._vt_comparison import evaluate_movies


def footprint(root):
    return {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in root.rglob("*") if p.is_file()}


def fixture(root):
    run = root / "source"
    refs, ids = ["r1", "r2", "r3", "r4"], ["v1", "v2"]
    folder = run / "promises/movie/fraction-1/validation_synthetic"
    folder.mkdir(parents=True)
    (run / "cache").mkdir()
    split = pd.DataFrame({"participant_id": refs + ids + ["final"], "session_id": ["ses-01"] * 7,
                         "split_role": ["reference"] * 4 + ["validation"] * 2 + ["final_test"]})
    split.to_csv(run / "cache/analysis_split.csv", index=False)
    c = tuning.read_json(PIPELINE / "analyses/srm_tuning/config/cohort80_qc_v1.json")
    c.update(source_run=str(run), validation_tag="validation_synthetic", dimensions=[2, 3],
             expected_references=4, expected_validation=2, expected_final_test=1, iterations=6)
    e = {"conditions": ["denoised"], "methods": ["ProMises", "SRM_K2", "SRM_K3"],
         "srm_dimensions": [2, 3], "srm_iterations": 6, "seed": 42, "bootstrap_draws": 10,
         "training_runs": ["01", "02"], "evaluation_runs": ["03", "04"], "movie_session": "ses-01",
         "participant_scope": "reference_validation_only", "cache_dir": str(run / "cache"),
         "output_dir": str(run / "promises")}
    tuning.write_json(folder / "vt_manifest.json", {"configuration": e, "evaluation_ids": ids,
        "status": "complete", "participant_split": "validation", "calibration_fraction": 1.})
    rng = np.random.default_rng(59)
    for hemi, structure in zip(["L", "R"], HEMIS):
        cache = run / "cache/fraction-1" / hemi
        models = run / "promises/models/fraction-1" / hemi / "denoised"
        cache.mkdir(parents=True); (models / "srm").mkdir(parents=True)
        features = pd.DataFrame({"feature_id": [f"f{i}" for i in range(6)], "structure": [structure] * 6, "vertex": np.arange(6)})
        features.to_csv(cache / "features.csv", index=False)
        identity = identity_hash(features)
        tuning.write_json(cache / "manifest.json", {"status": "complete", "calibration_fraction": 1.,
            "identity_sha256": identity, "built_at": "synthetic", "hemisphere": structure})
        tuning.write_json(models / "manifest.json", {"vt_feature_contract": {"identity_sha256": identity, "built_at": "synthetic"},
            "reference_ids": refs, "evaluation_ids": ids, "test_responses_seen_in_fit": False,
            "training_cache": str(cache / "denoised_training.npz")})
        tuning.write_json(models / "srm/manifest.json", {"feature_identity_sha256": identity, "hemisphere": structure,
            "cache_built_at": "synthetic", "reference_ids": refs, "evaluation_ids": ids, "test_data_seen_during_fit": False,
            "dimensions": [2, 3], "n_iter": 6, "seed": 42, "training_cache": str(cache / "denoised_training.npz")})
        segments = pd.DataFrame({"run": ["01", "02", "03", "04"], "video": ["cal1", "cal2", "held3", "held4"],
                                 "video_n": [1] * 4, "sampled_TRs": [60, 60, 117, 117]})
        segments.to_csv(cache / "segments.csv", index=False)
        common = np.ones(120, dtype=bool); common[2] = False
        np.save(cache / "common_training_valid.npy", common)
        training = {"cache_role": np.array("training_runs_01_02_only"), "reference_ids": np.array(refs),
                    "evaluation_ids": np.array(ids), "X_final": np.ones((1, 1)),
                    **{key: features[key].to_numpy(dtype=int if key == "vertex" else str)
                       for key in ["feature_id", "structure", "vertex"]}}
        movie = {"reference_ids": np.array(refs), "evaluation_ids": np.array(ids), "final_03": np.ones((1, 1))}
        for run_id, n in [("01", 60), ("02", 60), ("03", 117), ("04", 117)]:
            shared = rng.normal(size=(n, 6))
            for sid in refs + ids:
                movie[sid + "_" + run_id] = shared + rng.normal(scale=.1, size=(n, 6))
                movie["valid_" + sid + "_" + run_id] = np.ones(n, bool)
        for sid in refs + ids: training["X_" + sid] = np.concatenate([movie[sid + "_01"], movie[sid + "_02"]])[common]
        np.savez(cache / "denoised_training.npz", **training)
        np.savez(cache / "denoised_movies.npz", **movie)
        for k in [2, 3]:
            projection = np.eye(6)[:, :k]
            np.savez(models / f"PCA_K{k}.npz", mean=np.zeros(6), projection=projection)
            np.savez(models / f"srm/K{k}.npz", **{"W_" + sid: projection for sid in refs + ids})
        def apply(x, sid, method, model_dir, condition):
            if method in {"ProMises", "anatomical"}: return x
            return x[:, :int(method.split("K")[1])]
        evaluate_movies(e, cache, models.parent, folder / hemi, ids, 3, transform=apply,
                        phases=[("unseen_movie", ["03", "04"])])
    return run, c


class SelectionTests(unittest.TestCase):
    def test_CLI_defaults_are_separate_and_validation_only(self):
        path = PIPELINE / "analyses/srm_tuning/scripts/run.py"
        spec = importlib.util.spec_from_file_location("srm_cli", path)
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        with patch.object(tuning, "run", return_value={"selected_K": 20, "status": "selected"}) as action:
            self.assertEqual(cli.main([]), 0)
        config, output, python = action.call_args.args
        self.assertEqual(config["dimensions"], [10, 20, 40, 80, 120])
        self.assertEqual(config["iterations"], 50)
        self.assertEqual(config["checkpoint_iterations"], [10, 20, 30, 50])
        self.assertTrue(config["evaluate_unconverged"])
        self.assertEqual(config["seed"], 42)
        self.assertEqual(output.name, "cohort80_srm_tuning_50iter_v2")
        self.assertEqual(python.parent.parent.name, ".venv-srm")

    def test_fixed_global_rule_and_secondary_metric_ignored(self):
        c = {"dimensions": [10, 20], "hemispheres": ["L", "R"]}
        ids = ["v1", "v2"]
        cases = [{"K": k, "hemisphere": h, "converged": True, "status": "scored"} for k in c["dimensions"] for h in c["hemispheres"]]
        participants = [{"participant_id": sid, "hemisphere": h, "K": k, "metric": metric,
                         "SRM": ({(10, "L"): .8, (10, "R"): .2, (20, "L"): .4, (20, "R"): .6}[k, h]
                                 if metric == "BSC" else (1 if k == 20 else 0)), "PCA": .1, "anatomical": .2}
                        for sid in ids for k in c["dimensions"] for h in c["hemispheres"] for metric in ["BSC", "Frobenius"]]
        best, rows = tuning.select(c, ids, cases, participants)
        self.assertEqual(best, 10)  # exact BSC tie, although Frobenius favors K20
        self.assertEqual(rows[0]["n_participants"], 2)
        cases[0]["converged"] = False
        self.assertEqual(tuning.select(c, ids, cases, participants)[0], 20)
        participants = [r for r in participants if not (r["K"] == 20 and r["participant_id"] == "v2")]
        self.assertIsNone(tuning.select(c, ids, cases, participants)[0])

    def test_convergence_diagnostic_is_explicit_and_strict(self):
        def trace(values): return [{"log_likelihood": v} for v in values]
        self.assertTrue(convergence(trace([-100, -99.99, -99.985, -99.98]), 4, .001, 3, 1e-7)[0])
        self.assertFalse(convergence(trace([-100, -99, -98, -97]), 4, .001, 3, 1e-7)[0])
        self.assertEqual(convergence(trace([-100, -99, -101, -101]), 4, .001, 3, 1e-7)[1], "likelihood_decrease")
        self.assertFalse(convergence(trace([-100, np.nan]), 2, .001, 1, 1e-7)[0])
        self.assertFalse(convergence(trace([-100, -100]), 4, .001, 1, 1e-7)[0])


class WorkflowTests(unittest.TestCase):
    def checkpoint_workflow(self, root, *, all_unconverged=False):
        run, c = fixture(root)
        c.update(iterations=50, checkpoint_iterations=[10, 20, 30, 50], evaluate_unconverged=True)
        output = root / "experiment"
        seen = []
        def worker(request, python, directory, *, on_checkpoint):
            self.assertEqual(request["iterations"], 50)
            self.assertEqual(request["seed"], 42)
            for iteration in request["checkpoint_iterations"]:
                converged = not all_unconverged and request["K"] == 2 and iteration >= 30
                trace = [{"iteration": n, "log_likelihood": -100 + n * .001,
                          "relative_likelihood_change": .00001, "elapsed_seconds": n * .001} for n in range(1, iteration + 1)]
                qc = {"K": request["K"], "iteration": iteration, "iterations_completed": iteration,
                      "converged": converged, "numerically_valid": True, "historical_model_exact_match": False,
                      "trace": trace, "status": "converged_by_prespecified_likelihood_diagnostic" if converged else "iteration_limit_without_convergence"}
                on_checkpoint(qc, directory / f"checkpoint-{iteration}.npz", [])
                seen.append((request["K"], iteration))
            return {**qc, "runtime_seconds": 1., "model_fitting_seconds": .2}
        def evaluate(s, source, hemi, k, path):
            iteration = int(path.stem.split("-")[1])
            data = source["metrics"].loc[source["metrics"].method.eq(f"SRM_K{k}")].copy()
            data.loc[data.metric.eq("BSC"), "functional"] = (.35 if k == 2 else .8) + iteration / 1000
            return data
        before = footprint(run)
        with patch.object(tuning, "launch_worker", side_effect=worker) as fits, patch.object(tuning, "evaluate_candidate", side_effect=evaluate) as evaluations:
            result = tuning.run(c, output, PIPELINE / ".venv-srm/bin/python")
        self.assertEqual(fits.call_count, 4)  # once per K/hemisphere, not once per checkpoint
        self.assertEqual(evaluations.call_count, 16)
        self.assertEqual(before, footprint(run))
        self.assertFalse(list(output.rglob("*.npz")))
        return result, output, c

    def test_50_iteration_workflow_reports_unconverged_but_selects_final_converged_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, output, c = self.checkpoint_workflow(Path(tmp))
            self.assertEqual(result["selected_K"], 2)  # K3 has higher BSC but is unconverged
            data = pd.read_csv(output / "checkpoint_metrics.csv")
            self.assertEqual(set(data.iteration), {10, 20, 30, 50})
            final = pd.read_csv(output / "participant_metrics.csv")
            self.assertEqual(set(final.iteration), {50})
            self.assertEqual(len(final), 16)
            selection = pd.read_csv(output / "selection.csv").set_index("K")
            self.assertGreater(selection.loc[3, "validation_BSC"], selection.loc[2, "validation_BSC"])
            self.assertFalse(selection.loc[3, "selection_eligible"])
            qc = pd.read_csv(output / "checkpoint_qc.csv")
            self.assertIn("scored_unconverged", set(qc.status))
            deltas = pd.read_csv(output / "bsc_stability.csv")
            self.assertEqual(len(deltas), 40)
            np.testing.assert_allclose(deltas.loc[deltas.iteration_from.eq(10) & deltas.iteration_to.eq(50), "delta_BSC"], .04)
            frozen = tuning.read_json(output / "frozen_srm_configuration.json")
            self.assertEqual(frozen["selection_iteration"], 50)
            self.assertEqual(frozen["fitting"]["iterations"], 50)
            self.assertEqual(frozen["preprocessing_and_evaluation"]["srm_iterations"], 50)
            report = (output / "report.html").read_text()
            self.assertIn("iteration 50 only", report)
            self.assertIn("gauge", report)
            self.assertIn("Participant-level paired final-iteration gains", report)
            with patch.object(tuning, "launch_worker", side_effect=AssertionError("Unnecessary refit")):
                again = tuning.run(c, output, PIPELINE / ".venv-srm/bin/python")
            self.assertEqual(again["selected_K"], 2)

    def test_no_qualifying_50_iteration_fit_still_reports_validation_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, output, _ = self.checkpoint_workflow(Path(tmp), all_unconverged=True)
            self.assertIsNone(result["selected_K"])
            self.assertEqual(result["status"], "no_eligible_K")
            self.assertFalse((output / "frozen_srm_configuration.json").exists())
            self.assertEqual(len(pd.read_csv(output / "participant_metrics.csv")), 16)

    def test_source_validation_only_and_output_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run, c = fixture(root)
            s = tuning.scope(c); source = tuning.source_for(s, "L", c)
            self.assertEqual(source["n_calibration_frames"], 119)
            bad = {**c, "validation_tag": "final_test"}
            with self.assertRaises(ValueError): tuning.scope(bad)
            with self.assertRaises(ValueError): tuning.run(c, run / "bad", Path("unused"))
            destination = root / "unowned"; destination.mkdir(); (destination / "keep.txt").write_text("preserve")
            with self.assertRaises(ValueError): tuning.run(c, destination, Path("unused"))

    def test_paired_scores_and_frozen_evaluation_match_historical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _, c = fixture(root)
            s = tuning.scope(c); s["anatomical_control_method"] = c["anatomical_control_method"]
            source = tuning.source_for(s, "L", c)
            original = source["metrics"].loc[source["metrics"].method.eq("SRM_K2")]
            scores = tuning.evaluate_candidate(s, source, "L", 2, source["models"] / "denoised/srm/K2.npz")
            records = tuning.participant_records(s, source, "L", 2, scores)
            np.testing.assert_allclose(scores.functional, original.functional, rtol=1e-12)
            self.assertEqual(len(records), 4)
            self.assertTrue(all(r["gain_over_PCA"] == 0 for r in records))
            broken = scores.copy(); broken.loc[broken.metric.eq("BSC"), "anat"] = .123
            with self.assertRaises(ValueError): tuning.participant_records(s, source, "L", 2, broken)

    def test_full_workflow_reuses_scores_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run, c = fixture(root); before = footprint(run)
            destination = root / "experiment"
            def worker(request, python, directory):
                self.assertNotIn("movies", request["training_cache"])
                self.assertNotIn("final", request["reference_ids"] + request["validation_ids"])
                return {"K": request["K"], "converged": True, "historical_model_exact_match": True,
                    "trace": [{"iteration": i, "log_likelihood": -100 + i * .001,
                               "relative_likelihood_change": .00001, "elapsed_seconds": i * .001} for i in range(1, 7)],
                    "status": "converged_by_prespecified_likelihood_diagnostic", "iterations_completed": 6}
            with patch.object(tuning, "launch_worker", side_effect=worker) as fits, \
                 patch.object(tuning, "evaluate_candidate", side_effect=AssertionError("Unnecessary evaluation")):
                result = tuning.run(c, destination, PIPELINE / ".venv-srm/bin/python")
            self.assertEqual(fits.call_count, 4)
            self.assertEqual(result["selected_K"], 2)
            self.assertEqual(before, footprint(run))
            frozen = tuning.read_json(destination / "frozen_srm_configuration.json")
            self.assertEqual(frozen["fitting"]["seed"], 42)
            self.assertFalse(frozen["final_test"]["accessed"])
            self.assertEqual(frozen["BSC"]["minimum_references"], {"L": 3, "R": 3})
            self.assertFalse(list(destination.rglob("*.npz")))
            frozen_before = (destination / "frozen_srm_configuration.json").read_text()
            with patch.object(tuning, "launch_worker", side_effect=AssertionError("Unnecessary refit")):
                tuning.run(c, destination, PIPELINE / ".venv-srm/bin/python")
            self.assertEqual(frozen_before, (destination / "frozen_srm_configuration.json").read_text())
            self.assertIn("PCA-K", (destination / "report.html").read_text())

    def test_failed_and_unconverged_candidates_never_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _, c = fixture(root); destination = root / "experiment"
            def worker(request, python, directory):
                return {"K": request["K"], "converged": False, "historical_model_exact_match": False,
                        "trace": [], "status": "iteration_limit_without_convergence", "iterations_completed": 6}
            with patch.object(tuning, "launch_worker", side_effect=worker), \
                 patch.object(tuning, "evaluate_candidate", side_effect=AssertionError("Unconverged fit evaluated")):
                result = tuning.run(c, destination, PIPELINE / ".venv-srm/bin/python")
            self.assertIsNone(result["selected_K"])
            self.assertFalse((destination / "frozen_srm_configuration.json").exists())
            self.assertTrue((destination / "report.html").exists())


if __name__ == "__main__": unittest.main()
