"""Synthetic regression checks for the fixed-k / validation-BSC workflow."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from test_tuning import fixture, footprint, PIPELINE
from vtclip import promises_tuning as shared
from vtclip import promises_validation_tuning as efficient
from vtclip._vt_comparison import evaluate_movies


def config(c):
    return {**c, "diagnostic_strength": .001, "max_iterations": 30,
            "relative_tolerance": None, "mapping_tolerance": None}


class BehaviorTests(unittest.TestCase):
    def test_cap_stop_is_not_a_numerical_failure(self):
        rng = np.random.default_rng(44)
        ids = ["r1", "r2", "r3", "r4"]
        source = {"reference": {sid: rng.normal(size=(30, 6)) for sid in ids}, "prior": np.eye(6)}
        _, _, summary, trace = efficient.fit_reference({"refs": ids}, source, "L", .001,
                                                      {"max_iterations": 1, "tolerance": .001})
        self.assertEqual(summary["reference_status"], "iteration_limit")
        self.assertFalse(summary["converged"])
        self.assertEqual(summary["behavior"], "progressing")
        self.assertGreater(summary["final_absolute_change"], .001)
        self.assertIsNone(summary["error"])
        self.assertEqual(len(trace), 1)

    def test_CLI_defaults_to_small_diagnosis_and_requires_explicit_reference_CV(self):
        path = PIPELINE / "analyses/promises_tuning/scripts/run.py"
        spec = importlib.util.spec_from_file_location("efficient_promises_cli", path)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with patch.object(efficient, "diagnose", return_value={"status": "verified"}) as diagnosis, \
             patch.object(shared, "tune", side_effect=AssertionError("Unexpected reference CV")):
            self.assertEqual(cli.main(["diagnose"]), 0)
        c, output = diagnosis.call_args.args
        self.assertEqual(c["max_iterations"], 30)
        self.assertIsNone(c["relative_tolerance"])
        self.assertEqual(output.name, "cohort80_promises_convergence_v2")
        with self.assertRaises(SystemExit):
            cli.main(["tune"])  # ambiguous old command cannot start the eight-fold job
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(shared, "scope", return_value={"run": Path(tmp) / "source"}), patch.object(shared, "tune") as cv:
                cli.main(["reference-cv", "--output-dir", str(Path(tmp) / "explicit_cv")])
            cv.assert_called_once()

    def test_progress_plateau_cycle_and_convergence_are_descriptive(self):
        def rows(changes, objectives, two_step=None):
            return [{"absolute_template_change": change, "relative_template_change": change,
                     "objective": obj, "two_step_template_change": two_step, "converged": False}
                    for change, obj in zip(changes, objectives)]
        progressing = rows([.06, .05, .04, .03, .02], [5., 4.8, 4.6, 4.5, 4.4])
        plateau = rows([.02] * 5, [4.] * 5)
        cycle = rows([.02] * 5, [4.] * 5, two_step=.0001)
        self.assertEqual(efficient.behavior(progressing)[0], "progressing")
        self.assertEqual(efficient.behavior(plateau)[0], "plateauing")
        self.assertEqual(efficient.behavior(cycle)[0], "oscillating")
        progressing[-1]["converged"] = True
        self.assertEqual(efficient.behavior(progressing)[0], "converged")

    def test_selection_excludes_failures_and_uses_validation_BSC_only(self):
        d = pd.DataFrame({"strength": [0., .001, .003], "validation_BSC": [.4, .4, .99],
                          "selection_eligible": [True, True, False]})
        self.assertEqual(efficient.select_validation(d), 0.)
        d["selection_eligible"] = False
        self.assertIsNone(efficient.select_validation(d))


class EfficientWorkflowTests(unittest.TestCase):
    def test_diagnosis_only_fits_references_once_and_preserves_original_criteria(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run, c = fixture(root); c = config(c)
            before = footprint(run)
            original_get, original_load = np.lib.npyio.NpzFile.__getitem__, np.load
            reads = []
            def guard(archive, key):
                self.assertNotIn("final", key)
                self.assertNotIn(key, ["X_v1", "X_v2"])
                reads.append(key)
                return original_get(archive, key)
            def calibration_only(path, *args, **kwargs):
                self.assertNotEqual(Path(path).name, "denoised_movies.npz")
                return original_load(path, *args, **kwargs)
            with patch.object(shared, "clip_folds", side_effect=AssertionError("Reference CV")), \
                 patch.object(shared, "tune", side_effect=AssertionError("Reference CV")), \
                 patch.object(efficient, "evaluate_movies", side_effect=AssertionError("Evaluation during diagnosis")), \
                 patch.object(efficient, "fit_query", side_effect=AssertionError("Query mapping during diagnosis")), \
                 patch.object(efficient, "fit_template", wraps=efficient.fit_template) as fits, \
                 patch.object(np.lib.npyio.NpzFile, "__getitem__", guard), patch("numpy.load", side_effect=calibration_only):
                m = efficient.diagnose(c, root / "experiment")
            self.assertEqual(fits.call_count, 1)
            args, kwargs = fits.call_args
            self.assertEqual(len(args[0]), 4)  # all designated references
            self.assertEqual(args[2:5], (.001, 30, .001))
            self.assertIsNone(kwargs["relative_tolerance"])
            self.assertIsNone(kwargs["mapping_tolerance"])
            self.assertEqual(m["status"], "verified")
            self.assertFalse(m["validation_response_members_read"])
            self.assertFalse(m["reference_cross_validation_performed"])
            trace = pd.read_csv(root / "experiment/diagnosis/iterations.csv")
            self.assertTrue(trace.elapsed_seconds.ge(0).all())
            self.assertTrue(trace.iteration_seconds.ge(0).all())
            self.assertTrue(trace.elapsed_seconds.is_monotonic_increasing)
            self.assertTrue(trace.converged.iloc[-1])
            self.assertEqual(before, footprint(run))

    def test_optional_search_fits_each_candidate_once_and_never_reads_final_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run, c = fixture(root); c = config(c)
            output = root / "experiment"
            efficient.diagnose(c, output)
            before = footprint(run)
            original_get = np.lib.npyio.NpzFile.__getitem__
            def no_final(archive, key):
                self.assertNotIn("final", key)
                return original_get(archive, key)
            with patch.object(shared, "clip_folds", side_effect=AssertionError("Reference CV")), \
                 patch.object(shared, "final_fit", side_effect=AssertionError("Extra reference fit")), \
                 patch.object(efficient, "fit_template", wraps=efficient.fit_template) as fits, \
                 patch.object(efficient, "evaluate_movies", wraps=evaluate_movies) as evaluations, \
                 patch.object(np.lib.npyio.NpzFile, "__getitem__", no_final):
                m = efficient.validation_tune(c, output)
            self.assertEqual(fits.call_count, len(c["strength_grid"]))
            for call in fits.call_args_list:
                self.assertEqual(len(call.args[0]), 4)
                self.assertEqual(call.args[3:5], (30, .001))
                self.assertIsNone(call.kwargs["relative_tolerance"])
                self.assertIsNone(call.kwargs["mapping_tolerance"])
            self.assertEqual(evaluations.call_count, len(c["strength_grid"]))
            for call in evaluations.call_args_list:
                self.assertEqual(call.args[4], ["v1", "v2"])
                self.assertTrue(call.kwargs["bsc_only"])
                self.assertEqual(call.kwargs["phases"], [("unseen_movie", ["03", "04"])])
            summary = pd.read_csv(output / "validation_tuning/summary.csv")
            self.assertTrue(summary.n_validation.eq(2).all())
            self.assertTrue(summary.selection_eligible.all())
            self.assertEqual(m["selections"][0]["selected_strength"], efficient.select_validation(summary))
            self.assertTrue(m["validation_runs_03_04_used_for_selection"])
            self.assertFalse(m["unbiased_test_performance"])
            self.assertFalse(m["final_test_results_or_responses_read"])
            self.assertEqual(before, footprint(run))
            self.assertFalse(any(p.suffix in {".npy", ".npz"} for p in output.rglob("*")))

    def test_BSC_only_matches_existing_full_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, c = fixture(Path(tmp).resolve()); c = config(c)
            s = efficient.load_scope(c)
            source = shared.calibration_source(s, "L", c, include_folds=False)
            masks, features, minimum = shared.fixed_support(s, source, "L")
            original = pd.read_csv(s["folder"] / "L/participant_metrics.csv", dtype={"scope": str})
            with np.load(source["models"] / "ProMises.npz", allow_pickle=False) as f:
                maps = {sid: f["P_" + sid] for sid in s["refs"] + s["ids"]}
            with patch("vtclip._vt_comparison.aggregate_isc", side_effect=AssertionError("ISC aggregation")), \
                 patch("vtclip._vt_comparison._frob_rows", side_effect=AssertionError("Frobenius aggregation")):
                result = efficient.validation_bsc(s, source, maps, (masks, features, minimum, original))
            np.testing.assert_array_equal(result.original, result.updated)
            self.assertTrue(result.metric.eq("BSC").all())

    def test_failures_are_explicit_and_ineligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, c = fixture(root); c = config(c)
            output = root / "experiment"
            efficient.diagnose(c, output)
            fit = efficient.fit_template
            def fail_one(*args, **kwargs):
                if args[2] == .01:
                    raise np.linalg.LinAlgError("synthetic SVD failure")
                return fit(*args, **kwargs)
            with patch.object(efficient, "fit_template", side_effect=fail_one), \
                 patch.object(efficient, "evaluate_movies", wraps=evaluate_movies) as evaluations:
                efficient.validation_tune(c, output)
            self.assertEqual(evaluations.call_count, 2)
            summary = pd.read_csv(output / "validation_tuning/summary.csv")
            failed = summary.loc[summary.strength.eq(.01)].iloc[0]
            self.assertEqual(failed.status, "numerical_failure")
            self.assertFalse(failed.selection_eligible)
            self.assertTrue(np.isnan(failed.validation_BSC))
            self.assertIn("synthetic", failed.error)

    def test_unverified_diagnosis_settings_and_source_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run, c = fixture(root); c = config(c)
            output = root / "experiment"
            with self.assertRaisesRegex(ValueError, "separate directory"):
                efficient.diagnose(c, run)
            with self.assertRaisesRegex(ValueError, "original absolute tolerance"):
                efficient.diagnose({**c, "relative_tolerance": .001}, output)
            efficient.diagnose(c, output)
            with self.assertRaisesRegex(ValueError, "already exists"):
                efficient.diagnose(c, output)
            with patch.object(efficient, "fit_reference", side_effect=AssertionError("Unexpected fit")):
                with self.assertRaisesRegex(ValueError, "settings/splits differ"):
                    efficient.validation_tune({**c, "max_iterations": 60}, output)
                m = shared.read_json(output / "diagnosis/summary.json")
                m["status"] = "needs_attention"
                shared.write_json(output / "diagnosis/summary.json", m)
                with self.assertRaisesRegex(ValueError, "unconverged"):
                    efficient.validation_tune(c, output)
            self.assertFalse((output / "validation_tuning").exists())


if __name__ == "__main__":
    unittest.main()
