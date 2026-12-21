"""Synthetic checks only; never open the real cohort's response arrays."""
import json
import importlib.util
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from test_tuning import fixture, footprint, PIPELINE
from vtclip import promises_sensitivity as workflow
from vtclip import promises_tuning as shared
from vtclip._promises import fit_template, normalized_inputs, polar_update, verify_upstream_numeric


def config(c):
    return {**c, "diagnostic_strength": .001, "max_iterations": 60, "relative_tolerance": None,
            "mapping_tolerance": None, "checkpoint_interval": 2, "historical_diagnosis": None, "resume_directory": None}


class CoreTests(unittest.TestCase):
    def test_CLI_has_three_separate_stages_and_a_new_output_directory(self):
        path = PIPELINE / "analyses/promises_tuning/scripts/sensitivity.py"
        spec = importlib.util.spec_from_file_location("sensitivity_cli", path)
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        for stage, function in [("convergence", "convergence"), ("scaling", "scaling_sensitivity"), ("tune", "tuning")]:
            with patch.object(workflow, function, return_value={"status": "complete"}) as run:
                self.assertEqual(cli.main([stage]), 0)
            self.assertEqual(run.call_args.args[0]["max_iterations"], 60)
            self.assertEqual(run.call_args.args[1].name, "cohort80_promises_sensitivity_v3")

    def test_CLI_commands_use_new_protocol_and_never_reference_CV(self):
        spec = importlib.util.spec_from_file_location("sensitivity_cli", PIPELINE / "analyses/promises_tuning/scripts/sensitivity.py")
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        for command, function in [("convergence", "convergence"), ("scaling", "scaling_sensitivity"), ("tune", "tuning")]:
            with patch.object(workflow, function, return_value={"status": "complete"}) as action, \
                 patch.object(shared, "tune", side_effect=AssertionError("Reference CV")):
                self.assertEqual(cli.main([command]), 0)
            c, output = action.call_args.args
            self.assertEqual(c["max_iterations"], 60)
            self.assertEqual(c["strength_grid"], [0., .0001, .0003, .001, .003, .01])
            self.assertEqual(c["tolerance"], .001)
            self.assertEqual(output.name, "cohort80_promises_sensitivity_v3")

    def test_default_protocol_is_60_steps_and_requested_six_value_grid(self):
        c = shared.read_json(PIPELINE / "analyses/promises_tuning/config/sensitivity_cohort80_qc_v1.json")
        self.assertEqual(c["max_iterations"], 60)
        self.assertEqual(c["tolerance"], .001)
        self.assertIsNone(c["relative_tolerance"])
        self.assertEqual(c["strength_grid"], [0., .0001, .0003, .001, .003, .01])

    def test_selection_is_separate_by_scaling_and_ignores_secondary_metric(self):
        rows = [{"hemisphere": "L", "scaling": mode, "strength": k, "selection_eligible": True,
                 "converged": True, "validation_BSC": bsc, "validation_Frobenius": frob}
                for mode, k, bsc, frob in [(False, 0., .3, .9), (False, .001, .4, .1),
                                          (True, 0., .5, .1), (True, .001, .5, .9)]]
        selected = workflow.select_by_scaling(rows)
        self.assertEqual([r["selected_strength"] for r in selected], [.001, 0.])

    def test_both_modes_match_authors_and_resume_exactly(self):
        rng = np.random.default_rng(23)
        data = [rng.normal(size=(25, 5)) for _ in range(3)]
        for scaling in [False, True]:
            details, states = [], []
            full, r_full, changes = fit_template(data, np.eye(5), .001, 9, 0., scaling, diagnostics=details)
            plain, r_plain, plain_changes = fit_template(data, np.eye(5), .001, 9, 0., scaling)
            np.testing.assert_array_equal(full, plain)
            np.testing.assert_array_equal(changes, plain_changes)
            def capture(s): states.append({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in s.items()})
            fit_template(data, np.eye(5), .001, 4, 0., scaling, diagnostics=[], state_callback=capture)
            later = []
            resumed, r_resumed, _ = fit_template(data, np.eye(5), .001, 9, 0., scaling, diagnostics=later, initial_state=states[-1])
            np.testing.assert_array_equal(full, resumed)
            self.assertEqual([r["iteration"] for r in later], [5, 6, 7, 8, 9])
            self.assertIsNone(later[0]["mapping_change_mean"])
            self.assertTrue(all(row["objective_change"] <= 1e-10 for row in details))
            for a, b, c in zip(r_full, r_resumed, r_plain):
                np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(a, c)
                np.testing.assert_allclose(a.T @ a, np.eye(5), atol=1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = json.loads((PIPELINE / "resources/promises_reference_v1/receipt.json").read_text())
            for entry in receipt["files"]: entry["path"] = str(PIPELINE / entry["path"])
            path = Path(tmp) / "receipt.json"; path.write_text(json.dumps(receipt))
            self.assertEqual(verify_upstream_numeric(path)["maximum_template_absolute_error"], 0.)

    def test_scaled_objective_matches_direct_expression(self):
        rng = np.random.default_rng(11)
        data = [rng.normal(size=(20, 5)) for _ in range(3)]
        prior = np.exp(-np.abs(np.arange(5)[:, None] - np.arange(5)[None, :]) / 5.)
        rows, states = [], []
        def capture(s): states.append({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in s.items()})
        M, _, _ = fit_template(data, prior, .001, 4, 0., True, diagnostics=rows, state_callback=capture)
        loss, penalty = 0., 0.
        for x in normalized_inputs(data):
            stats = {}
            y, r = polar_update(x, prior, .001, states[-1]["previous_template"], True, diagnostics=stats)
            loss += .5 * np.linalg.norm(y-M)**2
            penalty -= .001 * stats["alignment_scale"] * np.sum(prior*r)
        self.assertAlmostEqual(rows[-1]["objective"], loss + penalty, places=12)
        self.assertEqual(rows[-1]["objective_convention"], "scaled_update")


class WorkflowTests(unittest.TestCase):
    def test_saved_historical_template_seeds_the_existing_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); run, c = fixture(root); c = config(c)
            vm_path = run / "promises/movie/fraction-1/validation_test/vt_manifest.json"
            vm = shared.read_json(vm_path); vm["configuration"]["promises"]["tolerance"] = 1e-12
            shared.write_json(vm_path, vm)
            model_path = run / "promises/models/fraction-1/L/denoised/ProMises_manifest.json"
            original = shared.read_json(model_path); original.update(iterations=1, converged=False)
            shared.write_json(model_path, original)
            c.update(tolerance=1e-12, max_iterations=8)
            s = shared.scope(c); source = shared.calibration_source(s, "L", c, include_folds=False)
            trace = []
            expected, _, _ = fit_template(list(source["reference"].values()), source["prior"], .001, 8, 1e-12, diagnostics=trace)
            old = root / "old_diagnosis"; old.mkdir()
            shared.write_json(old / "summary.json", {"source_run": str(run), "reference_ids": s["refs"],
                "validation_ids": s["ids"], "configuration": {"diagnostic_strength": .001},
                "optimizer": {"tolerance": 1e-12}, "inputs": s["inputs"] + source["inputs"]})
            pd.DataFrame([{"hemisphere": "L", **r} for r in trace]).to_csv(old / "iterations.csv", index=False)
            c["historical_diagnosis"] = str(old)
            with patch.object(workflow, "fit_template", wraps=fit_template) as fit:
                state, _, summary, continued = workflow.fit_case(s, source, "L", .001, False, c, root / "new")
            self.assertEqual(fit.call_args.kwargs["initial_state"]["iteration"], 1)
            self.assertEqual(len(continued), 8)
            np.testing.assert_array_equal(state["template"], expected)
            self.assertIn("saved historical template", summary["resume_origin"])

    def test_checkpoint_resumes_without_repeating_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); _, c = fixture(root); c = config(c)
            s = shared.scope(c); source = shared.calibration_source(s, "L", c, include_folds=False)
            c.update(max_iterations=8, tolerance=0.)  # core-only continuation test
            output = root / "experiment"
            save = workflow.save_checkpoint
            for scaling in [False, True]:
                def interrupt(path, state, trace, key, summary=None):
                    save(path, state, trace, key, summary)
                    if state["iteration"] == 4 and summary is None: raise KeyboardInterrupt("synthetic")
                with patch.object(workflow, "save_checkpoint", side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        workflow.fit_case(s, source, "L", .001, scaling, c, output, need_maps=True)
                with patch.object(workflow, "fit_template", wraps=fit_template) as fitting:
                    state, maps, summary, trace = workflow.fit_case(s, source, "L", .001, scaling, c, output, need_maps=True)
                self.assertEqual(fitting.call_args.kwargs["initial_state"]["iteration"], 4)
                self.assertEqual(len(trace), 8)
                expected, rotations, _ = fit_template(list(source["reference"].values()), source["prior"], .001, 8, 0., scaling)
                np.testing.assert_array_equal(state["template"], expected)
                for sid, r in zip(s["refs"], rotations): np.testing.assert_array_equal(maps[sid], r)
                with np.load(workflow.checkpoint_path(output, "L", scaling), allow_pickle=False) as cp:
                    self.assertEqual(set(cp.files), {"template", "previous_template", "manifest"})
                with patch.object(workflow, "fit_template", side_effect=AssertionError("Unnecessary refit")):
                    _, _, cached, _ = workflow.fit_case(s, source, "L", .001, scaling, c, output)
                self.assertEqual(cached["iterations"], 8)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                workflow.read_checkpoint(workflow.checkpoint_path(output, "L", False), "wrong identity")

    def test_stages_isolate_factors_preserve_sources_and_restart_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); run, c = fixture(root); c = config(c)
            c["max_iterations"] = 400  # still tiny 6-feature arrays; exercise converged True-mode scoring
            output, before = root / "experiment", footprint(run)
            original_get, original_load = np.lib.npyio.NpzFile.__getitem__, np.load
            def no_final(archive, key):
                self.assertNotIn("final", key)
                return original_get(archive, key)
            def calibration_only(path, *args, **kwargs):
                self.assertNotEqual(Path(path).name, "denoised_movies.npz")
                return original_load(path, *args, **kwargs)
            with patch.object(shared, "clip_folds", side_effect=AssertionError("Reference CV")), \
                 patch.object(np.lib.npyio.NpzFile, "__getitem__", no_final), patch("numpy.load", side_effect=calibration_only):
                self.assertTrue(workflow.convergence(c, output)["calibration_only"])
                self.assertTrue(workflow.scaling_sensitivity(c, output)["calibration_only"])
            self.assertEqual(before, footprint(run))
            count, fit = 0, workflow.fit_template
            def counted(*args, **kwargs):
                nonlocal count
                count += 1
                self.assertEqual(len(args[0]), 4); self.assertEqual(args[3:5], (400, .001))
                return fit(*args, **kwargs)
            with patch.object(np.lib.npyio.NpzFile, "__getitem__", no_final), \
                 patch.object(shared, "clip_folds", side_effect=AssertionError("Reference CV")), \
                 patch.object(workflow, "fit_template", side_effect=counted), \
                 patch.object(workflow, "evaluate_movies", wraps=workflow.evaluate_movies) as evaluation:
                selected = workflow.tuning(c, output)
            self.assertEqual(count, 2 * (len(c["strength_grid"]) - 1))
            for call in evaluation.call_args_list:
                self.assertEqual(call.args[4], ["v1", "v2"])
                self.assertTrue(call.kwargs["bsc_and_frobenius"])
                self.assertEqual(call.kwargs["phases"], [("unseen_movie", ["03", "04"])])
                R = call.kwargs["transform"](np.eye(6), "r1", "ProMises", None, "denoised")
                np.testing.assert_allclose(R.T @ R, np.eye(6), atol=1e-12)  # no training scale applied to movies
            self.assertTrue(selected["validation_runs_03_04_used_for_selection"])
            self.assertFalse(selected["unbiased_test_performance"])
            self.assertFalse(selected["final_test_results_or_responses_read"])
            summary = pd.read_csv(output / "validation_tuning/summary.csv")
            self.assertEqual(len(summary), 2 * len(c["strength_grid"]))
            self.assertEqual(set(summary.scaling), {False, True})
            self.assertTrue((summary.loc[~summary.converged, "selection_eligible"] == False).all())
            paired = pd.read_csv(output / "validation_tuning/participant_metrics.csv")
            self.assertEqual(set(paired.metric), {"BSC", "Frobenius"})
            self.assertEqual(set(paired.participant_id), {"v1", "v2"})
            self.assertEqual(set(paired.scaling), {False, True})
            self.assertEqual(before, footprint(run))
            with patch.object(workflow, "fit_template", side_effect=AssertionError("Unnecessary refit")), \
                 patch.object(workflow, "evaluate_movies", side_effect=AssertionError("Unnecessary evaluation")):
                workflow.tuning(c, output)
            self.assertEqual(len(list((output / "checkpoints").glob("*.npz"))), 2)
            self.assertTrue((output / "report.html").is_file())
            self.assertTrue((output / "validation_tuning/comparison.csv").is_file())

    def test_reduced_metrics_match_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); _, c = fixture(root); c = config(c)
            s = shared.scope(c); source = shared.calibration_source(s, "L", c, include_folds=False)
            original = pd.read_csv(s["folder"] / "L/participant_metrics.csv", dtype={"scope": str})
            with np.load(source["models"] / "ProMises.npz", allow_pickle=False) as f:
                maps = {sid: f["P_"+sid] for sid in s["refs"] + s["ids"]}
            with patch("vtclip._vt_comparison.aggregate_isc", side_effect=AssertionError("ISC aggregation")):
                paired = workflow.evaluate_validation(s, source, maps, original, shared.fixed_support(s, source, "L"))
            np.testing.assert_array_equal(paired.original, paired.updated)
            self.assertEqual(set(paired.metric), {"BSC", "Frobenius"})


if __name__ == "__main__":
    unittest.main()
