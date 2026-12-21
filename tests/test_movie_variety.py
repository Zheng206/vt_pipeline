"""Small synthetic tests; no participant data or full experiments are accessed."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from vtclip.runtime import ROOT
from vtclip.movie_variety import plan_selections, selection_configs, source_inventory
from vtclip._report_variety import summarize, render, collect
from vtclip._vt_movie import prepare
from vtclip._cortical_geometry import HEMIS


def settings(seconds=120):
    return {**json.loads((ROOT / "config/movie_variety.json").read_text()), "total_seconds": seconds}


def clips(lengths=(350,) * 8):
    return [{"movie": f"movie-{i}", "run": "01" if i < 4 else "02", "grid_frames": n + 10,
             "duration_seconds": (n + 10) * .46 + 4.6, "lag_seconds": 4.6,
             "global_offset": sum(x + 10 for x in lengths[:i]),
             "eligible_indices": list(range(5, n + 5))} for i, n in enumerate(lengths)]


class PlanningTests(unittest.TestCase):
    def test_equal_duration_unique_combinations_and_reproducibility(self):
        first = plan_selections(clips(), .46, settings(), ["r1", "r2", "v1"])
        self.assertEqual(first, plan_selections(clips(), .46, settings(), ["r1", "r2", "v1"]))
        self.assertEqual(first["status"], "ready")
        self.assertEqual(first["total_budget_frames"], 260)
        self.assertEqual(first["total_usable_frames"] % 4, 0)
        self.assertAlmostEqual(first["actual_calibration_seconds"], 119.6)
        self.assertEqual([c["available_unique_selections"] for c in first["conditions"]], [8, 28, 70])
        self.assertEqual([c["selected_unique_selections"] for c in first["conditions"]], [8, 20, 20])
        for count in [1, 2, 4]:
            combinations = set()
            for selection in (s for s in first["selections"] if s["clip_count"] == count):
                identity = tuple(c["movie"] for c in selection["clips"])
                self.assertNotIn(identity, combinations)
                combinations.add(identity)
                self.assertEqual(len(selection["calibration_indices"]), first["total_usable_frames"])
                self.assertEqual(len(selection["calibration_cv_blocks"]), first["total_usable_frames"])
                self.assertEqual(selection["participant_count"], 3)
                self.assertAlmostEqual(selection["elapsed_span_seconds"], 119.6)
                for clip in selection["clips"]:
                    self.assertEqual(clip["usable_frames"], first["total_usable_frames"] // count)
                    self.assertEqual(clip["window_frames"], 260 // count)
                    self.assertEqual(len(clip["local_stimulus_indices"]), first["total_usable_frames"] // count)
                    self.assertGreater(clip["local_stimulus_indices"][0], 0)
                    self.assertGreaterEqual(min(clip["local_stimulus_indices"]), clip["window_start_index"])
                    self.assertLess(max(clip["local_stimulus_indices"]), clip["window_stop_index_exclusive"])
                    self.assertEqual(clip["available_usable_frames"], clip["usable_frames"] + clip["usable_rows_set_aside_for_matching"])
                    self.assertEqual(clip["window_frames"], clip["available_usable_frames"] + clip["censored_grid_rows_in_window"])
                    np.testing.assert_allclose(np.asarray(clip["response_sample_seconds"]) - clip["stimulus_relative_seconds"], 4.6)
        changed = plan_selections(clips(), .46, {**settings(), "seed": 7}, ["r1", "r2", "v1"])
        self.assertNotEqual(first["selections"], changed["selections"])

    def test_censoring_uses_intersection_and_records_elapsed_span(self):
        inventory = clips()
        for clip in inventory:
            clip["eligible_indices"] = list(range(5, 355, 2))
        plan = plan_selections(inventory, .46, settings(64), ["r", "v"])
        self.assertEqual(plan["status"], "ready")
        for s in plan["selections"]:
            self.assertGreater(s["elapsed_span_seconds"], s["usable_seconds"])
            for c in s["clips"]:
                self.assertTrue(all(i % 2 == 1 for i in c["local_stimulus_indices"]))
                self.assertGreater(c["censored_grid_rows_in_window"], 0)

    def test_infeasibility_does_not_silently_lower_budget(self):
        inventory = clips((100,) * 8)
        plan = plan_selections(inventory, .46, settings(), ["r", "v"])
        self.assertEqual(plan["status"], "infeasible")
        self.assertEqual(plan["total_budget_frames"], 260)
        self.assertAlmostEqual(plan["max_feasible_common_seconds"], 49.68)
        self.assertTrue(plan["problems"])
        self.assertEqual(plan_selections(inventory, .46, settings(40), ["r", "v"])["status"], "ready")

    def test_rejects_eval_clips_duplicates_and_bad_indices(self):
        for mutation in [lambda c: c[0].update(run="03"),
                         lambda c: c[0].update(movie=c[1]["movie"]),
                         lambda c: c[0].update(eligible_indices=[0, 0]),
                         lambda c: c[0].update(eligible_indices=[9999])]:
            inventory = clips()
            mutation(inventory)
            with self.assertRaises(ValueError):
                plan_selections(inventory, .46, settings(), ["r", "v"])

    def test_model_minimum_is_respected_without_extending_windows(self):
        inventory = clips()
        for clip in inventory:
            clip["eligible_indices"] = list(range(0, clip["grid_frames"], 2))
        plan = plan_selections(inventory, .46, settings(), ["r", "v"], minimum_frames=120)
        self.assertEqual(plan["status"], "ready")
        self.assertGreaterEqual(plan["total_usable_frames"], 120)
        self.assertLess(plan["total_usable_frames"], plan["total_budget_frames"])
        self.assertTrue(all(s["elapsed_span_seconds"] == plan["actual_calibration_seconds"] for s in plan["selections"]))
        impossible = plan_selections(clips((100,) * 8), .46, settings(), ["r", "v"], minimum_frames=120)
        self.assertEqual(impossible["status"], "infeasible")
        self.assertEqual(impossible["max_feasible_common_seconds"], 0)

    def test_configs_preserve_hyperparameters_and_source_files(self):
        base = {"output_dir": "old/base", "cache_dir": "old/cache", "methods": ["GPA"],
                "seed": 42, "gpa_iterations": 6, "srm_dimensions": [10, 20, 120]}
        extended = {**deepcopy(base), "methods": ["GPA", "ProMises"], "output_dir": "old/promises",
                    "promises": {"parent_configuration": "old/config/base.json", "output_dir": "old/promises", "strength_grid": [0, .01]}}
        original = deepcopy((base, extended))
        with tempfile.TemporaryDirectory() as temp:
            b, e = selection_configs(base, extended, Path(temp))
            self.assertEqual((base, extended), original)
            for key in set(base) - {"output_dir", "cache_dir"}:
                self.assertEqual(b[key], base[key])
            self.assertEqual(e["promises"]["strength_grid"], extended["promises"]["strength_grid"])
            from vtclip._promises import parent_configuration
            self.assertEqual(parent_configuration(e), b)

    def test_inventory_never_reads_evaluation_or_final_test(self):
        from vtclip import _vt_movie
        split = pd.DataFrame({"participant_id": ["r1", "r2", "v1", "final"],
                              "split_role": ["reference", "reference", "validation", "final_test"],
                              "alignment_role": ["reference", "reference", "evaluation", "evaluation"]})
        calls = []
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            seg = pd.DataFrame({"run": ["01", "02", "03", "04"], "video": ["a", "b", "c", "d"],
                                "video_n": [1] * 4, "sampled_TRs": [20] * 4, "min_duration_s": [20] * 4})
            seg.to_csv(temp / "segments.csv", index=False)
            (temp / "manifest.json").write_text(json.dumps({"TR_seconds": .46, "nuisance_fit_scope": "clip"}))
            def sync(e, n, contract, sid, run, fraction, segments):
                self.assertNotEqual(sid, "final")
                self.assertIn(run, ["01", "02"])
                calls.append((sid, run))
                mask = np.ones(20, bool)
                if sid == "v1":
                    mask[7] = False
                return np.zeros((20, 2)), mask, [], str(temp / "manifest.json")
            with patch.object(_vt_movie, "split_table", return_value=split), patch.object(_vt_movie, "synchronize", side_effect=sync), patch.object(_vt_movie, "check_resources", return_value={"feature_contract": {}}):
                inventory, tr, ids, _, _ = source_inventory({"training_runs": ["01", "02"], "movie_segments": str(temp / "segments.csv"), "lag_seconds": 4.6}, {})
            self.assertEqual(len(calls), 6)
            self.assertEqual(ids, ["r1", "r2", "v1"])
            self.assertEqual(tr, .46)
            self.assertTrue(all(7 not in c["eligible_indices"] for c in inventory))


class PreparationTests(unittest.TestCase):
    """Exercise the actual shared cache writer on tiny in-memory observations."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.e = {"analysis_split": "synthetic", "participant_scope": "reference_validation_only",
                  "movie_segments": str(self.root / "segments.csv"), "calibration_fractions": [.5, 1.],
                  "training_runs": ["01", "02"], "evaluation_runs": ["03", "04"]}
        self.n = {"feature_extraction": {"reference_cifti": "synthetic"}, "fit_scope": "clip"}
        self.features = pd.DataFrame({"feature_id": ["l1", "l2", "r1", "r2"],
                                     "structure": [HEMIS[0]] * 2 + [HEMIS[1]] * 2, "vertex": [0, 1, 0, 1]})
        self.split = pd.DataFrame({"participant_id": ["r1", "r2", "v1", "final"],
                                   "alignment_role": ["reference", "reference", "evaluation", "evaluation"],
                                   "split_role": ["reference", "reference", "validation", "final_test"]})
        pd.DataFrame({"run": ["01", "02", "03", "04"], "sampled_TRs": [12] * 4}).to_csv(self.root / "segments.csv", index=False)
        rng = np.random.default_rng(81)
        self.arrays = {(s, r): rng.normal(size=(12, 4)) for s in ["r1", "r2", "v1"] for r in ["01", "02", "03", "04"]}

    def build(self, folder, **kwargs):
        from vtclip import _vt_movie
        def sync(e, n, contract, sid, run, fraction, segments):
            self.assertNotEqual(sid, "final")
            return self.arrays[sid, run].copy(), np.ones(12, bool), [], "synthetic_manifest"
        with ExitStack() as stack:
            stack.enter_context(patch.object(_vt_movie, "check_resources", return_value={"feature_contract": {}}))
            stack.enter_context(patch.object(_vt_movie, "split_table", return_value=self.split))
            stack.enter_context(patch.object(_vt_movie, "feature_table", return_value=self.features))
            stack.enter_context(patch.object(_vt_movie, "synchronize", side_effect=sync))
            stack.enter_context(patch("nibabel.load", return_value=None))
            stack.enter_context(patch("vtclip._movie_clip_nuisance.fit_clips", side_effect=AssertionError("Nuisance refit")))
            prepare(self.e, self.n, folder, **kwargs)

    def test_selected_calibration_normalization_and_no_leakage(self):
        selected = [2, 3, 4, 15, 16, 17]
        first = self.root / "selected"
        self.build(first, calibration_indices=selected)
        training = np.concatenate([self.arrays["r1", r][:, :2] for r in ["01", "02"]])
        with np.load(first / "fraction-1/L/normalization.npz") as norm:
            np.testing.assert_allclose(norm["mean_denoised_r1"], training[selected].mean(axis=0))
        for s in ["r1", "r2", "v1"]:
            for r in ["03", "04"]:
                self.arrays[s, r] += 100000
            for r, offset in [("01", 0), ("02", 12)]:
                unselected = ~np.isin(np.arange(12) + offset, selected)
                self.arrays[s, r][unselected] += 10000
        second = self.root / "perturbed"
        self.build(second, calibration_indices=selected)
        for hemi in ["L", "R"]:
            for file in ["denoised_training.npz", "normalization.npz"]:
                with np.load(first / "fraction-1" / hemi / file) as a, np.load(second / "fraction-1" / hemi / file) as b:
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(np.flatnonzero(np.load(first / "fraction-1" / hemi / "common_training_valid.npy")), selected)
        self.assertFalse((first / "fraction-0.5").exists())

    def test_default_fraction_workflow_matches_full_selected_rows(self):
        self.build(self.root / "legacy")
        self.build(self.root / "explicit_none", calibration_indices=None)
        self.build(self.root / "full", calibration_indices=list(range(24)))
        for hemi in ["L", "R"]:
            for fraction in [.5, 1.]:
                for file in ["denoised_training.npz", "normalization.npz", "denoised_movies.npz"]:
                    with np.load(self.root / f"legacy/fraction-{fraction:g}" / hemi / file) as a, np.load(self.root / f"explicit_none/fraction-{fraction:g}" / hemi / file) as b:
                        for key in a.files:
                            np.testing.assert_array_equal(a[key], b[key])
                        if fraction == 1:
                            with np.load(self.root / "full/fraction-1" / hemi / file) as c:
                                for key in a.files:
                                    np.testing.assert_array_equal(a[key], c[key])

    def test_invalid_calibration_rows_and_constant_vertices_abort(self):
        for selected in [[0, 0], [-1, 2], [24], [1.5], []]:
            with self.assertRaisesRegex(ValueError, "indices"):
                self.build(self.root / "bad", calibration_indices=selected)
        self.arrays["r1", "01"][:, 0] = 1
        with self.assertRaisesRegex(ValueError, "Constant/invalid"):
            self.build(self.root / "constant", calibration_indices=[0, 1, 2])


class ReportTests(unittest.TestCase):
    def example(self):
        plan = plan_selections(clips((100,) * 4), .46, {**settings(20), "selections_per_condition": 2}, ["r", "a", "b", "c"])
        plan.update(validation_ids=["a", "b", "c"], base_configuration={"bootstrap_draws": 100, "seed": 42})
        rows = []
        for s in plan["selections"]:
            for i, participant in enumerate(plan["validation_ids"]):
                value = .1 * i + s["clip_count"] * .01
                rows.append({"participant_id": participant, "selection_id": s["id"], "clip_count": s["clip_count"],
                             "method": "GPA", "metric": "ISC", "hemisphere": "L", "value": value, "gain_anatomical": value - .05})
        return pd.DataFrame(rows), plan

    def test_paired_condition_inference_and_selection_sd(self):
        scores, plan = self.example()
        summary, delta, _, eligibility = summarize(scores, plan)
        self.assertTrue(eligibility.balanced.all())
        self.assertTrue((summary.n_participants == 3).all())
        self.assertTrue((summary.selection_sd.fillna(0).abs() < 1e-12).all())
        row = delta.loc[delta.comparison.eq("4 minus 1 clips")].iloc[0]
        self.assertAlmostEqual(row.performance_difference, .03)
        self.assertAlmostEqual(row.participant_ci_low, .03)
        self.assertAlmostEqual(row.participant_ci_high, .03)

    def test_existing_evaluator_handles_an_empty_training_run(self):
        from vtclip._vt_comparison import evaluate_movies
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as temp:
            cache, models, output = (Path(temp) / p for p in ["cache", "models", "evaluation"])
            cache.mkdir()
            np.save(cache / "common_training_valid.npy", np.r_[np.ones(120, bool), np.zeros(120, bool)])
            pd.DataFrame({"run": ["01", "02", "03", "04"], "video": ["a", "b", "c", "d"],
                          "video_n": [1] * 4, "sampled_TRs": [120] * 4}).to_csv(cache / "segments.csv", index=False)
            arrays = {"reference_ids": np.array(["r1", "r2"]), "evaluation_ids": np.array(["v"])}
            for run in ["01", "02", "03", "04"]:
                shared = rng.normal(size=(120, 3))
                for sid in ["r1", "r2", "v"]:
                    arrays[sid + "_" + run] = shared + rng.normal(scale=.1, size=shared.shape)
                    arrays["valid_" + sid + "_" + run] = np.ones(120, bool)
            np.savez(cache / "denoised_movies.npz", **arrays)
            e = {"methods": ["GPA", "HA", "HA_rigid", "SRM_K1", "ProMises"], "conditions": ["denoised"],
                 "training_runs": ["01", "02"], "evaluation_runs": ["03", "04"], "bootstrap_draws": 20, "seed": 42}
            with patch("vtclip._denoised_experiments.verify_model_inputs"), patch("vtclip._denoised_experiments.method_transform", side_effect=lambda x, *a, **k: x):
                evaluate_movies(e, cache, models, output, ["v"], 2)
            metrics = pd.read_csv(output / "participant_metrics.csv", dtype={"scope": str})
            unseen = metrics.loc[metrics.phase.eq("unseen_movie") & metrics.scope.eq("pooled")]
            self.assertTrue(np.isfinite(unseen.functional).all())
            self.assertEqual(set(unseen.metric), {"ISC", "ISC_fisher_features", "BSC", "BSC_exclude_adjacent", "Frobenius"})
            coverage = pd.read_csv(output / "evaluation_coverage.csv", dtype={"run": str})
            self.assertTrue((coverage.loc[coverage.run.eq("02"), "eligible_frames"] == 0).all())

    def test_incomplete_participant_is_flagged_across_all_conditions(self):
        scores, plan = self.example()
        scores.loc[0, "value"] = np.nan
        summary, _, _, eligibility = summarize(scores, plan)
        self.assertTrue((summary.n_participants == 2).all())
        self.assertFalse(eligibility.balanced.all())

    def test_all_undefined_scores_have_explicit_empty_panel(self):
        scores, plan = self.example()
        scores["value"] = np.nan
        summary, delta, selections, eligibility = summarize(scores, plan)
        self.assertTrue(summary.mean_performance.isna().all())
        self.assertTrue((summary.n_participants == 0).all())
        self.assertTrue(delta.performance_difference.isna().all())
        self.assertTrue(selections.empty)
        self.assertIn("method", selections.columns)
        self.assertFalse(eligibility.balanced.all())

    def test_collection_audits_actual_cache_and_evaluation_tables(self):
        scores, plan = self.example()
        plan.update(reference_ids=["r"], plan_sha256="synthetic")
        plan["base_configuration"]["methods"] = ["GPA"]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            for selection in plan["selections"]:
                folder = source / selection["id"]
                folder.mkdir(parents=True)
                (folder / "selection.json").write_text(json.dumps(selection))
                (folder / "complete.json").write_text('{"status":"complete"}')
                for hemi in ["L", "R"]:
                    cache = folder / "cache/fraction-1" / hemi
                    result = folder / "evaluation" / hemi
                    cache.mkdir(parents=True)
                    result.mkdir(parents=True)
                    (cache / "manifest.json").write_text(json.dumps({"common_training_observations": selection["usable_frames"]}))
                    train = {"reference_ids": np.array(["r"]), "evaluation_ids": np.array(["a", "b", "c"])}
                    train.update({"X_" + sid: np.ones((selection["usable_frames"], 2)) for sid in plan["participants"]})
                    np.savez(cache / "denoised_training.npz", **train)
                    np.savez(cache / "normalization.npz", mean=np.zeros(2), sd=np.ones(2))
                    mask = np.zeros(500, bool)
                    mask[selection["calibration_indices"]] = True
                    np.save(cache / "common_training_valid.npy", mask)
                    rows = []
                    for participant in plan["validation_ids"]:
                        for metric in ["ISC", "BSC", "Frobenius"]:
                            for method in ["GPA", "ProMises", "anatomical"]:
                                rows.append({"participant_id": participant, "metric": metric, "phase": "unseen_movie", "scope": "pooled", "method": method, "value": .1})
                    pd.DataFrame(rows).to_csv(result / "absolute_method_scores.csv", index=False)
                    pd.DataFrame([{"phase": "unseen_movie", "scope": "pooled"}]).to_csv(result / "summary.csv", index=False)
                    pd.DataFrame([{"participant_id": "a", "run": "03", "movie": "held_out", "method": method,
                                   "phase": "unseen_movie", "eligible_frames": 100, "grid_frames": 110,
                                   "valid_BSC_queries": 2, "n_candidates": 2, "minimum_references": 1}
                                  for method in ["GPA", "ProMises"]]).to_csv(result / "evaluation_coverage.csv", index=False)
                    pd.DataFrame([{"participant_id": "a", "run": "03", "movie": "held_out", "phase": "unseen_movie", "joint_window_ids": "[0,1]"}]).to_csv(result / "shared_candidate_sets.csv", index=False)
            actual, qc, _, warnings = collect(source, plan)
            self.assertFalse(warnings)
            self.assertTrue(qc.duration_matched.all())
            self.assertTrue(qc.participants_matched.all())
            self.assertTrue(qc.frames_match_plan.all())
            self.assertTrue(qc.evaluation_candidates_matched.all())
            self.assertTrue((actual.gain_anatomical == 0).all())
            file = source / plan["selections"][-1]["id"] / "evaluation/L/shared_candidate_sets.csv"
            changed = pd.read_csv(file)
            changed["joint_window_ids"] = "[0]"
            changed.to_csv(file, index=False)
            _, qc, _, warnings = collect(source, plan)
            self.assertTrue(warnings)
            self.assertFalse(qc.evaluation_candidates_matched.all())

    def test_temporal_cv_extension_and_original_default(self):
        from vtclip._promises import blocked_selection
        rng = np.random.default_rng(1)
        reference = {f"r{i}": rng.normal(size=(20, 2)) for i in range(4)}
        blocks = np.repeat([0, 1], 10)
        p = {"cv_query_references": 1, "strength_grid": [0., .01], "max_iterations": 1, "tolerance": .001}
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "run", Path(temp) / "temporal"
            a.mkdir()
            b.mkdir()
            chosen_a = blocked_selection(reference, blocks, np.eye(2), p, a)
            chosen_b = blocked_selection(reference, blocks, np.eye(2), p, b, fold_names=["early", "late"])
            self.assertEqual(chosen_a, chosen_b)
            self.assertEqual(json.loads((a / "selection.json").read_text())["folds"], ["train01_score02", "train02_score01"])
            self.assertEqual(json.loads((b / "selection.json").read_text())["folds"], ["early", "late"])

    def test_standalone_report_with_synthetic_stage06_tables(self):
        scores, plan = self.example()
        plan.update(reference_ids=["r"], validation_ids=["a", "b", "c"], plan_sha256="synthetic")
        plan["base_configuration"]["methods"] = ["GPA"]
        # Synthetic report I/O, using only generated tables and mocked cache audit.
        qc = pd.DataFrame([{**{"selection_id": s["id"], "clip_count": s["clip_count"], "hemisphere": h},
                            "usable_seconds": s["usable_seconds"], "usable_frames": s["usable_frames"],
                            "participants": 4, "elapsed_span_seconds": s["elapsed_span_seconds"],
                            "unseen_eligible_frames_total": 100, "unseen_valid_BSC_queries_total": 10}
                           for s in plan["selections"] for h in ["L", "R"]])
        # Expand to both hemispheres, all metrics/methods so every figure is exercised.
        frames = []
        for hemi in ["L", "R"]:
            for metric in ["ISC", "BSC", "Frobenius"]:
                for method in ["GPA", "ProMises"]:
                    frames.append(scores.assign(hemisphere=hemi, metric=metric, method=method))
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "source", Path(temp) / "report"
            source.mkdir()
            (source / "plan.json").write_text(json.dumps(plan))
            with patch("vtclip._report_variety.collect", return_value=(pd.concat(frames), qc, pd.DataFrame(), [])):
                render(source, output)
            self.assertIn("not independent biological replicates", (output / "index.html").read_text())
            for name in ["01_where_clips_help", "02_performance_by_clip_count", "03_selection_sensitivity"]:
                self.assertTrue((output / f"{name}.svg").is_file())
            for name in ["results", "condition_differences", "duration_qc"]:
                self.assertTrue((output / f"{name}.csv").is_file())


if __name__ == "__main__":
    unittest.main()
