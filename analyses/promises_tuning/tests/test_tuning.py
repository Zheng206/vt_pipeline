"""Small synthetic arrays only; never read real experiment responses/results."""
import hashlib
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
from vtclip._promises import fit_template, fit_query, polar_update, COMMIT
from vtclip._vt_features import identity_hash
from vtclip._cortical_geometry import HEMIS
from vtclip._vt_comparison import evaluate_movies
from vtclip import promises_tuning as tuning


def footprint(root):
    return {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in root.rglob("*") if p.is_file()}


def fixture(root):
    rng = np.random.default_rng(392)
    run = root / "source"
    refs, ids = ["r1", "r2", "r3", "r4"], ["v1", "v2"]
    cache = run / "cache/fraction-1/L"
    models = run / "promises/models/fraction-1/L/denoised"
    folder = run / "promises/movie/fraction-1/validation_test"
    for path in [cache, models / "promises_fit", models / "srm", folder]:
        path.mkdir(parents=True)
    def write(path, value):
        path.write_text(json.dumps(value))
    pd.DataFrame({"participant_id": refs + ids + ["final"], "session_id": ["ses-01"] * 7,
                  "split_role": ["reference"] * 4 + ["validation"] * 2 + ["final_test"]}).to_csv(run / "cache/analysis_split.csv", index=False)
    e = {"conditions": ["denoised"], "methods": ["ProMises"], "training_runs": ["01", "02"],
         "evaluation_runs": ["03", "04"], "movie_session": "ses-01", "participant_scope": "reference_validation_only",
         "cache_dir": str(cache.parents[1]), "output_dir": str(run / "promises"), "bootstrap_draws": 100, "seed": 42,
         "promises": {"scaling": False, "reflection": True, "upstream_commit": COMMIT, "geometry_subject": "external",
                      "distance_scale_mm": 5., "max_iterations": 2, "tolerance": .001}}
    write(folder / "vt_manifest.json", {"configuration": e, "status": "complete", "participant_split": "validation",
        "calibration_fraction": 1., "evaluation_ids": ids})
    features = pd.DataFrame({"feature_id": [f"f{i}" for i in range(6)], "structure": [HEMIS[0]] * 6, "vertex": np.arange(6)})
    features.to_csv(cache / "features.csv", index=False)
    identity = identity_hash(features)
    write(cache / "manifest.json", {"status": "complete", "calibration_fraction": 1., "identity_sha256": identity, "built_at": "synthetic"})
    specs = [("01", "cal_a", 30), ("01", "cal_b", 30), ("02", "cal_c", 30), ("02", "cal_d", 30),
             ("03", "held_a", 117), ("04", "held_b", 117)]
    segments = pd.DataFrame([{"run": run_id, "video": name, "sampled_TRs": n,
                             "video_n": 1 + sum(r == run_id for r, _, _ in specs[:i])}
                            for i, (run_id, name, n) in enumerate(specs)])
    segments.to_csv(cache / "segments.csv", index=False)
    common = np.ones(120, bool)
    common[[7, 88]] = False
    np.save(cache / "common_training_valid.npy", common)
    raw = {}
    for run_id in ["01", "02", "03", "04"]:
        n = int(segments.loc[segments.run.eq(run_id), "sampled_TRs"].sum())
        shared = rng.normal(size=(n, 6))
        for sid in refs + ids:
            raw[sid, run_id] = shared + rng.normal(scale=.12, size=shared.shape)
    training = {"reference_ids": np.array(refs), "evaluation_ids": np.array(ids), "X_final": np.ones((1, 1))}
    movies = {"reference_ids": np.array(refs), "evaluation_ids": np.array(ids), "final_03": np.ones((1, 1))}
    for sid in refs + ids:
        cal = np.concatenate([raw[sid, r] for r in ["01", "02"]])[common]
        mean, sd = cal.mean(axis=0), cal.std(axis=0)
        training["X_" + sid] = (cal - mean) / sd
        for run_id in ["01", "02", "03", "04"]:
            movies[sid + "_" + run_id] = (raw[sid, run_id] - mean) / sd
            movies["valid_" + sid + "_" + run_id] = np.ones(len(raw[sid, run_id]), bool)
    np.savez(cache / "denoised_training.npz", **training)
    np.savez(cache / "denoised_movies.npz", **movies)
    prior = np.exp(-np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]) / 5.)
    np.save(models / "promises_fit/spatial_prior.npy", prior)
    write(models / "promises_fit/prior.json", {"identity_sha256": identity, "length_scale_mm": 5.})
    template, rr, trace = fit_template([training["X_" + sid] for sid in refs], prior, .001, 2, .001)
    maps = dict(zip(refs, rr))
    maps.update({sid: fit_query(training["X_" + sid], template, prior, .001) for sid in ids})
    model = {"common_response": template}
    for sid, r in maps.items():
        model.update({"P_" + sid: r, "mu_in_" + sid: np.zeros(6), "mu_out_" + sid: np.zeros(6)})
    np.savez(models / "ProMises.npz", **model)
    write(models / "ProMises_manifest.json", {"status": "complete", "cache_built_at": "synthetic", "feature_identity_sha256": identity,
        "reference_ids": refs, "validation_ids": ids, "final_test_loaded": False, "scaling": False, "reflection": True,
        "selected_strength": .001, "template_changes": trace, "converged": trace[-1] <= .001, "upstream_commit": COMMIT})
    write(models / "manifest.json", {})
    write(models / "srm/manifest.json", {})
    evaluate_movies(e, cache, models.parent, folder / "L", ids, 3, phases=[("unseen_movie", ["03", "04"])])
    c = json.loads((PIPELINE / "analyses/promises_tuning/config/cohort80_qc_v1.json").read_text())
    c.update(source_run=str(run), validation_tag="validation_test", expected_references=4, expected_validation=2,
             expected_final_test=1, expected_calibration_clips=4, hemispheres=["L"], strength_grid=[0., .001, .01], cv_query_references=1,
             max_iterations=100, tolerance=.001, relative_tolerance=.001)
    return run, c


class NumericTests(unittest.TestCase):
    def test_diagnostics_preserve_legacy_fits_and_objective_decreases(self):
        rng = np.random.default_rng(3)
        data = [rng.normal(size=(30, 7)) for _ in range(3)]
        prior = np.exp(-np.abs(np.arange(7)[:, None] - np.arange(7)[None, :]) / 5.)
        a, ra, ta = fit_template(data, prior, .01, 8, 0)
        details = []
        b, rb, tb = fit_template(data, prior, .01, 8, 0, diagnostics=details)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ta, tb)
        for x, y in zip(ra, rb):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(x.T @ x, np.eye(7), atol=1e-12)
        self.assertTrue(all(d["objective_change"] <= 1e-12 for d in details))
        self.assertTrue(all(d["prior_to_data_ratio_mean"] > 0 for d in details))
        # The recorded objective equals its direct constrained expression.
        from vtclip._promises import normalized_inputs
        direct = .5 * sum(np.linalg.norm(x @ r - b) ** 2 for x, r in zip(normalized_inputs(data), rb))
        direct -= .01 * sum(np.sum(prior * r) for r in rb)
        self.assertAlmostEqual(direct, details[-1]["objective"], places=12)

    def test_iteration_limit_is_distinct_from_convergence_and_reproducible(self):
        rng = np.random.default_rng(7)
        data = [rng.normal(size=(35, 6)) for _ in range(3)]
        short, long, repeat = [], [], []
        fit_template(data, np.eye(6), .03, 1, .001, diagnostics=short, relative_tolerance=.001)
        a, _, _ = fit_template(data, np.eye(6), .03, 400, .001, diagnostics=long, relative_tolerance=.001)
        b, _, _ = fit_template(data, np.eye(6), .03, 400, .001, diagnostics=repeat, relative_tolerance=.001)
        self.assertFalse(short[-1]["converged"])
        self.assertTrue(long[-1]["converged"])
        self.assertGreater(len(long), 1)
        strip_timing = lambda rows: [{k: v for k, v in row.items() if k not in {"elapsed_seconds", "iteration_seconds"}} for row in rows]
        self.assertEqual(strip_timing(long), strip_timing(repeat))
        np.testing.assert_array_equal(a, b)

    def test_prior_convention_and_svd_fallback(self):
        rng = np.random.default_rng(8)
        x, m, prior = rng.normal(size=(25, 5)), rng.normal(size=(25, 5)), rng.normal(size=(5, 5))
        cross = x.T @ m + .001 * prior
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        stats = {}
        _, r = polar_update(x, prior, .001, m, diagnostics=stats)
        np.testing.assert_allclose(r, u @ vt, atol=1e-12)
        self.assertAlmostEqual(stats["prior_to_data_ratio"], .001 * np.linalg.norm(prior) / np.linalg.norm(x.T @ m))
        with patch("numpy.linalg.svd", side_effect=np.linalg.LinAlgError("synthetic")):
            _, fallback = polar_update(x, prior, .001, m, diagnostics=stats)
        np.testing.assert_allclose(fallback, r, atol=1e-12)
        self.assertEqual(stats["svd_fallback"], 1)

    def test_clip_clock_and_selection_require_convergence(self):
        segments = pd.DataFrame({"run": ["01", "01", "02", "02", "03"], "video_n": [1, 2, 1, 2, 1],
                                 "video": ["a", "b", "c", "d", "held"], "sampled_TRs": [4] * 5})
        common = np.ones(16, bool); common[[1, 9]] = False
        folds = tuning.clip_folds(segments, common, 4)
        self.assertEqual([f[0] for f in folds], ["a", "b", "c", "d"])
        self.assertTrue(all(not np.any(train & check) and np.all(train | check) for _, train, check in folds))
        scores = pd.DataFrame({"strength": [0., 0., .001, .001], "fold": ["a", "b"] * 2,
                               "agreement": [.4] * 4, "converged": [True] * 4})
        selected, _, _ = tuning.select_strength(scores)
        self.assertEqual(selected, 0.)
        scores.loc[0, "converged"] = False
        self.assertIsNone(tuning.select_strength(scores)[0])

    def test_rank_deficient_vertex_space_keeps_orthogonal_maps_and_objective(self):
        rng = np.random.default_rng(29)
        data = [rng.normal(size=(6, 10)) for _ in range(3)]
        for strength in [0., .001]:
            details = []
            _, maps, _ = fit_template(data, np.eye(10), strength, 12, 0., diagnostics=details)
            self.assertTrue(all(d["objective_change"] <= 1e-10 for d in details))
            for r in maps:
                np.testing.assert_allclose(r.T @ r, np.eye(10), atol=1e-12)


class WorkflowTests(unittest.TestCase):
    def test_tuning_and_evaluation_are_isolated_reproducible_and_compact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run, c = fixture(root)
            original = footprint(run)
            output = root / "experiment"
            with self.assertRaisesRegex(ValueError, "outside the historical"):
                tuning.tune(c, run)
            original_load, original_read = np.load, pd.read_csv
            def calibration_only_load(path, *args, **kwargs):
                if Path(path).name == "denoised_movies.npz":
                    raise AssertionError("Held-out movie archive entered tuning")
                return original_load(path, *args, **kwargs)
            def calibration_only_csv(path, *args, **kwargs):
                if Path(path).name in {"participant_metrics.csv", "isc_feature_clips.csv.gz", "bsc_predictions.csv.gz"}:
                    raise AssertionError("Held-out outcome entered tuning")
                return original_read(path, *args, **kwargs)
            original_get = np.lib.npyio.NpzFile.__getitem__
            reads = []
            def no_final(archive, key):
                self.assertNotIn("final", key)
                reads.append(key)
                return original_get(archive, key)
            with patch("numpy.load", side_effect=calibration_only_load), patch("pandas.read_csv", side_effect=calibration_only_csv), \
                 patch.object(np.lib.npyio.NpzFile, "__getitem__", no_final):
                m = tuning.tune(c, output)
            self.assertEqual(m["status"], "ready_for_evaluation")
            self.assertFalse(m["heldout_responses_or_outcomes_used_for_selection"])
            cv = pd.read_csv(output / "cv_scores.csv")
            self.assertEqual(set(cv.participant_id), {"r4"})
            self.assertEqual(set(cv.fold), {"cal_a", "cal_b", "cal_c", "cal_d"})
            self.assertTrue(cv.converged.all())
            self.assertEqual(original, footprint(run))
            with patch.object(np.lib.npyio.NpzFile, "__getitem__", no_final):
                tuning.evaluate(c, output)
            paired = pd.read_csv(output / "paired_performance.csv")
            self.assertEqual(len(paired), 6)
            self.assertEqual(set(paired.participant_id), {"v1", "v2"})
            self.assertTrue(pd.read_csv(output / "evaluation_qc.csv").support_identical.all())
            self.assertEqual(original, footprint(run))
            self.assertEqual({p.name for p in output.iterdir()}, set(tuning.FILES + tuning.EVALUATION_FILES))
            self.assertNotIn(".npz", " ".join(p.name for p in output.rglob("*")))
            self.assertIn("<svg", (output / "report.html").read_text())
            before = (output / "paired_performance.csv").read_bytes()
            tuning.evaluate(c, output)
            self.assertEqual(before, (output / "paired_performance.csv").read_bytes())
            # Configuration changes cannot cause automatic retuning on outcomes.
            with self.assertRaisesRegex(ValueError, "matching calibration"):
                tuning.evaluate({**c, "max_iterations": 200}, output)
            # A wrong replay is caught before reading unseen arrays.
            saved_final = tuning.final_fit
            def wrong_replay(*args, **kwargs):
                maps, summary, trace = saved_final(*args, **kwargs)
                summary["template_digest"] = "wrong"
                return maps, summary, trace
            with patch.object(tuning, "final_fit", side_effect=wrong_replay), patch.object(tuning, "fixed_support", side_effect=AssertionError("Too late")):
                with self.assertRaisesRegex(ValueError, "replay differed"):
                    tuning.evaluate(c, output)

    def test_support_imbalance_and_wrong_roles_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, c = fixture(Path(tmp).resolve())
            bad = {**c, "validation_tag": "final_test"}
            with self.assertRaisesRegex(ValueError, "validation_"):
                tuning.scope(bad)
            original = pd.read_csv(run / "promises/movie/fraction-1/validation_test/L/participant_metrics.csv", dtype={"scope": str})
            updated = original.copy()
            updated.loc[updated.metric.eq("BSC"), "anat"] += .1
            with self.assertRaisesRegex(ValueError, "baseline changed"):
                tuning.paired_results(original, updated, "L")
            s = tuning.scope(c)
            source = tuning.calibration_source(s, "L", c)
            candidates, features, minimum = tuning.fixed_support(s, source, "L")
            first = next(iter(features))
            bad_features = {k: v.copy() for k, v in features.items()}
            bad_features[first][0] = not bad_features[first][0]
            with self.assertRaisesRegex(ValueError, "ISC feature eligibility differs"):
                evaluate_movies(s["e"], source["cache"], source["models"].parent, Path(tmp) / "bad_features", s["ids"], minimum,
                    fixed_features=bad_features, phases=[("unseen_movie", ["03", "04"])])
            key = next(iter(candidates))
            bad_candidates = {**candidates, key: np.ones(len(candidates[key]) + 1, bool)}
            with self.assertRaisesRegex(ValueError, "BSC candidates"):
                evaluate_movies(s["e"], source["cache"], source["models"].parent, Path(tmp) / "bad_candidates", s["ids"], minimum,
                    fixed_candidates=bad_candidates, phases=[("unseen_movie", ["03", "04"])])

    def test_unconverged_tuning_saves_diagnostics_and_blocks_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, c = fixture(root)
            c.update(max_iterations=1, tolerance=1e-12, relative_tolerance=1e-12)
            output = root / "unconverged"
            with self.assertRaisesRegex(ValueError, "Tuning did not converge"):
                tuning.tune(c, output)
            m = tuning.read_json(output / "tuning.json")
            self.assertEqual(m["status"], "blocked_nonconvergence")
            self.assertTrue((output / "report.html").is_file())
            self.assertFalse((output / "evaluation.json").exists())
            with self.assertRaisesRegex(ValueError, "completed, matching"):
                tuning.evaluate(c, output)


if __name__ == "__main__":
    unittest.main()
