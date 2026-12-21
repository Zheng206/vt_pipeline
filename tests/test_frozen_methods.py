"""Synthetic focused tests for the user to run. No real inputs are read.

These numerical tests were written but deliberately NOT executed during packaging.
"""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from vtclip.runtime import ROOT, bundle_directory
from vtclip._movie_nuisance import (
    load_config,
    construct_design,
    regress_partition,
    export_intervals,
    sample_movie_arrays,
)
from vtclip._movie_clip_nuisance import plan_clips, fit_clips
from vtclip._vt_comparison import reference_target, joint_candidates
from vtclip._movie_isc_bsc import paired_bsc


def config():
    with bundle_directory():
        return load_config(ROOT / "config/nuisance.json")


def confounds(n):
    rng = np.random.default_rng(531)
    x = pd.DataFrame(
        {
            key: rng.normal(size=n)
            for key in [
                "trans_x",
                "trans_y",
                "trans_z",
                "rot_x",
                "rot_y",
                "rot_z",
                "csf",
                "white_matter",
            ]
        }
    )
    x["framewise_displacement"] = 0.05
    x.loc[0, "framewise_displacement"] = np.nan
    return x


class FrozenMethodsTests(unittest.TestCase):
    def test_clip_response_and_motion_isolation(self):
        n = 400
        c = config()
        cf = confounds(n)
        frames = pd.DataFrame({"movie_id": ["a"] * 200 + ["b"] * 200})
        y = np.random.default_rng(42).normal(size=(n, 2))
        features = pd.DataFrame({"feature_id": ["left", "right"]})
        with tempfile.TemporaryDirectory() as temp:
            first = fit_clips(y, cf, None, 0.46, c, frames, Path(temp) / "a", features)
            cf.loc[200:, "trans_x"] += 1000000
            y[200:] += 1000000
            second = fit_clips(y, cf, None, 0.46, c, frames, Path(temp) / "b", features)
            np.testing.assert_array_equal(first[0][:200], second[0][:200])
            self.assertTrue(np.isnan(first[0][200]).all())

    def test_boundary_derivatives_and_censor_neighbors(self):
        c = config()
        c["censor"]["after"] = 2
        cf = confounds(400)
        cf.loc[199, "framewise_displacement"] = 1
        cf.loc[199, "trans_x"] = 1000000
        f = pd.DataFrame({"movie_id": ["a"] * 200 + ["b"] * 200})
        p = plan_clips(cf, None, 0.46, c, f)[1]
        self.assertEqual(p["design"].trans_x_derivative1.iloc[0], 0)
        self.assertEqual(
            p["design"].trans_x_derivative1.iloc[1],
            cf.trans_x.iloc[201] - cf.trans_x.iloc[200],
        )
        self.assertFalse(p["valid"][0])
        self.assertFalse(p["valid"][1])

    def test_short_clip_zero_dct_no_model_fallback(self):
        c = config()
        cf = confounds(200)
        f = pd.DataFrame({"movie_id": ["short"] * 20 + ["long"] * 180})
        plans = plan_clips(cf, None, 0.46, c, f)
        self.assertFalse(plans[0]["qc"]["usable"])
        self.assertTrue(plans[0]["qc"]["reason"])
        self.assertEqual(plans[0]["qc"]["dct_nonconstant_terms"], 0)
        cf.loc[20:, "trans_x"] = 1
        plans = plan_clips(cf, None, 0.46, c, f)
        self.assertFalse(plans[1]["qc"]["usable"])
        self.assertIn("no simplification", plans[1]["qc"]["reason"])

    def test_fraction_exports_select_shared_residuals_without_fitting(self):
        c = config()
        parts = [dict(partition="run", role="calibration", start=0, stop=400)]
        selections = export_intervals(parts, 400, c)
        self.assertEqual([p["stop"] for p in selections], [100, 200, 400])
        y = np.random.default_rng(1).normal(size=(400, 2))
        cf = confounds(400)
        d, valid, _, _ = construct_design(cf, None, dict(start=0, stop=400), 0.46, c)
        clean, _, _ = regress_partition(y, d, valid, c)
        # Construct array exports on the unchanged clock; verify sampler budget
        # and validity, including the NaN at the derivative boundary.
        for selected in selections:
            keep = valid & (np.arange(400) < selected["stop"])
            exported = np.full(clean.shape, np.nan)
            exported[keep] = clean[keep]
            arrays = dict(
                responses=exported,
                calibration_fraction=np.array(selected["calibration_fraction"]),
                role=np.where(np.arange(400) < selected["stop"], "calibration", ""),
                movie_id=np.array(["movie"] * 400),
                movie_relative_time_s=np.arange(400) * 0.46,
                valid_time=keep,
                partition=np.where(np.arange(400) < selected["stop"], "run", ""),
                acquisition_index=np.arange(400),
                alignment_fit_time=keep,
            )
            with patch(
                "numpy.linalg.lstsq", side_effect=AssertionError("Fraction refit")
            ):
                sampled, mask = sample_movie_arrays(
                    arrays,
                    "movie",
                    np.arange(400) * 0.46,
                    "calibration",
                    selected["calibration_fraction"],
                    manifest={
                        "status": "complete",
                        "schema_version": 2,
                        "nuisance_fit_scope": "clip",
                    },
                    path=Path("run/interval/cleaned.npz"),
                    for_alignment_fit=True,
                )
            np.testing.assert_array_equal(mask, keep)
            np.testing.assert_array_equal(sampled[keep], clean[keep])

    def test_joint_retrieval_candidates_and_chance(self):
        rng = np.random.default_rng(4)
        a = rng.normal(size=(39 * 4, 8))
        b = a + rng.normal(scale=0.1, size=a.shape)
        values = {"one": [a, a, b, b], "two": [a, a, b.copy(), b.copy()]}
        values["two"][2][40] = np.nan
        common = joint_candidates(
            values, {name: np.ones(8, bool) for name in values}, 39
        )
        ids = []
        for value in values.values():
            rows, _ = paired_bsc(
                *value, 39, features=np.ones(8, bool), window_mask=common
            )
            primary = [r for r in rows if r["variant"] == "primary"]
            ids.append([(r["candidate_ids"], r["valid"]) for r in primary])
            for row in primary:
                if row["valid"]:
                    self.assertAlmostEqual(row["chance"], 1 / row["n_candidates"])
        self.assertEqual(ids[0], ids[1])

    def test_frozen_reference_target_and_final_test_gate(self):
        from vtclip._vt_movie import evaluate

        arrays = [np.ones((20, 3)) * i for i in range(20)]
        source = np.ones((20, 20), bool)
        target = reference_target(arrays, source, 16)
        np.testing.assert_allclose(target, 9.5)
        with self.assertRaisesRegex(ValueError, "Final-test participants"):
            evaluate(
                {"participant_scope": "reference_validation_only"},
                Path("missing"),
                Path("missing"),
                Path("missing"),
                1.0,
                "final_test",
                16,
            )


if __name__ == "__main__":
    unittest.main()
