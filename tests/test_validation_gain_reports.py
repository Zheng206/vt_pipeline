"""Report-only synthetic checks: no scientific fitting or metric evaluation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from vtclip import _report_validation_gains as report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def footprint(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and p.name != "report_gains.html"}


def srm_fixture(root):
    write(root / "workflow.json", {"configuration": {"dimensions": [10, 20], "iterations": 50, "seed": 42}, "validation_ids": ["a", "b"]})
    write(root / "selection.json", {"selected_K": 20, "selection_iteration": 50,
        "candidates": [{"K": 10, "selection_eligible": False}, {"K": 20, "selection_eligible": True}]})
    write(root / "frozen_srm_configuration.json", {"selected_K": 20})
    rows, qc = [], []
    for k in [10, 20]:
        for hemi in ["L", "R"]:
            qc.append({"K": k, "hemisphere": hemi, "converged": k == 20})
            for sid in ["a", "b"]:
                for metric in ["BSC", "Frobenius"]:
                    fa = ((.4 if k == 10 else .25) + (.1 if hemi == "R" else 0) + (.02 if sid == "b" else 0)) if metric == "BSC" else .65
                    anatomy, pca = (.2, .35) if metric == "BSC" else (.4, .6)
                    rows.append({"K": k, "hemisphere": hemi, "participant_id": sid, "metric": metric,
                        "SRM": fa, "PCA": pca, "anatomical": anatomy, "gain_over_anatomical": fa-anatomy,
                        "gain_over_PCA": fa-pca, "iteration": 50})
    pd.DataFrame(rows).to_csv(root / "participant_metrics.csv", index=False)
    pd.DataFrame(qc).to_csv(root / "fit_qc.csv", index=False)
    (root / "report.html").write_text('<html><body><h1>Original diagnostics</h1><p>Full tables here.</p></body></html>')


def promises_fixture(root):
    folder = root / "validation_tuning"; folder.mkdir(parents=True)
    config = {"strength_grid": [0., .001]}
    write(root / "workflow.json", {"validation_ids": ["a", "b"]})
    choices = [{"hemisphere": h, "scaling": s, "selected_strength": 0. if h == "L" and not s else .001}
               for h in ["L", "R"] for s in [False, True]]
    write(folder / "selections.json", {"configuration": config, "selections": choices})
    summary, rows = [], []
    for s in [False, True]:
        for h in ["L", "R"]:
            for k in config["strength_grid"]:
                eligible = not (s is False and h == "R" and k == 0.)
                summary.append({"hemisphere": h, "scaling": s, "strength": k,
                                "selection_eligible": eligible, "converged": eligible})
                if not eligible: continue
                for sid in ["a", "b"]:
                    for metric in ["BSC", "Frobenius"]:
                        anatomy = .2
                        fa = .3 + 10*k + (.01 if s else 0) + (.02 if h == "R" else 0)
                        rows.append({"hemisphere": h, "scaling": s, "strength": k, "participant_id": sid,
                            "metric": metric, "anatomical": anatomy, "original": .25, "updated": fa, "updated_gain": fa-anatomy})
    pd.DataFrame(rows).to_csv(folder / "participant_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)
    # Implicit body and nested SVG style reproduce the legacy ProMises format.
    (root / "report.html").write_text('<html><style>body{color:black}</style><h1>Original convergence</h1>'
        '<svg><style>path{fill:none}</style></svg><p>End of full tables.</p></html>')


class GainReportTests(unittest.TestCase):
    def test_report_only_CLIs_call_the_read_only_renderer(self):
        pipeline = Path(__file__).resolve().parents[1]
        for relative, method, fixture, args in [
            ("analyses/srm_tuning/scripts/run.py", "srm", srm_fixture, ["--report-only"]),
            ("analyses/promises_tuning/scripts/sensitivity.py", "promises", promises_fixture, ["report"])]:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); fixture(root)
                spec = importlib.util.spec_from_file_location("gain_report_cli", pipeline / relative)
                cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
                with patch.object(report, "render", return_value=root / "report_gains.html") as render:
                    self.assertEqual(cli.main(args + ["--output-dir", str(root)]), 0)
                self.assertEqual(render.call_args.args, (root.resolve(), method))

    def test_pooling_pairs_participants_before_averaging(self):
        data = pd.DataFrame({"participant_id": ["a", "b", "a"], "hemisphere": ["L", "L", "R"],
                             "metric": ["BSC"] * 3, "gain": [.1, .3, .5]})
        value, n = report.gain(data, "BSC", "gain", "Pooled")
        self.assertAlmostEqual(value, .3); self.assertEqual(n, 1)
        self.assertEqual(report.gain(data, "BSC", "gain", "L"), (.2, 2))

    def test_SRM_uses_saved_selection_baselines_and_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); srm_fixture(root)
            points, frozen, *_ = report.srm_data(root)
            self.assertTrue(all(p["parameter"] == 20 for p in points if p["selected"]))
            self.assertTrue(all(not p["eligible"] for p in points if p["parameter"] == 10))
            pooled = next(r for r in frozen if r["VT"] == "Pooled")
            self.assertAlmostEqual(pooled["BSC Δ anatomy (pp)"], 11.)
            self.assertAlmostEqual(pooled["BSC Δ PCA-K (pp)"], -4.)
            self.assertAlmostEqual(pooled["Frobenius Δ anatomy"], .25)
            self.assertAlmostEqual(pooled["Frobenius Δ PCA-K"], .05)

    def test_ProMises_never_invents_a_pooled_selected_kappa(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); promises_fixture(root)
            points, frozen, *_ = report.promises_data(root)
            self.assertFalse(any(p["selected"] for p in points if p["series"] == "scaling=False" and p["hemisphere"] == "Pooled"))
            self.assertTrue(any(p["selected"] for p in points if p["series"] == "scaling=True" and p["hemisphere"] == "Pooled"))
            missing = [p for p in points if p["series"] == "scaling=False" and p["hemisphere"] == "R" and p["parameter"] == 0.]
            self.assertTrue(all(np.isnan(p["value"]) and p["n"] == 0 for p in missing))
            pooled = next(r for r in frozen if r["Settings"] == "scaling=False" and r["VT"] == "Pooled")
            self.assertAlmostEqual(pooled["BSC Δ anatomy (pp)"], 11.5)

    def test_render_only_writes_new_html_and_collapses_original_diagnostics(self):
        for method, fixture in [("srm", srm_fixture), ("promises", promises_fixture)]:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); fixture(root); before = footprint(root)
                with patch.object(np, "load", side_effect=AssertionError("Imaging/model array accessed")):
                    path = report.render(root, method)
                self.assertEqual(path.name, "report_gains.html")
                self.assertEqual(before, footprint(root))
                document = path.read_text()
                main, appendix = document.split('<details class="appendix">', 1)
                self.assertEqual(main.count('<figure>'), 2)
                self.assertEqual(main.count('<table '), 1)
                self.assertNotIn('Original diagnostics', main)
                self.assertIn('Original', appendix)
                self.assertIn('Full tables here.' if method == "srm" else 'End of full tables.', appendix)
                self.assertNotIn('<details class="appendix" open', document)
                self.assertIn('percentage points', main)

    def test_saved_configuration_mismatch_and_nonvalidation_records_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); srm_fixture(root)
            write(root / "frozen_srm_configuration.json", {"selected_K": 10})
            with self.assertRaises(ValueError): report.srm_data(root)
            write(root / "frozen_srm_configuration.json", {"selected_K": 20})
            data = pd.read_csv(root / "participant_metrics.csv"); data.loc[0, "participant_id"] = "final_test"
            data.to_csv(root / "participant_metrics.csv", index=False)
            with self.assertRaises(ValueError): report.srm_data(root)

    def test_no_selection_or_scores_stays_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); srm_fixture(root)
            (root / "frozen_srm_configuration.json").unlink()
            write(root / "selection.json", {"selected_K": None, "candidates": [{"K": k, "selection_eligible": False} for k in [10, 20]]})
            (root / "participant_metrics.csv").write_text("\n")
            points, _, _, _, _, note = report.srm_data(root)
            self.assertTrue(all(not p["selected"] and not np.isfinite(p["value"]) for p in points))
            self.assertIn('No eligible K', note)
            self.assertTrue(report.render(root, "srm").is_file())


if __name__ == "__main__": unittest.main()
