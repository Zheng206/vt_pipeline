"""Layout regression: a QC stage must not rearrange later report panels."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd
from vtclip import _report_pdf as report
from vtclip import _report_fractions as fractions
from vtclip import _movie_nuisance_visuals as qc


def fixture():
    methods = ["GPA", "ProMises", "SRM_K40"]
    summary, participants, queries, times = [], [], [], []
    for h in ["L", "R"]:
        for method in methods:
            for phase in ["training", "unseen_movie"]:
                for metric in ["ISC", "BSC", "Frobenius"]:
                    summary.append(dict(hemisphere=h, method=method, baseline="PCA_K40" if method == "SRM_K40" else "anatomical",
                        phase=phase, scope="pooled", metric=metric, mean_improvement=.01, ci_low=-.01, ci_high=.03, anat_mean=.3, functional_mean=.31))
                    for i in range(3):
                        participants.append(dict(hemisphere=h, method=method, phase=phase, scope="pooled", metric=metric,
                            participant_id=f"sub-{i:04}", anat=.3, functional=.31 + i * .01))
            for movie in ["content-movie_a.mp4", "content-movie_b.mp4"]:
                times.append(dict(hemisphere=h, method=method, phase="unseen_movie", movie=movie, grid_frames=78))
                for i in range(3):
                    for query in range(2):
                        queries.append(dict(hemisphere=h, method=method, phase="unseen_movie", variant="primary", participant_id=f"sub-{i:04}",
                            movie=movie, valid=True, n_candidates=2, correct_anat=query == 0, correct_functional=query == 0 or i == 1))
    return {"summary": pd.DataFrame(summary), "participant_metrics": pd.DataFrame(participants),
            "bsc_predictions": pd.DataFrame(queries), "evaluation_times": pd.DataFrame(times)}


class ReportLayoutTests(unittest.TestCase):
    def test_all_pdf_panels_keep_margins_under_inherited_automatic_layout(self):
        data, checked = fixture(), []
        original = report.finish
        def finish(fig, *args):
            self.assertIsNone(fig.get_layout_engine())
            axes = [ax for ax in fig.axes if ax.get_subplotspec() is not None]
            expected_top = fig.subplotpars.top
            original(fig, *args)
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            renderer = canvas.get_renderer()
            self.assertAlmostEqual(max(ax.get_position().y1 for ax in axes), expected_top)
            title, subtitle, footer = [text.get_window_extent(renderer) for text in fig.texts[-3:]]
            header_bottom = min([subtitle.y0] + [legend.get_window_extent(renderer).y0 for legend in fig.legends])
            self.assertGreater(title.y0, subtitle.y1)
            self.assertLess(max(ax.get_tightbbox(renderer).y1 for ax in axes), header_bottom)
            self.assertGreater(min(ax.get_tightbbox(renderer).y0 for ax in axes), footer.y1)
            checked.append(args[1])
        with tempfile.TemporaryDirectory() as tmp, matplotlib.rc_context({"figure.constrained_layout.use": True, "figure.autolayout": True}), \
             patch.multiple(report, METHODS=["GPA", "ProMises", "SRM_K40"], LABELS=["GPA", "ProMises", "SRM 40"],
                 GROUPS=[("Full vertex", ["GPA", "ProMises"]), ("SRM", ["SRM_K40"])], N_REF=4, N_VAL=3), \
             patch.object(report, "finish", side_effect=finish):
            font = matplotlib.rcParams["font.size"]
            stems, _ = report.make_figures(data, Path(tmp))
            self.assertTrue(matplotlib.rcParams["figure.constrained_layout.use"])
            self.assertTrue(matplotlib.rcParams["figure.autolayout"])
            self.assertEqual(matplotlib.rcParams["font.size"], font)
            self.assertEqual(len(stems), 6)
            self.assertEqual(len(checked), 6)

    def test_fraction_comparison_uses_manual_layout_and_restores_caller_settings(self):
        gains = pd.concat([fixture()["summary"].assign(fraction=f) for f in [.25, .5, 1]], ignore_index=True)
        original = plt.close
        def close(fig):
            self.assertIsNone(fig.get_layout_engine())
            fig.canvas.draw()
            self.assertAlmostEqual(max(ax.get_position().y1 for ax in fig.axes), .8)
            original(fig)
        with tempfile.TemporaryDirectory() as tmp, matplotlib.rc_context({"figure.constrained_layout.use": True, "figure.autolayout": True}), patch.object(plt, "close", side_effect=close):
            fractions.figure(gains, Path(tmp) / "fractions.png", 3, 4)
            self.assertTrue(matplotlib.rcParams["figure.constrained_layout.use"])

    def test_qc_render_does_not_leak_layout_into_later_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = pd.DataFrame({"feature_id": ["L_1"]})
            e = {"features": features, "feature_contract": {"kind": "vt_vertices"}, "qc": {"clip_fits": []}, "valid": np.array([True])}
            def carpet(*args):
                self.assertTrue(matplotlib.rcParams["figure.constrained_layout.use"])
                return {}
            with matplotlib.rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}), \
                 patch.object(qc, "load_config", return_value={}), patch.object(qc, "load_example", return_value=e), \
                 patch.object(qc, "select_examples", return_value=features), patch.object(qc, "summary_tables", return_value=(features, features, features)), \
                 patch.object(qc, "report_summary", return_value={}), patch.object(qc, "figure_carpet", side_effect=carpet), \
                 patch.object(qc, "figure_examples", return_value={}), patch.object(qc, "write_report"):
                qc.main(["--run-dir", str(root / "cohort/nuisance/sub-0001/ses-01/run-01"), "--config", str(root / "unused.json"), "--output-dir", str(root / "report")])
                self.assertFalse(matplotlib.rcParams["figure.constrained_layout.use"])
                self.assertFalse(matplotlib.rcParams["figure.autolayout"])


if __name__ == "__main__":
    unittest.main()
