"""Read completed paired VT evaluation tables; write a new static report."""
from pathlib import Path
import argparse
import html
import json
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ._aim1_update_utils import write_json

METHODS = [
    "anatomical",
    "GPA",
    "HA",
    "HA_rigid",
    "SRM_K10",
    "SRM_K20",
    "SRM_K40",
    "SRM_K80",
    "SRM_K120",
    "ProMises",
]
METRICS = ["BSC", "Frobenius", "ISC"]
LABELS = {
    "BSC": "Retrieval accuracy",
    "Frobenius": "Matrix agreement",
    "ISC": "Diagnostic ISC",
}


@matplotlib.rc_context(rc={"figure.autolayout": False, "figure.constrained_layout.use": False, "axes.titlelocation": "center"})
def render(source, output):
    if output.exists():
        import shutil

        shutil.rmtree(output)
    root = json.loads((source / "vt_manifest.json").read_text())
    e = root["configuration"]
    global METHODS
    METHODS = ["anatomical"] + [m for m in e["methods"] if m != "ProMises"] + ["ProMises"]
    absolute = []
    paired = []
    coverage = []
    sources = {}
    fits = {}
    for code in ["L", "R"]:
        path = source / code
        for name, bag in [
            ("absolute_method_scores.csv", absolute),
            ("promises_vs_methods.csv", paired),
            ("evaluation_coverage.csv", coverage),
        ]:
            data = pd.read_csv(path / name)
            data["hemisphere"] = code
            bag.append(data)
            sources[str(path / name)] = "read"
        budget = "fraction-" + format(root["calibration_fraction"], "g")
        fits[code] = json.loads(
            (
                Path(e["output_dir"])
                / "models"
                / budget
                / code
                / "denoised/ProMises_manifest.json"
            ).read_text()
        )
    absolute = pd.concat(absolute, ignore_index=True)
    paired = pd.concat(paired, ignore_index=True)
    coverage = pd.concat(coverage, ignore_index=True)
    selected = absolute.loc[
        absolute.phase.eq("unseen_movie")
        & absolute.scope.eq("pooled")
        & absolute.metric.isin(METRICS)
    ]
    rows = []
    for (hemi, metric, method), data in selected.groupby(
        ["hemisphere", "metric", "method"], sort=False
    ):
        values = data.sort_values("participant_id").value.to_numpy()
        values = values[np.isfinite(values)]
        ci = [np.nan, np.nan]
        if len(values):
            indices = np.random.default_rng(e["seed"]).integers(
                0, len(values), size=(e["bootstrap_draws"], len(values))
            )
            ci = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        rows.append(
            {
                "hemisphere": hemi,
                "metric": metric,
                "method": method,
                "n_participants": len(data),
                "n_valid": len(values),
                "mean": values.mean() if len(values) else np.nan,
                "ci_low": ci[0],
                "ci_high": ci[1],
            }
        )
    table = pd.DataFrame(rows)
    primary = paired.loc[
        paired.phase.eq("unseen_movie")
        & paired.scope.eq("pooled")
        & paired.metric.isin(METRICS)
    ]
    cov = coverage.loc[
        coverage.phase.eq("unseen_movie") & coverage.method.eq("ProMises")
    ]
    coverage_summary = (
        cov.groupby("hemisphere")
        .agg(
            participants=("participant_id", "nunique"),
            participant_movie_pairs=("movie", "size"),
            usable_frames=("eligible_frames", "sum"),
            possible_frames=("grid_frames", "sum"),
            retrieval_queries=("valid_BSC_queries", "sum"),
            undefined_movie_pairs=(
                "retrieval_status",
                lambda x: int((x == "undefined").sum()),
            ),
            minimum_candidates=("n_candidates", "min"),
            maximum_candidates=("n_candidates", "max"),
        )
        .reset_index()
    )
    coverage_summary["frame_coverage"] = (
        coverage_summary.usable_frames / coverage_summary.possible_frames
    )
    participant_coverage = (
        cov.groupby(["hemisphere", "participant_id"])
        .agg(
            usable_frames=("eligible_frames", "sum"),
            possible_frames=("grid_frames", "sum"),
            usable_queries=("valid_BSC_queries", "sum"),
            undefined_movie_pairs=(
                "retrieval_status",
                lambda x: int((x == "undefined").sum()),
            ),
        )
        .reset_index()
    )
    bsc = []
    for code in ["L", "R"]:
        data = pd.read_csv(source / code / "participant_metrics.csv")
        data = data.loc[
            data.phase.eq("unseen_movie")
            & data.scope.eq("pooled")
            & data.metric.eq("BSC")
            & data.method.eq("ProMises")
        ]
        bsc.append(
            {
                "hemisphere": code,
                "chance_mean_participant_weighted": data.chance.mean(),
                "queries_per_participant_min": data.n_queries.min(),
                "queries_per_participant_max": data.n_queries.max(),
                "estimable_candidate_min": data.min_candidates.min(),
                "estimable_candidate_max": data.max_candidates.max(),
            }
        )
    coverage_summary = coverage_summary.merge(pd.DataFrame(bsc), on="hemisphere")
    output.mkdir(parents=True)
    table.to_csv(output / "absolute_scores.csv", index=False)
    primary.to_csv(output / "paired_gains.csv", index=False)
    coverage_summary.to_csv(output / "coverage.csv", index=False)
    participant_coverage.to_csv(output / "participant_coverage.csv", index=False)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
        }
    )
    for name, gain in [("comparison", False), ("paired_gains", True)]:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        methods = METHODS[:-1] if gain else METHODS
        for row, code in enumerate(["L", "R"]):
            for col, metric in enumerate(METRICS):
                ax = axes[row, col]
                for j, method in enumerate(methods):
                    if gain:
                        values = primary.loc[
                            primary.hemisphere.eq(code)
                            & primary.metric.eq(metric)
                            & primary.comparison.eq("ProMises minus " + method)
                        ]
                        center = "mean_gain"
                    else:
                        values = table.loc[
                            table.hemisphere.eq(code)
                            & table.metric.eq(metric)
                            & table.method.eq(method)
                        ]
                        center = "mean"
                    if len(values) != 1:
                        raise ValueError(
                            f"Missing unique report row: {code}/{metric}/{method}"
                        )
                    value = values.iloc[0]
                    mean = value[center]
                    color = (
                        "#7c3d89"
                        if method == "ProMises" or gain
                        else "#777777"
                        if method == "anatomical"
                        else "#398568"
                        if method.startswith("SRM")
                        else "#416d9d"
                    )
                    if np.isfinite(mean):
                        ax.plot(
                            [value.ci_low, value.ci_high], [j, j], color=color, lw=1.5
                        )
                        ax.scatter([mean], [j], color=color, s=24, zorder=3)
                if gain:
                    ax.axvline(0, color="#aaaaaa", lw=1)
                elif metric == "BSC":
                    ax.axvline(
                        coverage_summary.set_index("hemisphere").loc[
                            code, "chance_mean_participant_weighted"
                        ],
                        color="#888888",
                        ls="--",
                        lw=1,
                        label="Mean chance",
                    )
                ax.set_yticks(
                    range(len(methods)), methods if col == 0 else [""] * len(methods)
                )
                ax.invert_yaxis()
                ax.set_title(f"{code}: {LABELS[metric]}")
                ax.grid(axis="x", alpha=0.16)
                ax.set_xlabel(
                    "ProMises minus comparator"
                    if gain
                    else "Participant mean (95% bootstrap CI)"
                )
        fig.suptitle(
            "Calibrated validation participants • held-out movies 03–04 • ≥16 fixed-group references\nSRM and vertex agreement/ISC have different dimensions; compare SRM with matched PCA.",
            fontsize=12,
        )
        from ._storage import figure_formats
        for ext in figure_formats("png", ("pdf",)):
            fig.savefig(output / (name + "." + ext))
        plt.close(fig)
    n_ref = len(json.loads((source / "L" / "manifest.json").read_text())["fixed_references"])
    n_val = len(root["evaluation_ids"])
    prose = "<p>{n_ref} reference participants fit templates; {n_val} validation participants supply calibration data only for their own maps. Runs 01–02 calibrate; runs 03–04 evaluate unseen movies. Final-test responses were not loaded. All methods use identical eligible observations, reference membership, and retrieval query/candidate sets within each hemisphere. Training diagnostics remain in the evaluation tables.</p>\n<p>Retrieval uses complete 39-frame windows; chance is query-specific 1/candidate count. Undefined retrieval is NaN. Participants receive equal weight; intervals resample paired participants {draws:,} times, conditional on fixed references and fitted models. Matrix agreement and diagnostic ISC across SRM dimensions have different feature spaces. Matched reference-only PCA baselines are retained in the tables.</p>\n<p>The prior is exp(−3D Euclidean distance / 5 mm), without row or spectral scaling, using fixed external-participant fsLR32k midthickness coordinates matched by hemisphere and vertex ID. This is a DK-defined anatomical VT adaptation. The prior is not a geodesic kernel and can connect opposing sulcal banks. It is not an exact reproduction of the published voxel ROI.</p>\n<p>Prior strength was selected solely within reference calibration runs, with training-fold normalization and fixed reference-only simulated queries. Six template iterations match the existing GPA budget; inspect convergence flags below. No strength, iteration budget, or length scale was changed after validation scoring. Nuisance is fitted once per complete clip with separate motion/tissue coefficients; fractions select shared residuals. Inherited common calibration QC support includes the {n_active} active reference/validation participants’ saved calibration QC flags. Validation has previously been inspected and is exploratory.</p>\n<p>Movie agreement and reduced variance do not establish neural preservation or downstream pain classification benefit. Pain transfer requires matched VT beta features, frozen maps, and reference-only decoder selection; no pain analysis was run here.</p>".format(n_ref=n_ref, n_val=n_val, n_active=n_ref + n_val, draws=e["bootstrap_draws"])
    fit_rows = [
        {
            "hemisphere": code,
            "strength": fit["selected_strength"],
            "iterations": fit["iterations"],
            "converged": fit["converged"],
            "final_template_change": fit["template_changes"][-1],
            "orthogonality_error": fit["max_orthogonality_error"],
        }
        for code, fit in fits.items()
    ]
    body = "<h1>VT ProMises: calibrated new participants, unseen movies</h1>" + prose
    for title, data in [
        ("Fit diagnostics", pd.DataFrame(fit_rows)),
        ("Coverage and chance", coverage_summary),
        ("Absolute held-out scores", table),
        ("Paired ProMises gains", primary),
    ]:
        body += (
            "<h2>"
            + title
            + "</h2>"
            + data.to_html(
                index=False, float_format=lambda x: f"{x:.4g}", na_rep="undefined"
            )
        )
    body += '<h2>Comparisons</h2><img src="comparison.png"><h2>Paired gains</h2><img src="paired_gains.png">'
    command = (
        f"scripts/06_validation.py --run <run> --fraction {root['calibration_fraction']:g} "
        f"--split validation --bsc-min-references "
        f"{json.loads((source / 'L' / 'manifest.json').read_text()).get('minimum_references', '')} "
        f"--output-tag {source.name.replace('validation_', '')}"
    )
    body += (
        "<h2>Execution command</h2><pre>"
        + html.escape(command)
        + "</pre><p>Rerunning stage 07 replaces this report. See docs/METHODS.md and resources/ for settings and provenance.</p>"
    )
    (output / "index.html").write_text(
        '<!doctype html><html><meta charset="utf-8"><title>VT ProMises validation</title><style>body{max-width:1250px;margin:35px auto;font:15px system-ui;line-height:1.5;color:#222}table{border-collapse:collapse;font-size:12px}th,td{padding:5px 9px;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}pre{white-space:pre-wrap}</style>'
        + body
        + "</html>"
    )
    write_json(
        output / "manifest.json",
        {
            "status": "complete",
            "source": str(source),
            "source_tables": sorted(sources),
            "bootstrap_unit": "participant",
            "bootstrap_draws": e["bootstrap_draws"],
            "seed": e["seed"],
            "final_test_used": False,
            "held_out_scope": "unseen_movie/pooled",
            "fit_diagnostics": fit_rows,
        },
    )
    print(
        json.dumps(
            {"report": str(output / "index.html"), "fit_diagnostics": fit_rows},
            indent=2,
        )
    )
