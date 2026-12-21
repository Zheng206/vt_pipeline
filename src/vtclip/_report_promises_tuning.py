"""Single standalone HTML report from compact ProMises audit tables only."""
import html
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render(output):
    output = Path(output)
    m = json.loads((output / "tuning.json").read_text())
    c = m["configuration"]
    trace = pd.read_csv(output / "convergence.csv")
    cv = pd.read_csv(output / "cv_summary.csv")
    fit = pd.read_csv(output / "fit_summary.csv")
    colors = {"original_final": "#666666", "updated_final": "#2166ac"}
    def figure(fig, caption):
        buffer = StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        plt.close(fig)
        svg = buffer.getvalue()
        return '<figure>' + svg[svg.index('<svg'):] + '<figcaption>' + html.escape(caption) + '</figcaption></figure>'
    def table(d):
        return '<div class="scroll">' + d.to_html(index=False, escape=True, na_rep="unavailable", float_format=lambda x: f"{x:.5g}") + '</div>'
    with matplotlib.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                                "svg.fonttype": "none", "figure.constrained_layout.use": True}):
        fig, axes = plt.subplots(2, len(c["hemispheres"]), figsize=(6 * len(c["hemispheres"]), 7), squeeze=False)
        for col, hemi in enumerate(c["hemispheres"]):
            for stage, label in [("original_final", "Original"), ("updated_final", "Updated")]:
                g = trace.loc[trace.hemisphere.eq(hemi) & trace.stage.eq(stage)]
                if g.empty:
                    continue
                axes[0, col].plot(g.iteration, g.relative_template_change, marker=".", label=label + " template", color=colors[stage])
                axes[0, col].plot(g.iteration, g.mapping_change_mean, marker=".", ls="--", label=label + " maps", color=colors[stage])
                axes[1, col].plot(g.iteration, g.objective, label=label + f" (k={g.strength.iloc[0]:g})", color=colors[stage])
            axes[0, col].set(title=f"{hemi} VT · convergence", xlabel="Reference iteration", ylabel="Relative Frobenius change", yscale="log")
            axes[1, col].set(xlabel="Reference iteration", ylabel="Penalized objective (lower is better)")
            for ax in axes[:, col]:
                ax.grid(alpha=.2)
                ax.legend(frameon=False, fontsize=9)
        convergence = figure(fig, "Solid lines: template change divided by previous template norm. Dashed: mean mapping change divided by sqrt(vertices). Objectives at different strengths are not directly comparable. The original stop uses absolute change; updated stopping criteria are stated below.")
        fig, axes = plt.subplots(1, len(c["hemispheres"]), figsize=(6 * len(c["hemispheres"]), 3.8), squeeze=False)
        for ax, hemi in zip(axes.flat, c["hemispheres"]):
            g = cv.loc[cv.hemisphere.eq(hemi)].sort_values("strength")
            ax.errorbar(g.strength, g.mean_agreement, yerr=g.clip_sd, marker="o", capsize=3, color="#2166ac")
            bad = g.loc[~g.all_converged]
            if not bad.empty:
                ax.scatter(bad.strength, bad.mean_agreement, marker="x", s=90, color="#b2182b", label="Iteration cap reached")
            selected = next(h["selected_strength"] for h in m["hemispheres"] if h["hemisphere"] == hemi)
            if selected is not None:
                ax.axvline(selected, color="#c65c12", ls="--", label=f"Selected k={selected:g}")
            ax.set(xscale="symlog", title=f"{hemi} VT · calibration-only selection", xlabel="Prior strength k (zero shown explicitly)", ylabel="Held-clip Frobenius agreement")
            ax.set_xscale("symlog", linthresh=min(k for k in c["strength_grid"] if k > 0) if any(k > 0 for k in c["strength_grid"]) else 1.)
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False, fontsize=9)
        selection = figure(fig, "Means weight calibration clips equally after averaging the fixed reference queries within each clip. Bars show SD across held clips, not confidence intervals or independent participant uncertainty. These fits share movies and references.")
        fig, axes = plt.subplots(1, len(c["hemispheres"]), figsize=(6 * len(c["hemispheres"]), 3.6), squeeze=False)
        for ax, hemi in zip(axes.flat, c["hemispheres"]):
            g = trace.loc[trace.hemisphere.eq(hemi) & trace.stage.eq("cv")]
            ratios = g.groupby("strength").prior_to_data_ratio_mean.median()
            ax.plot(ratios.index, ratios.values, "o-", color="#c65c12")
            ax.axhline(1, ls="--", color="#777777", lw=1)
            ax.set_xscale("symlog", linthresh=min(k for k in c["strength_grid"] if k > 0) if any(k > 0 for k in c["strength_grid"]) else 1.)
            ax.set(title=f"{hemi} VT · prior scaling", xlabel="Prior strength k", ylabel="Median ||kF||F / ||XᵀM||F")
            ax.grid(alpha=.2)
        scaling = figure(fig, "Ratios use the actual centered, unit-Frobenius fitting inputs at each update; medians summarize reference-average ratios across iterations and folds. The prior retains its original diagonal of one and no row/spectral normalization. Frobenius ratios describe aggregate magnitude, not dominance in every singular direction.")
        performance = '<p>Independent unseen-movie evaluation has not been run. No held-out performance informed these settings.</p>'
        if (output / "evaluation.json").is_file():
            em = json.loads((output / "evaluation.json").read_text())
            from .promises_tuning import signature
            if em["tuning_signature"] != signature(output / "tuning.json"):
                raise ValueError("Evaluation belongs to a different tuning result")
            paired = pd.read_csv(output / "paired_performance.csv")
            summary = pd.read_csv(output / "performance_summary.csv")
            fig, axes = plt.subplots(len(c["hemispheres"]), 3, figsize=(13, 3.3 * len(c["hemispheres"])), squeeze=False)
            for row, hemi in enumerate(c["hemispheres"]):
                for col, metric in enumerate(["BSC", "ISC", "Frobenius"]):
                    ax = axes[row, col]
                    g = paired.loc[paired.hemisphere.eq(hemi) & paired.metric.eq(metric)]
                    for person in g.itertuples():
                        ax.plot([0, 1, 2], [person.anatomical, person.original, person.updated], color="#999999", alpha=.35, lw=.8)
                    ax.plot([0, 1, 2], g[["anatomical", "original", "updated"]].mean(), "o-", color="#2166ac", lw=2)
                    ax.set(xticks=[0, 1, 2], xticklabels=["Anatomical", "Original", "Updated"], title=f"{hemi} VT · {metric}", ylabel="Unseen-movie performance")
                    if metric == "BSC": ax.set_ylim(0, 1.02)
                    ax.grid(axis="y", alpha=.2)
            performance = figure(fig, "Each gray line is one validation participant on identical movie/frame/feature/candidate support. Blue shows participant means. BSC, ISC and Frobenius reuse the original pooling definitions.")
            performance += table(summary)
            effects = []
            for hemi in c["hemispheres"]:
                g = summary.loc[summary.hemisphere.eq(hemi) & summary.metric.eq("BSC")].iloc[0]
                effects.append(f'{hemi} BSC updated−original mean={g.updated_minus_original_mean:.4f}, paired 95% interval [{g.updated_minus_original_ci_low:.4f}, {g.updated_minus_original_ci_high:.4f}], n={int(g.n_paired)}')
            performance += '<p>' + html.escape('; '.join(effects)) + '.</p>'
            performance += '<p>Intervals resample paired validation participants with the original pipeline seed/draw count. They condition on shared reference fits, selected strength and fixed movies; they do not include model-selection or new-stimulus uncertainty. Settings were frozen before these outcomes were opened.</p>'
    boundary = []
    for h in m["hemispheres"]:
        k = h["selected_strength"]
        if k == c["strength_grid"][-1]: boundary.append(h["hemisphere"] + ': selected upper search boundary; broader calibration-only coverage may be warranted')
        if k == 0: boundary.append(h["hemisphere"] + ': selected unregularized model; k=0 is a valid scientific condition')
    full = trace.loc[trace.stage.isin(["original_final", "updated_final"])]
    oscillation = full.loc[(full.two_step_template_change < .1 * full.relative_template_change) & (full.relative_template_change > c["relative_tolerance"] if c["relative_tolerance"] else full.relative_template_change > c["tolerance"])]
    fit_columns = [k for k in ["hemisphere", "stage", "strength", "iterations", "converged", "stop_reason", "relative_template_change", "mapping_change_max", "mean_calibration_agreement", "data_loss", "prior_penalty", "objective", "maximum_orthogonality_error"] if k in fit]
    original_diagnoses = []
    for hemi in c["hemispheres"]:
        g = full.loc[full.hemisphere.eq(hemi) & full.stage.eq("original_final")]
        original_diagnoses.append(f'{hemi}: {len(g)} iterations, final absolute change {g.absolute_template_change.iloc[-1]:.5g}, '
                                  + ('decreasing trace' if np.all(np.diff(g.absolute_template_change) <= 0) else 'nonmonotone template-change trace'))
    body = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ProMises convergence and regularization</title>'
        '<style>body{max-width:1250px;margin:32px auto;padding:0 24px;font:16px/1.5 system-ui;color:#223746}h1,h2{line-height:1.25}figure{margin:24px 0}figure svg{width:100%;height:auto}figcaption{font-size:13px;color:#536473}.scroll{overflow:auto}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #ddd}.note{padding:12px;background:#eef4f8}</style>'
        '<h1>ProMises fitting and anatomical regularization</h1>'
        f'<p>{len(m["reference_ids"])} references / {len(m["validation_ids"])} validation participants · fraction 1 · separate VT hemispheres · final-test responses/results excluded.</p>'
        '<p class="note">Status: ' + html.escape(m["status"]) + '. Selection uses runs 01–02 only; runs 03–04 enter only after settings are frozen.</p>'
        '<h2>Convergence diagnosis</h2><p>Historical stopping uses an absolute template-change threshold. '
        + html.escape('; '.join(original_diagnoses)) + '. See the stop reason below to distinguish an iteration limit from convergence. A decreasing trace stopped at its cap is not itself evidence of an SVD failure. Original objective/map traces are reconstructed and numerically checked against the saved calibration template and absolute-change trace.</p>'
        f'<p>Updated cap={c["max_iterations"]}; absolute tolerance={c["tolerance"]}; relative tolerance={c["relative_tolerance"]}; optional maximum relative map-change tolerance={c["mapping_tolerance"]}. All enabled criteria must pass. SVD fallbacks recorded: {int(trace.svd_fallbacks.sum())}. Two-cycle diagnostic flags in final-fit traces: {len(oscillation)} (heuristic, inspect the traces). Require convergence for selection/evaluation: {c["require_convergence"]}.</p>'
        + convergence + table(fit[fit_columns])
        + '<p>Objective: ½ Σ||XᵢRᵢ−M||²F − k Σtr(FᵀRᵢ), subject to RᵢᵀRᵢ=I. Updates retain the pinned authors’ polar solve and arithmetic-mean template, scaling=False and reflection=True. A materially increasing objective aborts. Converged means the enabled stopping criteria passed; when map tolerance is disabled, it certifies template convergence, not a unique or stable map. Weakly identified/null directions can change maps at a stable objective, especially at k=0 with more features than observations. Smallest cross-product singular values and effective ranks are recorded in convergence.csv without dropping any directions.</p>'
        '<h2>Calibration-only strength selection</h2><p>The original k=0.001 was the smallest positive grid point, not the overall boundary: zero, 0.01 and 0.1 were also tested. The new grid explores below/between/above those values. Every fold leaves out an entire calibration clip, normalizes features using fitting rows only, and scores fixed held-reference query participants. Validation and final-test participants never select k. These scores differ in design from the historical two-run CV.</p>'
        + selection + table(cv) + '<p>' + html.escape('; '.join(boundary)) + '</p>'
        '<h2>Anatomical prior scaling</h2><p>F is the existing exp(−distance_mm/5 mm) matrix, diagonal=1, without row or spectral normalization. Every fitting input is centered and divided by its Frobenius norm. k is used literally in XᵀM+kF; no rescaling or reinterpretation of 0.001 occurs. Loss and prior contributions and per-update norm ratios are retained in convergence.csv.</p>'
        + scaling + '<h2>Independent paired performance</h2>' + performance
        + '<h2>Interpretation and limits</h2><p>Use calibration convergence/coverage to diagnose optimization and calibration CV to choose regularization. Unseen validation BSC is the primary comparison; ISC and Frobenius are complementary. Original versus updated changes both iteration settings and the selection design, so their difference cannot isolate a regularization-only effect. Neither a higher calibration score nor a larger k guarantees unseen-movie improvement. Do not change settings in response to these held-out results.</p>'
        '<p>Existing clip nuisance fits, lag, common training observations, vertices, calibration-only normalization, participant roles, anatomical baseline and evaluation definitions stay fixed. Evaluation aborts on changed support rather than attributing eligibility differences to alignment. Only compact summaries are retained; evaluation deterministically replays the locked final calibration fit in memory. No new imaging arrays or dense models are saved.</p>'
        '<p><a href="tuning.json">Frozen configuration/provenance</a> · <a href="convergence.csv">Iteration diagnostics</a> · <a href="cv_scores.csv">Calibration CV</a> · <a href="fit_summary.csv">Fit summaries</a>'
        + (' · <a href="paired_performance.csv">Paired performance</a> · <a href="evaluation_qc.csv">Evaluation support</a>' if (output / "evaluation.json").is_file() else '')
        + '</p><p>Equations follow the bundled <a href="https://github.com/angeella/ProMisesModel/blob/1ffbb8ce2c09338f5f1ca26ea59f6f9b2523441f/ProMisesModel.py">pinned authors’ implementation</a>.</p></html>')
    (output / "report.html").write_text(body)
