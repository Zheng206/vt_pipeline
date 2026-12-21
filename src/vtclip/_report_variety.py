"""Standalone movie-variety report, built only from completed stage-06 tables.

Selection SD is descriptive. Intervals resample validation participants after
averaging their scores over the fixed selection set; selections are never
resampled as independent biological replicates.
"""
import html
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .runtime import read_json, write_json
from ._report_fractions import METRICS, method_order, label


def participant_interval(values, draws, seed):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    indices = np.random.default_rng(seed).integers(0, len(values), size=(draws, len(values)))
    return tuple(np.quantile(values[indices].mean(axis=1), [0.025, 0.975]))


def summarize(scores, plan):
    """Balance each method/metric panel across all selections AND conditions.

    If any score is missing, that participant is excluded from that entire
    method/hemisphere/metric panel, visibly reported. No changing denominators
    when comparing 1, 2 and 4 clips. Selection sets may overlap arbitrarily.
    """
    summaries, contrasts, selection_means, eligibility = [], [], [], []
    counts = plan["settings"]["clip_counts"]
    ids = plan["validation_ids"]
    expected = {c["clip_count"]: c["selected_unique_selections"] for c in plan["conditions"]}
    n_all = sum(expected.values())
    e = plan["base_configuration"]
    for (hemi, metric, method), group in scores.groupby(["hemisphere", "metric", "method"], sort=True):
        # Anatomical and PCA rows are intentionally not dropped from this table.
        pivot = group.pivot(index="participant_id", columns="selection_id", values="value").reindex(ids)
        gain_pivot = group.pivot(index="participant_id", columns="selection_id", values="gain_anatomical").reindex(ids)
        good = (pivot.notna().all(axis=1) & gain_pivot.notna().all(axis=1))
        good &= (pivot.shape[1] == n_all)
        balanced_ids = pivot.index[good].tolist()
        eligibility.append({
            "hemisphere": hemi, "metric": metric, "method": method,
            "expected_participants": len(ids), "complete_participants": len(balanced_ids),
            "excluded_participants": ";".join(s for s in ids if s not in balanced_ids),
            "expected_selections": n_all, "observed_selections": pivot.shape[1],
            "balanced": len(balanced_ids) == len(ids) and pivot.shape[1] == n_all,
        })
        condition_values, condition_gains = {}, {}
        for count in counts:
            rows = group.loc[group.clip_count.eq(count) & group.participant_id.isin(balanced_ids)]
            participant = rows.groupby("participant_id")[["value", "gain_anatomical"]].mean().reindex(balanced_ids)
            condition_values[count] = participant.value.to_numpy()
            condition_gains[count] = participant.gain_anatomical.to_numpy()
            selected = rows.groupby("selection_id")[["value", "gain_anatomical"]].mean()
            for sid, r in selected.iterrows():
                selection_means.append({"hemisphere": hemi, "metric": metric, "method": method,
                                        "clip_count": count, "selection_id": sid,
                                        "mean_performance": r.value, "gain_anatomical": r.gain_anatomical})
            ci = participant_interval(participant.value, e["bootstrap_draws"], e["seed"])
            gain_ci = participant_interval(participant.gain_anatomical, e["bootstrap_draws"], e["seed"])
            summaries.append({
                "hemisphere": hemi, "metric": metric, "method": method, "clip_count": count,
                "n_participants": len(balanced_ids), "n_selections": len(selected),
                "expected_selections": expected[count],
                "mean_performance": participant.value.mean(),
                "selection_sd": selected.value.std(ddof=1),
                "selection_min": selected.value.min(), "selection_max": selected.value.max(),
                "participant_ci_low": ci[0], "participant_ci_high": ci[1],
                "mean_gain_anatomical": participant.gain_anatomical.mean(),
                "gain_selection_sd": selected.gain_anatomical.std(ddof=1),
                "gain_participant_ci_low": gain_ci[0], "gain_participant_ci_high": gain_ci[1],
            })
        for low, high in combinations(counts, 2):
            delta = condition_values[high] - condition_values[low]
            gain_delta = condition_gains[high] - condition_gains[low]
            ci = participant_interval(delta, e["bootstrap_draws"], e["seed"])
            gain_ci = participant_interval(gain_delta, e["bootstrap_draws"], e["seed"])
            contrasts.append({
                "hemisphere": hemi, "metric": metric, "method": method,
                "comparison": f"{high} minus {low} clips", "n_participants": len(delta),
                "performance_difference": np.mean(delta) if len(delta) else np.nan,
                "participant_ci_low": ci[0], "participant_ci_high": ci[1],
                "gain_anatomical_difference": np.mean(gain_delta) if len(delta) else np.nan,
                "gain_participant_ci_low": gain_ci[0], "gain_participant_ci_high": gain_ci[1],
            })
    selection_table = pd.DataFrame(selection_means, columns=[
        "hemisphere", "metric", "method", "clip_count", "selection_id",
        "mean_performance", "gain_anatomical",
    ])
    return pd.DataFrame(summaries), pd.DataFrame(contrasts), selection_table, pd.DataFrame(eligibility)


def collect(source, plan):
    absolute, qc, native_summaries, warnings = [], [], [], []
    coverage_reference, candidates_reference = {}, {}
    expected_ids = set(plan["participants"])
    for selection in plan["selections"]:
        folder = source / selection["id"]
        if not (folder / "complete.json").is_file():
            raise ValueError(f"Selection {selection['id']} is incomplete; report requires the full prespecified plan")
        actual_selection = read_json(folder / "selection.json")
        if actual_selection != selection:
            raise ValueError(f"Selection provenance differs from plan: {folder}")
        item = {"selection_id": selection["id"], "clip_count": selection["clip_count"]}
        elapsed = sum(c["elapsed_span_seconds"] for c in selection["clips"])
        for hemi in ["L", "R"]:
            cache = folder / "cache/fraction-1" / hemi
            manifest = read_json(cache / "manifest.json")
            count = manifest["common_training_observations"]
            with _load_training(cache) as train:
                observed_ids = set(train["reference_ids"].tolist() + train["evaluation_ids"].tolist())
                lengths = [len(train["X_" + s]) for s in observed_ids]
            with np.load(cache / "normalization.npz", allow_pickle=False) as norms:
                normalization_ok = all(np.isfinite(norms[k]).all() for k in norms.files)
            row = {
                **item, "hemisphere": hemi, "usable_frames": count,
                "usable_seconds": count * plan["TR_seconds"], "elapsed_span_seconds": elapsed,
                "censored_rows_in_windows": sum(c["censored_grid_rows_in_window"] for c in selection["clips"]),
                "usable_rows_set_aside_for_matching": sum(c["usable_rows_set_aside_for_matching"] for c in selection["clips"]),
                "elapsed_duration_matched": np.isclose(elapsed, plan["actual_calibration_seconds"]),
                "participants": len(observed_ids), "references": len(plan["reference_ids"]),
                "validation_participants": len(plan["validation_ids"]),
                "duration_matched": count == plan["total_usable_frames"],
                "participants_matched": observed_ids == expected_ids,
                "training_lengths_matched": all(x == count for x in lengths),
                "normalization_finite": normalization_ok,
            }
            mask = np.load(cache / "common_training_valid.npy")
            row["frames_match_plan"] = np.array_equal(np.flatnonzero(mask), selection["calibration_indices"])
            result = folder / "evaluation" / hemi
            data = pd.read_csv(result / "absolute_method_scores.csv", dtype={"scope": str})
            data = data.loc[data.phase.eq("unseen_movie") & data.scope.eq("pooled") & data.metric.isin([m[0] for m in METRICS])].copy()
            anatomy = data.loc[data.method.eq("anatomical"), ["participant_id", "metric", "value"]].rename(columns={"value": "anatomical_value"})
            data = data.merge(anatomy, on=["participant_id", "metric"], validate="many_to_one")
            data["gain_anatomical"] = data.value - data.anatomical_value
            data = data.replace([np.inf, -np.inf], np.nan)
            expected_methods = plan["base_configuration"]["methods"] + ["ProMises", "anatomical"]
            expected_rows = pd.MultiIndex.from_product(
                [plan["validation_ids"], [m[0] for m in METRICS], list(dict.fromkeys(expected_methods))],
                names=["participant_id", "metric", "method"],
            )
            # Explicit NaNs also expose a method absent from an entire selection.
            missing = expected_rows.difference(pd.MultiIndex.from_frame(data[["participant_id", "metric", "method"]]))
            if len(missing):
                data = pd.concat([data, missing.to_frame(index=False)], ignore_index=True)
            for key, value in {**item, "hemisphere": hemi}.items():
                data[key] = value
            absolute.append(data)
            native = pd.read_csv(result / "summary.csv", dtype={"scope": str})
            native = native.loc[native.phase.eq("unseen_movie") & native.scope.eq("pooled")].copy()
            for key, value in {**item, "hemisphere": hemi}.items():
                native[key] = value
            native_summaries.append(native)
            coverage = pd.read_csv(result / "evaluation_coverage.csv", dtype={"run": str})
            coverage = coverage.loc[coverage.phase.eq("unseen_movie")].sort_values(["method", "participant_id", "run", "movie"]).reset_index(drop=True)
            cols = ["participant_id", "run", "movie", "method", "eligible_frames", "grid_frames", "valid_BSC_queries", "n_candidates", "minimum_references"]
            cov = coverage[cols]
            candidates = pd.read_csv(result / "shared_candidate_sets.csv", dtype={"run": str})
            candidates = candidates.loc[candidates.phase.eq("unseen_movie")].sort_values(["participant_id", "run", "movie"]).reset_index(drop=True)
            if hemi not in coverage_reference:
                coverage_reference[hemi], candidates_reference[hemi] = cov, candidates
            row["evaluation_coverage_matched"] = cov.equals(coverage_reference[hemi])
            row["evaluation_candidates_matched"] = candidates.equals(candidates_reference[hemi])
            row["unseen_eligible_frames_total"] = int(coverage.loc[coverage.method.eq("ProMises"), "eligible_frames"].sum())
            row["unseen_valid_BSC_queries_total"] = int(coverage.loc[coverage.method.eq("ProMises"), "valid_BSC_queries"].sum())
            qc.append(row)
            flags = [k for k, v in row.items() if (k.endswith("matched") or k in {"frames_match_plan", "normalization_finite"}) and not v]
            if flags:
                warnings.append(f"{selection['id']} {hemi}: {', '.join(flags)}")
    return pd.concat(absolute, ignore_index=True), pd.DataFrame(qc), pd.concat(native_summaries, ignore_index=True), warnings


def _load_training(cache):
    return np.load(cache / "denoised_training.npz", allow_pickle=False)


# ---------------------------------------------------------------- report
COMPARISONS = [("2 minus 1 clips", "2 vs 1", 1), ("4 minus 1 clips", "4 vs 1", 1), ("4 minus 2 clips", "4 vs 2", 2)]
LEGACY_FIGURES = ["performance", "anatomical_gains", "selection_variability", "condition_differences", "duration_qc"]
UNIT = {"ISC": "mean r", "BSC": "accuracy (%)", "Frobenius": "agreement"}
DIFF_UNIT = {"ISC": "r", "BSC": "pp", "Frobenius": ""}
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f2a33", "#5b6670", "#e3e7ea"
SRM_RAMP = ["#a9cbf2", "#6fa8ea", "#3a86df", "#1d64bf", "#104281"]
CRITICAL = ["duration_matched", "elapsed_duration_matched", "participants_matched", "training_lengths_matched",
            "frames_match_plan", "normalization_finite", "evaluation_coverage_matched", "evaluation_candidates_matched"]
CHECK_LABELS = {
    "duration_matched": "Usable calibration frames equal the plan's total",
    "elapsed_duration_matched": "Elapsed calibration time equals the plan's total",
    "participants_matched": "Same references and validation participants",
    "training_lengths_matched": "Every participant has the same number of training rows",
    "frames_match_plan": "Training frames are exactly the planned frames",
    "normalization_finite": "Calibration-only normalization is finite",
    "evaluation_coverage_matched": "Unseen-movie frames are identical across selections",
    "evaluation_candidates_matched": "Retrieval candidate sets are identical across selections",
}


def _style(methods):
    """Method families: native space (grey), ProMises (orange), SRM by dimension (blue ramp)."""
    native = [m for m in methods if not m.startswith("SRM") and m != "ProMises"]
    srm = [m for m in methods if m.startswith("SRM")]
    style = {}
    for i, m in enumerate(native):
        style[m] = dict(color=INK2, marker="osD^v"[i % 5], ls=["-", "--", ":", "-."][i % 4], lw=1.4, ms=4.5)
    if "ProMises" in methods:
        style["ProMises"] = dict(color=ORANGE, marker="o", ls="-", lw=2.2, ms=5.5)
    ramp = SRM_RAMP if len(srm) <= len(SRM_RAMP) else [plt_color(i, len(srm)) for i in range(len(srm))]
    for i, m in enumerate(srm):
        style[m] = dict(color=ramp[round(i * (len(ramp) - 1) / max(len(srm) - 1, 1))], marker="s", ls="-", lw=1.6, ms=4.5)
    return style


def plt_color(i, n):
    import matplotlib
    return matplotlib.colors.to_hex(matplotlib.colormaps["Blues"](0.35 + 0.6 * i / max(n - 1, 1)))


def _relative(contrasts, summary):
    """Condition difference as % of the lower condition's mean (comparable across metrics)."""
    base = summary.set_index(["hemisphere", "metric", "method", "clip_count"]).mean_performance
    rows = []
    for _, r in contrasts.iterrows():
        low = int(r.comparison.split(" minus ")[1].split()[0])
        b = base.get((r.hemisphere, r.metric, r.method, low), np.nan)
        rows.append(100 * r.performance_difference / abs(b) if b and np.isfinite(b) else np.nan)
    out = contrasts.copy()
    out["relative_percent"] = rows
    out["excludes_zero"] = np.where(out.participant_ci_low > 0, 1, np.where(out.participant_ci_high < 0, -1, 0))
    return out


def figures(summary, contrasts, output, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#9aa6b6",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "svg.fonttype": "none", "savefig.bbox": "tight"})

    def finish(fig, stem):
        from ._storage import figure_formats
        fig.savefig(output / f"{stem}.svg")
        if "png" in figure_formats("svg", ("png",)):
            fig.savefig(output / f"{stem}.png", dpi=220)
        plt.close(fig)

    for stem in LEGACY_FIGURES:
        for ext in ("svg", "png"):
            (output / f"{stem}.{ext}").unlink(missing_ok=True)
    rel = _relative(contrasts, summary)
    columns = [(h, m) for h in ["L", "R"] for m, *_ in METRICS]
    titles = {m: t for m, _, t, _ in METRICS}

    # Figure 1: where adding clips helps (relative change, all methods × metrics × hemispheres)
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f9c9ad", "#f2f2f0", "#b7d3f4", BLUE])
    limit = 20
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 0.42 * len(methods) + 2.2), sharey=True, layout="constrained")
    for ax, (comparison, short, _) in zip(axes, COMPARISONS):
        grid = np.full((len(methods), len(columns)), np.nan)
        flags = np.zeros_like(grid)
        for i, method in enumerate(methods):
            for j, (hemi, metric) in enumerate(columns):
                hit = rel.loc[rel.method.eq(method) & rel.hemisphere.eq(hemi) & rel.metric.eq(metric) & rel.comparison.eq(comparison)]
                if len(hit):
                    grid[i, j], flags[i, j] = hit.relative_percent.iloc[0], hit.excludes_zero.iloc[0]
        image = ax.imshow(np.clip(grid, -limit, limit), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i, j]):
                    strong = abs(grid[i, j]) > limit * .55
                    text = f"{grid[i, j]:+.0f}" if abs(grid[i, j]) >= 0.5 else "0"
                    ax.text(j, i, text, ha="center", va="center", fontsize=8.5,
                            color="white" if strong else (INK if flags[i, j] else "#7a8590"), fontweight="bold" if flags[i, j] else "normal")
        ax.axvline(2.5, color="white", lw=4)
        ax.set_xticks(range(len(columns)), [f"{titles[m].replace('Inter-subject correlation', 'ISC').replace('Segment retrieval', 'Retrieval').replace('Pattern agreement', 'Pattern')}" for _, m in columns],
                      rotation=0, fontsize=8.5)
        ax.secondary_xaxis("top").set_xticks([1, 4], ["Left VT", "Right VT"])
        ax.set_title(f"{short} clips", fontsize=13, color=INK, pad=24, fontweight="bold")
        ax.set_yticks(range(len(methods)), [label(m) for m in methods])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    bar = fig.colorbar(image, ax=axes, shrink=.7, pad=.01, extend="both")
    bar.set_label("Change relative to the condition with fewer clips (%)")
    bar.outline.set_visible(False)
    fig.suptitle("Bold number: 95% participant interval excludes 0. Blue = better with more clips, orange = worse.",
                 fontsize=10, color=INK2, x=0.01, ha="left")
    finish(fig, "01_where_clips_help")

    # Figure 2: performance against clip count, with the anatomical baseline
    style = _style(methods)
    x = {1: 0, 2: 1, 4: 2}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
    for r, hemi in enumerate(["L", "R"]):
        for c, (metric, scale, title, _) in enumerate(METRICS):
            ax = axes[r, c]
            anat = None
            for method in methods:
                d = summary.loc[summary.method.eq(method) & summary.hemisphere.eq(hemi) & summary.metric.eq(metric)].sort_values("clip_count")
                if d.empty:
                    continue
                st = style[method]
                ax.plot(d.clip_count.map(x), d.mean_performance * scale, color=st["color"], ls=st["ls"], lw=st["lw"],
                        marker=st["marker"], ms=st["ms"], mec="white", mew=.8, zorder=3 if method == "ProMises" else 2)
                if anat is None:
                    anat = d.assign(a=(d.mean_performance - d.mean_gain_anatomical) * scale)
            if anat is not None:
                ax.plot(anat.clip_count.map(x), anat.a, color=INK, ls=(0, (5, 3)), lw=1.4, zorder=1)
            ax.set_xticks([0, 1, 2], ["1", "2", "4"])
            ax.set_xlim(-.25, 2.25)
            ax.grid(axis="y", color=GRID, lw=.8)
            ax.set_title(f"{'Left' if hemi == 'L' else 'Right'} VT · {title}", loc="left", fontsize=11, color=INK)
            ax.set_ylabel(UNIT[metric])
            if r == 1:
                ax.set_xlabel("Calibration clips (same total time)")
    handles = [Line2D([], [], color=style[m]["color"], ls=style[m]["ls"], marker=style[m]["marker"], lw=style[m]["lw"], ms=style[m]["ms"], label=label(m)) for m in methods]
    handles.append(Line2D([], [], color=INK, ls=(0, (5, 3)), lw=1.4, label="Anatomical"))
    fig.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), 10), frameon=False, fontsize=9.5)
    finish(fig, "02_performance_by_clip_count")

    # Figure 3: how much the specific clip choice matters (selection range vs condition change)
    ramp = {1: "#a9cbf2", 2: "#3a86df", 4: "#104281"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 0.36 * len(methods) * 2 + 2.5), sharey=True, layout="constrained")
    for r, hemi in enumerate(["L", "R"]):
        for c, (metric, scale, title, _) in enumerate(METRICS):
            ax = axes[r, c]
            for i, method in enumerate(methods):
                for count, offset in zip([1, 2, 4], [-.24, 0, .24]):
                    d = summary.loc[summary.method.eq(method) & summary.hemisphere.eq(hemi) & summary.metric.eq(metric) & summary.clip_count.eq(count)]
                    if d.empty:
                        continue
                    d = d.iloc[0]
                    y = i + offset
                    ax.plot([d.selection_min * scale, d.selection_max * scale], [y, y], color=ramp[count], lw=2.6, solid_capstyle="round")
                    ax.plot([d.mean_performance * scale], [y], "o", color=ramp[count], mec="white", mew=.8, ms=5.5)
            ax.set_yticks(range(len(methods)), [label(m) for m in methods])
            ax.set_ylim(len(methods) - .5, -.5)
            ax.grid(axis="x", color=GRID, lw=.8)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{'Left' if hemi == 'L' else 'Right'} VT · {title}", loc="left", fontsize=11, color=INK)
            ax.set_xlabel(UNIT[metric])
    handles = [Line2D([], [], color=ramp[k], lw=2.6, marker="o", ms=5.5, mec="white", label=f"{k} clip{'s' if k > 1 else ''}") for k in [1, 2, 4]]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
               title="Line: worst to best clip selection · dot: mean over selections", title_fontsize=9.5, fontsize=9.5)
    finish(fig, "03_selection_sensitivity")
    return rel


def _fmt(value, metric, digits=None):
    if not np.isfinite(value):
        return "—"
    if metric == "BSC":
        return f"{value * 100:.{digits if digits is not None else 1}f}"
    return f"{value:.{digits if digits is not None else 4}f}"


def _range(values, unit="%", digits=0):
    values = [v for v in values if np.isfinite(v)]
    if not values:
        return "—"
    lo, hi = min(values), max(values)
    return f"{lo:+.{digits}f}{unit} to {hi:+.{digits}f}{unit}" if lo != hi else f"{lo:+.{digits}f}{unit}"


def bottom_line(rel, summary, methods, warnings, comparable, plan):
    if not comparable:
        return ("<p class='alert'><b>Calibration or evaluation comparability checks failed, so these results cannot be read as a "
                "movie-variety effect.</b> The figures describe the observed outputs; resolve the flagged checks first.</p>")
    rel = rel.loc[rel.method.isin(methods)]
    total = rel.groupby("comparison").size()
    count = lambda comp, sign: int((rel.comparison.eq(comp) & rel.excludes_zero.eq(sign)).sum())
    med = lambda comp, frame=rel: float(frame.loc[frame.comparison.eq(comp), "relative_percent"].median())
    frames = {c["clip_count"]: c for c in plan["conditions"]}
    tr = plan["TR_seconds"]
    bullets = []
    n21, n41, n42 = (int(total.get(c, 0)) for c, *_ in COMPARISONS)
    up21, dn21 = count("2 minus 1 clips", 1), count("2 minus 1 clips", -1)
    up42, dn42 = count("4 minus 2 clips", 1), count("4 minus 2 clips", -1)
    lead21 = ("Going from 1 to 2 clips helps almost everywhere." if n21 and up21 >= .75 * n21 else
              "Going from 1 to 2 clips often helps." if up21 > dn21 else "Going from 1 to 2 clips does not reliably help.")
    bullets.append(f"<b>{lead21}</b> {up21} of {n21} method × metric × hemisphere comparisons improve with an interval above 0 "
                   f"and {dn21} get worse (median change {med('2 minus 1 clips'):+.0f}%).")
    four = frames.get(4, {})
    detail = (f" At this budget, 4 clips means {four['frames_per_clip']} usable frames "
              f"(≈{four['frames_per_clip'] * tr:.0f} s) per clip." if "frames_per_clip" in four else "")
    lead42 = ("Splitting into 4 clips adds nothing beyond 2." if up42 == 0 else
              "Splitting into 4 clips adds little beyond 2." if up42 <= dn42 else "Splitting into 4 clips helps further.")
    bullets.append(f"<b>{lead42}</b> 4 vs 2: {up42} of {n42} improve and {dn42} get worse (median {med('4 minus 2 clips'):+.0f}%).{detail} "
                   f"4 vs 1: {count('4 minus 1 clips', 1)} of {n41} improve and {count('4 minus 1 clips', -1)} get worse.")
    if "ProMises" in methods:
        p = rel.loc[rel.method.eq("ProMises")]
        others = rel.loc[~rel.method.eq("ProMises") & rel.comparison.eq("2 minus 1 clips"), "relative_percent"]
        isc = p.loc[p.metric.eq("ISC")]
        note = "; its ISC is slightly lower with more clips" if len(isc) and (isc.excludes_zero.eq(-1)).all() else ""
        if p.relative_percent.abs().max() < 5:
            bullets.append(f"<b>ProMises barely depends on variety.</b> Its changes range {_range(p.relative_percent, digits=1)} across all "
                           f"comparisons, against {_range(others)} for the other methods at 2 vs 1{note}.")
    hemi41 = rel.loc[rel.comparison.eq("4 minus 1 clips")]
    by_hemi = {h: (int(hemi41.hemisphere.eq(h).mul(hemi41.excludes_zero.eq(1)).sum()), int(hemi41.hemisphere.eq(h).sum())) for h in ["L", "R"]}
    if by_hemi["L"][0] != by_hemi["R"][0]:
        better = "L" if by_hemi["L"][0] > by_hemi["R"][0] else "R"
        cell = hemi41.groupby(["hemisphere", "metric"]).excludes_zero.apply(lambda v: int((v == 1).sum()))
        (wh, wm) = cell.idxmin()
        titles = {m: t for m, _, t, _ in METRICS}
        bullets.append(f"<b>The 4 vs 1 benefit is clearer in {'left' if better == 'L' else 'right'} VT.</b> It improves in "
                       f"{by_hemi['L'][0]} of {by_hemi['L'][1]} left-VT and {by_hemi['R'][0]} of {by_hemi['R'][1]} right-VT comparisons; "
                       f"the weakest is {'left' if wh == 'L' else 'right'}-VT {titles[wm].lower()} ({cell.min()} of {len(methods)} methods).")
    s = summary.loc[summary.method.isin(methods) & summary.clip_count.eq(4)]
    spread = 100 * (s.selection_max - s.selection_min) / s.mean_performance.abs()
    change = rel.loc[rel.comparison.eq("4 minus 1 clips"), "relative_percent"].abs()
    if len(spread) and len(change):
        lead = ("Which clips you pick matters more than how many." if spread.median() > change.median() else
                "Clip count matters more than which clips are picked.")
        bullets.append(f"<b>{lead}</b> Across the 4-clip selections, best minus worst is a median {spread.median():.0f}% of the mean, "
                       f"compared with a median {change.median():.0f}% for the 4 vs 1 change (Figure 3). Part of that spread comes from "
                       f"sampling more selections at 4 clips ({cond_n(plan, 4)}) than at 1 or 2 ({cond_n(plan, 1)}, {cond_n(plan, 2)}).")
    caveats = [w for w in warnings if "pools differ" in w]
    if caveats:
        bullets.append("<b>Caveat:</b> the movies available to 1-, 2- and 4-clip selections differ, so clip identity is partly confounded with "
                       "variety; with 3 selections each, the 1- and 2-clip conditions also sample few clip choices.")
    return "<ul class='bottom'>" + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>"


def cond_n(plan, k):
    return next((c["selected_unique_selections"] for c in plan["conditions"] if c["clip_count"] == k), "?")


def _summary_table(summary, methods):
    rows = []
    for metric, scale, title, _ in METRICS:
        for hemi in ["L", "R"]:
            for method in methods:
                d = summary.loc[summary.method.eq(method) & summary.hemisphere.eq(hemi) & summary.metric.eq(metric)].set_index("clip_count")
                if d.empty:
                    continue
                cells = []
                for k in [1, 2, 4]:
                    if k not in d.index:
                        cells += ["—", "—"]
                        continue
                    r = d.loc[k]
                    cells.append(f"{_fmt(r.mean_performance, metric)} <span class='ci'>[{_fmt(r.participant_ci_low, metric)}, {_fmt(r.participant_ci_high, metric)}]</span>")
                    cells.append(f"{_fmt(r.mean_gain_anatomical, metric)}")
                n = int(d.n_participants.iloc[0])
                rows.append(f"<tr><td>{title}</td><td>{hemi}</td><td>{html.escape(label(method))}</td>" + "".join(f"<td>{c}</td>" for c in cells) + f"<td>{n}</td></tr>")
    head = ("<tr><th>Metric</th><th>Hemi</th><th>Method</th>" + "".join(f"<th>{k} clip{'s' if k > 1 else ''}<br>mean [95% CI]</th><th>vs anatomical</th>" for k in [1, 2, 4]) + "<th>n</th></tr>")
    return f"<div class='scroll'><table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


def _contrast_table(rel, methods):
    rows = []
    for metric, scale, title, _ in METRICS:
        for hemi in ["L", "R"]:
            for method in methods:
                d = rel.loc[rel.method.eq(method) & rel.hemisphere.eq(hemi) & rel.metric.eq(metric)].set_index("comparison")
                if d.empty:
                    continue
                cells = []
                for comp, *_ in COMPARISONS:
                    if comp not in d.index:
                        cells.append("—")
                        continue
                    r = d.loc[comp]
                    text = (f"{_fmt(r.performance_difference, metric)} <span class='ci'>[{_fmt(r.participant_ci_low, metric)}, "
                            f"{_fmt(r.participant_ci_high, metric)}]</span> <span class='rel'>{r.relative_percent:+.0f}%</span>")
                    cells.append(f"<b>{text}</b>" if r.excludes_zero else text)
                rows.append(f"<tr><td>{title}</td><td>{hemi}</td><td>{html.escape(label(method))}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "<tr><th>Metric</th><th>Hemi</th><th>Method</th>" + "".join(f"<th>{short} clips</th>" for _, short, _ in COMPARISONS) + "</tr>"
    return f"<div class='scroll'><table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


def _qc_table(qc, eligibility):
    rows = []
    for check in CRITICAL:
        if check not in qc:
            continue
        ok = int(qc[check].astype(bool).sum())
        mark = "✓" if ok == len(qc) else "✗"
        rows.append(f"<tr><td class='{'ok' if ok == len(qc) else 'bad'}'>{mark}</td><td>{CHECK_LABELS[check]}</td><td>{ok} / {len(qc)}</td></tr>")
    if len(eligibility):
        bal = int(eligibility.balanced.astype(bool).sum())
        rows.append(f"<tr><td class='{'ok' if bal == len(eligibility) else 'bad'}'>{'✓' if bal == len(eligibility) else '✗'}</td>"
                    f"<td>Complete participant panel for every method, metric and hemisphere</td><td>{bal} / {len(eligibility)}</td></tr>")
    return "<table class='qc'><tbody>" + "".join(rows) + "</tbody></table>"


CSS = ("body{max-width:1180px;margin:40px auto;padding:0 28px;font:16px/1.6 system-ui,-apple-system,Segoe UI,sans-serif;color:#1f2a33;background:#fbfbf8}"
       "h1{font-size:30px;line-height:1.2;margin:0 0 8px}h2{font-size:22px;margin:44px 0 10px;padding-top:18px;border-top:1px solid #e3e7ea}"
       "h3{font-size:17px;margin:28px 0 6px}.lede{color:#3d4a5c;max-width:880px}"
       ".facts{display:flex;flex-wrap:wrap;gap:28px;margin:22px 0 6px}.facts div{min-width:120px}.facts b{display:block;font-size:24px;font-weight:600}"
       ".facts span{font-size:13px;color:#5b6670}ul.bottom{padding-left:20px}ul.bottom li{margin:8px 0}"
       "img{max-width:100%;display:block;margin:12px 0}.cap{font-size:14px;color:#5b6670;max-width:900px}"
       "table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}td,th{padding:5px 9px;border-bottom:1px solid #e3e7ea;text-align:right;white-space:nowrap}"
       "th{font-weight:600;background:#f1f3f4}td:nth-child(-n+3){text-align:left}.ci{color:#5b6670;font-size:12px}.rel{color:#1c6fcc;font-size:12px}"
       ".scroll{overflow-x:auto;max-height:620px}table.qc td{text-align:left}td.ok{color:#00866a;font-weight:700}td.bad{color:#c4471b;font-weight:700}"
       "details{margin:10px 0;border-top:1px solid #e3e7ea;padding-top:8px}summary{cursor:pointer;font-weight:600}"
       ".alert{background:#fff1e8;border-left:4px solid #f47230;padding:12px 16px}a{color:#1c6fcc}code{font-size:13px}")


def write_report(output, plan, summary, contrasts, qc, eligibility, warnings, source=""):
    output = Path(output)
    methods = method_order(plan["base_configuration"]["methods"] + ["ProMises"])
    methods = [m for m in methods if m in set(summary.method)]
    comparable = all(qc[c].astype(bool).all() for c in CRITICAL if c in qc)
    rel = figures(summary, contrasts, output, methods)
    rel.to_csv(output / "condition_differences_relative.csv", index=False)
    cond = {c["clip_count"]: c for c in plan["conditions"]}
    tr = plan["TR_seconds"]
    design_rows = "".join(
        f"<tr><td>{k}</td><td>{c['window_frames_per_clip'] * tr:.1f} s</td><td>{c['frames_per_clip']} ({c['frames_per_clip'] * tr:.1f} s)</td>"
        f"<td>{c['selected_unique_selections']} of {c['available_unique_selections']}</td></tr>" for k, c in sorted(cond.items()))
    facts = [(f"{plan['actual_calibration_seconds']:g} s", "calibration time, every condition"),
             (f"{plan['actual_usable_seconds']:g} s", f"usable ({plan['total_usable_frames']} frames)"),
             ("1 · 2 · 4", "clips sharing that time"),
             (" · ".join(str(cond[k]["selected_unique_selections"]) for k in sorted(cond)), "clip selections per condition"),
             (f"{len(plan['reference_ids'])} + {len(plan['validation_ids'])}", "references + validation participants"),
             (str(len(methods)), "alignment methods")]
    warn = "".join(f"<li>{html.escape(w)}</li>" for w in warnings) or "<li>No comparability warnings.</li>"
    doc = (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>Calibration movie variety at fixed time</title><style>{CSS}</style>'
        '<h1>Does more movie variety in calibration help, at the same calibration time?</h1>'
        '<p class="lede">Each condition fits every alignment method on the same amount of calibration data, cut from 1, 2 or 4 different '
        'calibration movies (runs 01–02). All models are scored on the same unseen movies (runs 03–04). Clip count stands in for '
        'variety; it does not measure semantic diversity directly.</p>'
        '<div class="facts">' + "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in facts) + '</div>'
        '<h2>Bottom line</h2>' + bottom_line(rel, summary, methods, warnings, comparable, plan) +
        '<h2>Figure 1 · Where does adding clips help?</h2><img src="01_where_clips_help.svg" alt="Heatmap of condition differences">'
        '<p class="cap">Each cell is the mean change in unseen-movie performance, as a percentage of the condition with fewer clips, so the '
        'three metrics share one scale. Bold numbers have a paired 95% participant interval that excludes 0. Native-unit differences and '
        'intervals are in the table under Details.</p>'
        '<h2>Figure 2 · Performance against clip count</h2><img src="02_performance_by_clip_count.svg" alt="Performance by clip count">'
        '<p class="cap">Mean over validation participants and clip selections. Grey: native-space methods (GPA, HA, HA rigid, nearly '
        'identical); orange: ProMises; blue: SRM, darker = more dimensions. The dashed line is anatomical alignment recomputed with each '
        'selection’s normalization, so the gap to it is the gain over anatomical. SRM and full-dimensional spaces differ in feature '
        'dimensionality, so compare SRM with anatomical cautiously.</p>'
        '<h2>Figure 3 · How much does the specific clip choice matter?</h2><img src="03_selection_sensitivity.svg" alt="Selection ranges">'
        '<p class="cap">For each condition, the line spans the worst to the best clip selection and the dot is their mean. Selections '
        'overlap and share participants and evaluation movies, so the ranges are descriptive, not confidence intervals. A range widens with the number of selections, and the 4-clip condition has more of them.</p>'
        '<h2>Checks</h2>' + _qc_table(qc, eligibility) +
        '<div class="alert" style="margin-top:14px"><b>Comparability notes</b><ul>' + warn + '</ul></div>'
        '<h2>Details</h2>'
        '<details><summary>Design: how each condition is built</summary><table><thead><tr><th>Clips</th><th>Elapsed window per clip</th>'
        '<th>Usable frames per clip</th><th>Selections used</th></tr></thead><tbody>' + design_rows + '</tbody></table>'
        '<p>Every selection has the same total elapsed time and the same number of usable frames. Fixed elapsed windows are chosen first; '
        'synchronized usable frames are then evenly subsampled within each window to a common total. Censoring never lengthens a window. '
        'Window starts use reproducible stratified quantiles of the feasible starts, shared by selection ordinal; clip identity and '
        'position are not fully crossed. Existing per-clip nuisance residuals are reused without refitting. Normalization uses only the '
        'selected calibration frames, keeping every anatomical VT vertex. Model seeds and hyperparameters come from the source run.</p>'
        '<p>ProMises keeps its reference-only two-fold strength selector, with early and late halves of each selected clip replacing '
        'acquisition-run folds in every condition, because one clip cannot span both runs. No held-out movie informs strength selection; '
        'temporal autocorrelation within a clip limits fold independence.</p></details>'
        '<details><summary>Uncertainty: what the intervals mean</summary><p>Each participant is first averaged over the fixed clip '
        'selections of a condition; 95% intervals then resample validation participants, paired across conditions. They are conditional '
        'on the fixed references, the realized clip selections and the fitted models, and say nothing about new references, unseen '
        'semantic categories or other clip selections. Clip selections are not independent biological replicates; they are design '
        'alternatives evaluated on the same participants and unseen movies. Selection ranges and SDs are descriptive. Comparisons are exploratory with no '
        'multiplicity correction, and a best method chosen after seeing results needs independent confirmation. A participant missing '
        'any score in a method/metric/hemisphere panel is dropped from that whole panel (see participant_eligibility.csv).</p></details>'
        '<details><summary>Table: performance by condition</summary>' + _summary_table(summary, methods) +
        '<p class="cap">Retrieval in %, ISC in mean r, pattern agreement in native units. “vs anatomical” is the mean difference from '
        'anatomical alignment in the same units.</p></details>'
        '<details><summary>Table: condition differences</summary>' + _contrast_table(rel, methods) +
        '<p class="cap">Mean paired difference [95% participant interval] in native units, then the change relative to the condition with '
        'fewer clips. Bold: interval excludes 0.</p></details>'
        '<h2>Data and provenance</h2><p>' + ' · '.join(f'<a href="{n}.csv">{n}</a>' for n in [
            "results", "condition_differences", "condition_differences_relative", "selection_means", "participant_scores",
            "duration_qc", "participant_eligibility", "existing_matched_baseline_summaries"]) +
        '</p><p><a href="provenance.json">Report provenance</a>. Selection frame lists, normalization, models and stage-06 outputs are under '
        '<code>outputs/&lt;run&gt;/movie_variety/clips-*/selection-*/</code>. Figures are SVG (and PNG when enabled).</p></html>'
    )
    (output / "index.html").write_text(doc)
    write_json(output / "provenance.json", {"status": "complete", "source": str(source), "plan_sha256": plan.get("plan_sha256"),
                                           "warnings": warnings, "comparable": bool(comparable),
                                           "uncertainty_unit": "validation participant, paired across conditions; fixed selections and references"})
    print(f"Movie-variety report: {output / 'index.html'}", flush=True)


def _warnings(plan, qc, eligibility):
    warnings = []
    if len(eligibility) and not eligibility.balanced.astype(bool).all():
        warnings.append("Some method/metric panels lose participants or selections; see participant_eligibility.csv. Their complete-panel estimates use fewer participants.")
    pools = [set(c["eligible_movies"]) for c in plan["conditions"] if "eligible_movies" in c]
    if pools and any(pool != pools[0] for pool in pools[1:]):
        warnings.append("Feasible clip pools differ by clip count. Duration and censoring constrain one-clip choices more strongly; identity composition is a confound, so effects cannot be attributed to variety alone.")
    spans = qc.groupby("clip_count").elapsed_span_seconds.mean()
    if len(spans) and spans.max() - spans.min() > plan["TR_seconds"]:
        warnings.append("Elapsed calibration spans differ despite matched usable time. Inspect duration/QC and censoring before interpreting a clip-count effect.")
    return warnings


def render(source, output):
    source, output = Path(source), Path(output)
    plan = read_json(source / "plan.json")
    if plan["status"] != "ready":
        raise ValueError("Cannot report an infeasible experiment")
    scores, qc, native, warnings = collect(source, plan)
    summary, contrasts, selections, eligibility = summarize(scores, plan)
    warnings += _warnings(plan, qc, eligibility)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("participant_scores", scores), ("results", summary), ("condition_differences", contrasts),
                        ("selection_means", selections), ("duration_qc", qc), ("participant_eligibility", eligibility),
                        ("existing_matched_baseline_summaries", native)]:
        table.to_csv(output / f"{name}.csv", index=False)
    write_report(output, plan, summary, contrasts, qc, eligibility, warnings, source)


def rerender(source, output):
    """Rebuild only the HTML and figures from the saved report tables (no model outputs are read)."""
    source, output = Path(source), Path(output)
    plan = read_json(source / "plan.json")
    read = lambda name: pd.read_csv(output / f"{name}.csv")
    summary, contrasts, qc, eligibility = read("results"), read("condition_differences"), read("duration_qc"), read("participant_eligibility")
    previous = read_json(output / "provenance.json").get("warnings", []) if (output / "provenance.json").is_file() else []
    warnings = [w for w in previous if not w.startswith(("Some method/metric", "Feasible clip pools", "Elapsed calibration spans"))]
    warnings += _warnings(plan, qc, eligibility)
    write_report(output, plan, summary, contrasts, qc, eligibility, warnings, source)
