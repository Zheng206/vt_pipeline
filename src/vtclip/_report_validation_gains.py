"""Read-only views of saved validation gains; no fitting, scoring or selection.

Only report_gains.html is written. Existing reports and scientific artifacts are
never changed. Pooled displays pair participants across the two hemispheres;
they are descriptive summaries, not a new parameter-selection rule.
"""
import html
from io import StringIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ._storage import atomic_file

PANELS = ["L", "R", "Pooled"]
COLORS = ["#2166ac", "#c65c12"]


def read_json(path):
    return json.loads(Path(path).read_text())


def boolean(value):
    if isinstance(value, (bool, np.bool_)): return bool(value)
    if str(value).lower() in {"true", "1"}: return True
    if str(value).lower() in {"false", "0"}: return False
    raise ValueError("Invalid saved eligibility flag: " + str(value))


def valid_rows(data, columns):
    mask = np.isfinite(data[columns].to_numpy(dtype=float)).all(axis=1)
    return data.loc[mask].copy()


def participant_table(path, columns, ids):
    try:
        data = pd.read_csv(path, dtype={"participant_id": str})
    except pd.errors.EmptyDataError:
        data = pd.DataFrame(columns=columns)
    if not set(data.participant_id) <= set(ids):
        raise ValueError("Report contains participants outside the saved validation split")
    if not set(data.hemisphere) <= {"L", "R"}:
        raise ValueError("Only separate left/right VT records are supported")
    return data


def gain(data, metric, baseline, hemisphere):
    """Mean saved participant differences, with paired hemispheres for pooling."""
    g = data.loc[data.metric.eq(metric)]
    if g.duplicated(["participant_id", "hemisphere"]).any():
        raise ValueError("Duplicate participant/hemisphere outcomes")
    if hemisphere != "Pooled":
        values = g.loc[g.hemisphere.eq(hemisphere), baseline].dropna()
    else:
        wide = g.pivot(index="participant_id", columns="hemisphere", values=baseline)
        if not {"L", "R"} <= set(wide): return np.nan, 0
        # Both observations are required; never substitute one available VT.
        values = wide[["L", "R"]].dropna().mean(axis=1)
    return (float(values.mean()), len(values)) if len(values) else (np.nan, 0)


def _point(data, metric, baseline, hemisphere, eligible, selected, parameter, series):
    value, n = gain(data, metric, baseline, hemisphere)
    return {"parameter": parameter, "series": series, "hemisphere": hemisphere, "metric": metric,
            "value": value * (100. if metric == "BSC" else 1.), "n": n,
            "eligible": bool(eligible), "selected": bool(selected)}


def promises_data(output):
    folder = output / "validation_tuning"
    choices = read_json(folder / "selections.json")
    config = choices["configuration"]
    summary = pd.read_csv(folder / "summary.csv")
    ids = read_json(output / "workflow.json")["validation_ids"]
    data = participant_table(folder / "participant_metrics.csv",
        ["participant_id", "hemisphere", "metric", "anatomical", "original", "updated", "updated_gain", "scaling", "strength"], ids)
    for frame in [summary, data]: frame["scaling"] = frame.scaling.map(boolean)
    if summary.duplicated(["hemisphere", "scaling", "strength"]).any():
        raise ValueError("Duplicate ProMises candidates")
    data = valid_rows(data, ["anatomical", "original", "updated"])
    if not data.empty and not np.allclose(data.updated_gain, data.updated - data.anatomical, rtol=1e-9, atol=1e-10):
        raise ValueError("Saved ProMises gains do not match their saved baseline")
    selected = {(r["hemisphere"], boolean(r["scaling"])): r["selected_strength"] for r in choices["selections"]}
    if set(selected) != {(h, s) for h in ["L", "R"] for s in [False, True]}:
        raise ValueError("Expected saved selections for both hemispheres and scaling conventions")
    points, frozen = [], []
    grid = config["strength_grid"]
    for scaling in [False, True]:
        series = f"scaling={scaling}"
        mode = data.loc[data.scaling.eq(scaling)]
        for parameter in grid:
            candidates = summary.loc[summary.scaling.eq(scaling) & summary.strength.eq(parameter)]
            subset = mode.loc[mode.strength.eq(parameter)]
            for hemisphere in PANELS:
                hemis = [hemisphere] if hemisphere != "Pooled" else ["L", "R"]
                records = candidates.loc[candidates.hemisphere.isin(hemis)]
                eligible = (len(records) == len(hemis) and records.selection_eligible.map(boolean).all()
                            and records.converged.map(boolean).all())
                chosen = all(selected[h, scaling] == parameter for h in hemis)
                for metric in ["BSC", "Frobenius"]:
                    points.append(_point(subset, metric, "updated_gain", hemisphere, eligible, chosen, parameter, series))
        # Saved hemisphere-specific choices can differ. Pool the selected pair
        # only in this summary, never pretend it is a newly selected common κ.
        pair = pd.concat([mode.loc[mode.hemisphere.eq(h) & mode.strength.eq(selected[h, scaling])]
                          for h in ["L", "R"]], ignore_index=True)
        for hemisphere in PANELS:
            bsc, n = gain(pair, "BSC", "updated_gain", hemisphere)
            frob, nf = gain(pair, "Frobenius", "updated_gain", hemisphere)
            parameter = ((f"{selected[hemisphere, scaling]:g}" if selected[hemisphere, scaling] is not None else "not selected") if hemisphere != "Pooled" else
                         f"L={selected['L', scaling]}, R={selected['R', scaling]}")
            frozen.append({"Settings": series, "VT": hemisphere, "Saved κ": parameter,
                           "BSC Δ anatomy (pp)": bsc * 100., "Frobenius Δ anatomy": frob,
                           "N (BSC / Frobenius)": f"{n} / {nf}"})
    note = ("κ remains selected separately by hemisphere and scaling convention. Stars mark those saved choices. "
            "A pooled star appears only when both hemispheres selected the same κ. If their κ values differ, "
            "the pooled curve at a common κ is descriptive; the summary pools the saved hemisphere-specific pair.")
    if all(value is None for value in selected.values()):
        note = "No eligible κ was selected; no configuration is frozen. " + note
    return points, frozen, grid, ["scaling=False", "scaling=True"], config, note


def srm_data(output):
    choices = read_json(output / "selection.json")
    metadata = read_json(output / "workflow.json")
    config = metadata["configuration"]
    chosen = choices["selected_K"]
    frozen_path = output / "frozen_srm_configuration.json"
    if frozen_path.is_file() and read_json(frozen_path)["selected_K"] != chosen:
        raise ValueError("Saved selection disagrees with the frozen SRM configuration")
    data = participant_table(output / "participant_metrics.csv", ["participant_id", "hemisphere", "metric", "K", "SRM", "PCA", "anatomical",
        "gain_over_anatomical", "gain_over_PCA"], metadata["validation_ids"])
    qc = pd.read_csv(output / "fit_qc.csv")
    if "iteration" in data:
        data = data.loc[data.iteration.eq(choices.get("selection_iteration", config["iterations"]))]
    data = valid_rows(data, ["SRM", "PCA", "anatomical"])
    for column, baseline in [("gain_over_anatomical", "anatomical"), ("gain_over_PCA", "PCA")]:
        if not data.empty and not np.allclose(data[column], data.SRM - data[baseline], rtol=1e-9, atol=1e-10):
            raise ValueError("Saved SRM gains do not match their saved baseline")
    eligible = {r["K"]: boolean(r["selection_eligible"]) for r in choices["candidates"]}
    points = []
    for parameter in config["dimensions"]:
        subset = data.loc[data.K.eq(parameter)]
        for hemisphere in PANELS:
            hemis = [hemisphere] if hemisphere != "Pooled" else ["L", "R"]
            fits = qc.loc[qc.K.eq(parameter) & qc.hemisphere.isin(hemis)]
            converged = len(fits) == len(hemis) and fits.converged.map(boolean).all()
            # A globally ineligible K stays ineligible even in a converged VT.
            ok = eligible.get(parameter, False) and converged
            for metric in ["BSC", "Frobenius"]:
                for baseline, series in [("gain_over_anatomical", "Anatomy"), ("gain_over_PCA", "PCA-K")]:
                    points.append(_point(subset, metric, baseline, hemisphere, ok, parameter == chosen, parameter, series))
    frozen = []
    for hemisphere in PANELS:
        subset = data.loc[data.K.eq(chosen)]
        row = {"VT": hemisphere}
        counts = []
        for metric in ["BSC", "Frobenius"]:
            for baseline, label in [("gain_over_anatomical", "anatomy"), ("gain_over_PCA", "PCA-K")]:
                value, n = gain(subset, metric, baseline, hemisphere); counts.append(n)
                row[f"{metric} Δ {label}" + (" (pp)" if metric == "BSC" else "")] = value * (100. if metric == "BSC" else 1.)
        row["N (BSC / Frobenius)"] = f"{counts[0]} / {counts[2]}"
        frozen.append(row)
    setting = (f"Saved shared K={chosen} · {config['iterations']} EM iterations · seed {config['seed']}"
               if chosen is not None else "No eligible K was selected; no configuration is frozen.")
    note = setting + (". The existing equal-hemisphere mean within participant, equal-participant group mean, and smaller-K tie break are unchanged. "
                      "Only the saved final-iteration selection is shown; checkpoint scores never select K.")
    return points, frozen, config["dimensions"], ["Anatomy", "PCA-K"], config, note


def _appendix(output, method):
    """Keep the complete existing report collapsed without regenerating it."""
    original = output / "report.html"
    if original.is_file():
        document = original.read_text()
        match = re.search(r"<body[^>]*>([\s\S]*?)</body>", document, re.I)
        if match:
            body = match.group(1)
        else:
            # The legacy ProMises document omits explicit body/head tags.
            body = re.split(r"</style>", document, maxsplit=1, flags=re.I)[-1]
            body = re.sub(r"</html>\s*$", "", body, flags=re.I)
        content = '<p><a href="report.html">Preserved original report</a></p>' + body
    else:
        content = '<p>No earlier detailed report exists. The saved result files below contain full diagnostics.</p>'
    files = (["validation_tuning/summary.csv", "validation_tuning/participant_metrics.csv", "validation_tuning/selections.json",
              "validation_tuning/iterations.csv", "convergence/iterations.csv", "scaling/iterations.csv"] if method == "promises" else
             ["comparison.csv", "participant_metrics.csv", "fit_qc.csv", "convergence.csv", "checkpoint_qc.csv",
              "checkpoint_metrics.csv", "mapping_stability.csv", "bsc_stability.csv", "selection.json", "frozen_srm_configuration.json"])
    links = ' · '.join(f'<a href="{html.escape(name)}">{html.escape(name)}</a>' for name in files if (output / name).is_file())
    return '<details class="appendix"><summary>Appendix: full tables, convergence and technical diagnostics</summary><p>' + links + '</p>' + content + '</details>'


def _plot(points, grid, series, metric, method):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    data = pd.DataFrame([p for p in points if p["metric"] == metric])
    missing = not np.isfinite(data.value).all()
    fig = plt.figure(figsize=(13, 4.5 if missing else 3.8), layout="constrained")
    gs = fig.add_gridspec(2 if missing else 1, 3, height_ratios=[1, .14] if missing else [1])
    axes, strips = [], []
    finite = data.loc[np.isfinite(data.value), "value"]
    extent = max(float(finite.abs().max()) * 1.18 if len(finite) else 0., 1. if metric == "BSC" else .005)
    for col, hemisphere in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, col], sharey=axes[0] if axes else None)
        axes.append(ax)
        for index, label in enumerate(series):
            g = data.loc[data.hemisphere.eq(hemisphere) & data.series.eq(label)].set_index("parameter").reindex(grid)
            color = COLORS[index]
            ax.plot(grid, g.value, "-", color=color, lw=1.8)
            for parameter, row in g.iterrows():
                if not np.isfinite(row.value): continue
                ax.plot(parameter, row.value, "o", color=color, mfc=color if row.eligible else "white", ms=6, mew=1.6)
                if row.selected: ax.plot(parameter, row.value, "*", color=color, mec="#222222", mew=.6, ms=13, zorder=5)
        ax.axhline(0., color="#555555", lw=1., ls="--", zorder=0)
        ax.set(title=hemisphere + (" VT" if hemisphere != "Pooled" else " mean"), ylim=(-extent, extent))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.1f}" if metric == "BSC" else f"{value:+.3f}"))
        ax.grid(axis="y", alpha=.18)
        if col == 0:
            baseline = " over anatomy" if method == "promises" else ""
            ax.set_ylabel(("BSC gain" + baseline + " (percentage points)") if metric == "BSC" else "Frobenius gain" + baseline + " (raw difference)")
        if missing:
            strip = fig.add_subplot(gs[1, col], sharex=ax)
            strips.append(strip)
            for index, label in enumerate(series):
                g = data.loc[data.hemisphere.eq(hemisphere) & data.series.eq(label) & ~np.isfinite(data.value)]
                strip.scatter(g.parameter, np.full(len(g), .35 if index == 0 else -.35), marker="x", s=25, color=COLORS[index])
            strip.set(ylim=(-1, 1), yticks=[])
            for spine in strip.spines.values(): spine.set_visible(False)
            if col == 0: strip.set_ylabel("not\nscored", rotation=0, fontsize=8, labelpad=23, va="center")
            ax.tick_params(labelbottom=False)
            xaxis = strip
        else:
            xaxis = ax
        xaxis.set_xlabel("κ" if method == "promises" else "SRM dimensionality K")
        if method == "promises":
            positive = [x for x in grid if x > 0]
            threshold = min(positive) if positive else .0001
            ax.set_xscale("symlog", linthresh=threshold)
            ax.set_xlim(-.10 * threshold, max(grid) * 1.35 if positive else threshold)
        xaxis.set_xticks(grid)
        xaxis.set_xticklabels([f"{x:g}" for x in grid], fontsize=9)
    handles = [Line2D([], [], color=COLORS[i], marker="o", label=label) for i, label in enumerate(series)]
    handles += [Line2D([], [], color="#555555", marker="*", ls="none", ms=11, label="Saved selection"),
                Line2D([], [], color="#555555", marker="o", mfc="white", ls="none", label="Ineligible / unconverged")]
    if missing: handles.append(Line2D([], [], color="#555555", marker="x", ls="none", label="Not scored (strip)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False, fontsize=9)
    buffer = StringIO(); fig.savefig(buffer, format="svg", bbox_inches="tight"); plt.close(fig)
    svg = buffer.getvalue(); return svg[svg.index('<svg'):]


def render(output, method):
    """Generate the view using saved compact results and the preserved report."""
    import matplotlib
    matplotlib.use("Agg")
    output = Path(output).expanduser().resolve()
    loader = {"srm": srm_data, "promises": promises_data}[method]
    points, frozen, grid, series, config, note = loader(output)
    with matplotlib.rc_context({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "validation-gains-v1",
                               "axes.spines.top": False, "axes.spines.right": False}):
        figures = [_plot(points, grid, series, metric, method) for metric in ["BSC", "Frobenius"]]
    title = ("SRM" if method == "srm" else "ProMises") + " · validation gains"
    summary_frame = pd.DataFrame(frozen)
    formats = {column: (lambda value: f"{value:+.5f}") for column in summary_frame if column.startswith("Frobenius")}
    summary = summary_frame.to_html(index=False, escape=True, na_rep="not available",
                                    float_format=lambda x: f"{x:+.3f}", formatters=formats)
    details = ("PCA-K is the existing shared reference-only, dimension-matched PCA baseline. Anatomy uses the original full VT representation. " if method == "srm" else "Both scaling conventions use their original configured anatomical baseline. ")
    document = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>' + title + '</title><style>'
        'body{max-width:1380px;margin:32px auto;padding:0 24px;font:15px/1.5 system-ui,sans-serif;color:#223746}h1,h2{line-height:1.25;margin:1.4em 0 .6em}'
        'figure{margin:18px 0 30px}svg{width:100%;height:auto;display:block}figcaption,.muted{font-size:13px;color:#526473}.scroll{overflow:auto}'
        'table{border-collapse:collapse;font-size:13px}td,th{padding:8px 10px;border-bottom:1px solid #ddd;text-align:left}.note{background:#edf3f7;padding:12px 16px}'
        'details{margin:24px 0}summary{cursor:pointer;font-weight:600;padding:12px;background:#edf3f7}.appendix{border-top:1px solid #ddd;padding-top:12px}'
        '</style></head><body><h1>' + title + '</h1><p class="note">Positive gains favor functional alignment. '
        'BSC gains are percentage points (100 × accuracy difference); Frobenius gains are raw differences. '
        'These are validation results used for selection, not independent final-test estimates.</p>'
        '<h2>Saved settings and gains</h2><p>' + html.escape(note) + '</p><div class="scroll">' + summary + '</div>'
        '<h2>Validation BSC gains</h2><figure>' + figures[0] + '</figure>'
        '<h2>Secondary Frobenius gains</h2><figure>' + figures[1] + '</figure>'
        '<p class="muted">' + details + 'Left/right means use saved paired participant gains. Pooled means first average both hemispheres within each matched participant, then average participants equally. '
        'Both hemispheres must be available; sample sizes are shown in the saved-settings summary. Stars identify saved choices, hollow points are ineligible, and crosses in separate strips denote missing scores—not zero gains. '
        'No confidence interval is inferred from the repeated candidates or hemispheres. Final-test data are not opened.</p>'
        + _appendix(output, method) + '</body></html>')
    destination = output / "report_gains.html"
    with atomic_file(destination) as stream: stream.write(document.encode())
    return destination
