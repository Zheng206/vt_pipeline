"""Compare validation results across calibration fractions (25/50/100% of runs 01-02).

Reads the stage-06 summary tables of each fraction and writes, in one folder:
  fraction_gains.csv               each method vs its baseline, per fraction/hemisphere
  fraction_promises_vs_methods.csv ProMises minus every other method, per fraction
  fraction_gains.png               the gains as a figure (rows: hemisphere, columns: metric)
  index.html                       figure + tables
Only unseen-movie scores (runs 03-04), pooled across the two runs, are compared.
"""
import html
import json
from pathlib import Path
import matplotlib

import numpy as np
import pandas as pd

PHASE = "unseen_movie"
METRICS = [
    ("ISC", 1, "Inter-subject correlation", "change in mean r"),
    ("BSC", 100, "Segment retrieval", "change in accuracy (pp)"),
    ("Frobenius", 1, "Pattern agreement", "change in agreement"),
]
# One blue, light to dark = less to more calibration data (validated ordinal ramp).
RAMP = ["#86b6ef", "#2a78d6", "#104281"]
MARKERS = ["^", "s", "o"]
INK, INK2, GRID = "#1f2a33", "#5b6670", "#e3e7ea"


def method_order(methods):
    full = [m for m in ["GPA", "HA", "HA_rigid", "ProMises"] if m in methods]
    others = sorted(m for m in methods if m not in full and not m.startswith("SRM"))
    k = lambda m: int(m.split("K")[-1]) if m.split("K")[-1].isdigit() else 10**6
    srm = sorted((m for m in methods if m.startswith("SRM")), key=k)
    return full + others + srm


def label(method):
    return method.replace("HA_rigid", "HA rigid").replace("_K", " K").replace("_", " ")


def read(sources):
    gains, versus = [], []
    for fraction, source in sorted(sources.items()):
        for hemi in ["L", "R"]:
            s = pd.read_csv(source / hemi / "summary.csv", dtype={"scope": str})
            s = s.loc[s.phase.eq(PHASE) & s.scope.eq("pooled")].copy()
            s["fraction"], s["hemisphere"] = fraction, hemi
            gains.append(s)
            p = pd.read_csv(source / hemi / "promises_vs_methods.csv", dtype={"scope": str})
            p = p.loc[p.phase.eq(PHASE) & p.scope.eq("pooled")].copy()
            p["fraction"], p["hemisphere"] = fraction, hemi
            versus.append(p)
    keep = [
        "hemisphere", "fraction", "method", "baseline", "metric", "n_valid_participants",
        "anat_mean", "functional_mean", "mean_improvement", "ci_low", "ci_high",
    ]
    gains = pd.concat(gains, ignore_index=True)[keep]
    versus = pd.concat(versus, ignore_index=True)[
        ["hemisphere", "fraction", "metric", "comparison", "n_valid_participants",
         "mean_gain", "ci_low", "ci_high"]
    ]
    return gains, versus


@matplotlib.rc_context(rc={"figure.autolayout": False, "figure.constrained_layout.use": False, "savefig.bbox": None})
def figure(gains, path, n_val, n_ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = method_order(gains.method.unique())
    fractions = sorted(gains.fraction.unique())
    offsets = np.linspace(-0.24, 0.24, len(fractions)) if len(fractions) > 1 else [0.0]
    fig, axes = plt.subplots(
        2, len(METRICS), figsize=(15, 2.6 + 0.62 * len(methods)), sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.80, bottom=0.08, hspace=0.34, wspace=0.1)
    y = {m: i for i, m in enumerate(methods)}
    for r, hemi in enumerate(["L", "R"]):
        for c, (metric, scale, title, xlabel) in enumerate(METRICS):
            ax = axes[r][c]
            rows = gains.loc[gains.hemisphere.eq(hemi) & gains.metric.eq(metric)]
            ax.axvline(0, color=INK2, lw=1, zorder=1)
            for i, fraction in enumerate(fractions):
                f = rows.loc[rows.fraction.eq(fraction) & rows.method.isin(methods)]
                if f.empty:
                    continue
                yy = f.method.map(y).to_numpy() + offsets[i]
                mid = f.mean_improvement.to_numpy() * scale
                lo = mid - f.ci_low.to_numpy() * scale
                hi = f.ci_high.to_numpy() * scale - mid
                ax.errorbar(
                    mid, yy, xerr=[lo, hi], fmt="none", ecolor=RAMP[i], elinewidth=2,
                    capsize=0, zorder=2,
                )
                ax.plot(
                    mid, yy, MARKERS[i], ms=9 if MARKERS[i] == "^" else 8, color=RAMP[i], mec="white", mew=1.5,
                    linestyle="none", zorder=3, label=f"{fraction:.0%} of runs 01-02",
                )
            ax.set_yticks(range(len(methods)))
            ax.set_yticklabels([label(m) for m in methods], color=INK)
            ax.set_ylim(len(methods) - 0.5, -0.5)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK2)
            ax.set_title(
                f"{title} · {'left' if hemi == 'L' else 'right'} VT",
                loc="left", fontsize=11.5, fontweight="bold", color=INK,
            )
            ax.set_xlabel(xlabel, color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.text(0.12, 0.975, "Does alignment's advantage over its baseline grow with calibration data?",
             fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(
        0.12, 0.94,
        f"Unseen movies (runs 03-04). Points: mean paired change vs baseline (anatomical, or PCA with the "
        f"same K for SRM) across {n_val} validation participants.\nBars: 95% bootstrap intervals, "
        f"conditional on the {n_ref} fixed references. Right of 0 favours alignment.",
        fontsize=9.5, color=INK2, va="top", linespacing=1.5,
    )
    fig.legend(handles, labels, loc="upper left", ncol=len(fractions), frameon=False,
               bbox_to_anchor=(0.115, 0.885), handletextpad=0.4, columnspacing=1.6)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def cell(row, scale):
    return (
        f"{row.mean_improvement * scale:+.3f} "
        f"[{row.ci_low * scale:+.3f}, {row.ci_high * scale:+.3f}]"
    )


def compare(sources, output):
    """sources: {fraction (float): stage-06 output folder}."""
    output = Path(output)
    if output.exists():
        import shutil

        shutil.rmtree(output)
    output.mkdir(parents=True)
    gains, versus = read(sources)
    gains.to_csv(output / "fraction_gains.csv", index=False)
    versus.to_csv(output / "fraction_promises_vs_methods.csv", index=False)
    first = json.loads((sources[min(sources)] / "L" / "manifest.json").read_text())
    meta = json.loads((sources[min(sources)] / "vt_manifest.json").read_text())
    n_ref, n_val = len(first["fixed_references"]), len(meta["evaluation_ids"])
    figure(gains, output / "fraction_gains.png", n_val, n_ref)

    body = []
    methods = method_order(gains.method.unique())
    for metric, scale, title, xlabel in METRICS:
        rows = gains.loc[gains.metric.eq(metric)].copy()
        rows["text"] = [cell(r, scale) for r in rows.itertuples()]
        table = rows.pivot_table(
            index="method", columns=["hemisphere", "fraction"], values="text", aggfunc="first"
        ).reindex([m for m in methods if m in set(rows.method)])
        table.columns = [f"{h} {f:.0%}" for h, f in table.columns]
        table.index = [label(m) for m in table.index]
        body.append(f"<h2>{html.escape(title)}: {html.escape(xlabel)} vs baseline</h2>")
        body.append(table.to_html(na_rep="", escape=True))
    rows = versus.loc[versus.metric.isin([m for m, *_ in METRICS])].copy()
    scale = rows.metric.map({m: s for m, s, *_ in METRICS})
    rows["text"] = [
        f"{g * k:+.3f} [{lo * k:+.3f}, {hi * k:+.3f}]"
        for g, lo, hi, k in zip(rows.mean_gain, rows.ci_low, rows.ci_high, scale)
    ]
    table = rows.pivot_table(
        index=["metric", "comparison"], columns=["hemisphere", "fraction"],
        values="text", aggfunc="first",
    )
    table.columns = [f"{h} {f:.0%}" for h, f in table.columns]
    body.append("<h2>ProMises minus each method (BSC in percentage points)</h2>")
    body.append(table.to_html(na_rep="", escape=True))
    page = (
        '<!doctype html><html><meta charset="utf-8"><title>Calibration fractions</title>'
        "<style>body{max-width:1300px;margin:35px auto;font:15px system-ui;line-height:1.5;"
        "color:#222}table{border-collapse:collapse;font-size:12px;margin-bottom:24px}"
        "th,td{padding:5px 9px;border-bottom:1px solid #ddd;text-align:right}"
        "img{max-width:100%}</style>"
        "<h1>Validation across calibration fractions</h1>"
        f"<p>Alignment fitted on {', '.join(f'{f:.0%}' for f in sorted(sources))} of runs 01-02 "
        f"(the first part of each run), scored on runs 03-04. {n_ref} references, {n_val} "
        "validation participants. Cells: mean change [95% bootstrap interval]; "
        "SRM is compared with PCA of the same K, other methods with anatomical alignment. "
        "Per-fraction reports are in the fraction-* folders next to this one.</p>"
        '<img src="fraction_gains.png">' + "".join(body) + "</html>"
    )
    (output / "index.html").write_text(page)
    return {"fractions": sorted(sources), "output": str(output)}
