"""Plot the supplied VT validation exports without refitting or changing results.

Usage: python plot_validation_results.py --input <validation folder> --output <new folder> [--label "BSC: >=16/20 references"]
Dependencies: numpy, pandas, matplotlib, reportlab.
"""
import argparse
import base64
import hashlib
import html
import json
import shutil
import zipfile
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

METHODS = [
    "GPA",
    "HA",
    "HA_rigid",
    "SRM_K10",
    "SRM_K20",
    "SRM_K40",
    "SRM_K80",
    "SRM_K120",
]
LABELS = ["GPA", "HA", "HA rigid", "SRM 10", "SRM 20", "SRM 40", "SRM 80", "SRM 120"]
COLORS = {"L": "#216b9a", "R": "#c16b31"}
INK, GREY, TEAL = ("#23394a", "#9ca9b2", "#237f76")


# Cohort sizes, filled in by main() from the evaluation manifests.
N_REF, N_VAL = 20, 15
FRACTION = 1.0


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def sha(path):
    d = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""):
            d.update(b)
    return d.hexdigest()


def read_data(root):
    required = ["participant_metrics", "summary", "bsc_predictions"]
    data = {name: [] for name in required + ["evaluation_times"]}
    manifests = {}
    for hemi in ["L", "R"]:
        manifests[hemi] = json.loads((root / hemi / "manifest.json").read_text())
        for name in data:
            ext = ".csv" if name in ["participant_metrics", "summary"] else ".csv.gz"
            path = root / hemi / (name + ext)
            if name == "evaluation_times" and (not path.exists()):
                continue
            table = pd.read_csv(path, dtype={"scope": str, "run": str})
            table["hemisphere"] = hemi
            data[name].append(table)
    out = {k: pd.concat(v, ignore_index=True) for k, v in data.items() if v}
    if "evaluation_times" not in out:
        out["evaluation_times"] = times_from_predictions(out["bsc_predictions"])
        print(
            "Note: evaluation_times.csv.gz not found; clip window counts rebuilt from bsc_predictions (clips shorter than one window are not listed).",
            flush=True,
        )
    return (out, manifests)


def times_from_predictions(b):
    """One row per hemisphere/method/phase/clip with grid_frames = windows x 39 (a lower bound)."""
    stop = "stop_index_exclusive" if "stop_index_exclusive" in b else None
    g = b.loc[b.variant.eq("primary")].groupby(
        ["hemisphere", "method", "phase", "run", "movie"], sort=False
    )
    t = (
        (g.stop_index_exclusive.max() if stop else (g.query_segment.max() + 1) * 39)
        .rename("grid_frames")
        .reset_index()
    )
    t["grid_frames"] = t.grid_frames.astype(int)
    return t


def audit(data, manifests, meta):
    p, s, b = [data[k] for k in ["participant_metrics", "summary", "bsc_predictions"]]
    keys = ["hemisphere", "method", "phase", "scope", "metric"]
    check(
        not p.duplicated(keys + ["participant_id"]).any(), "Duplicate participant score"
    )
    check(not s.duplicated(keys).any(), "Duplicate summary score")
    checks, max_ci_error = ([], 0.0)
    for h, m in manifests.items():
        check(m["status"] == "complete", "Incomplete hemisphere")
        check(
            set(m["fixed_references"]).isdisjoint(m["evaluation_ids"]),
            "Overlapping participant roles",
        )
        check(
            m["evaluation_ids"] == meta["evaluation_ids"], "Evaluation cohort mismatch"
        )
        check(
            set(p.loc[p.hemisphere.eq(h), "participant_id"])
            == set(meta["evaluation_ids"]),
            "Unexpected score cohort",
        )
    for row in s.itertuples(index=False):
        mask = np.ones(len(p), dtype=bool)
        for key in keys:
            mask &= p[key].eq(getattr(row, key)).to_numpy()
        g = p.loc[mask].sort_values("participant_id")
        good = g.loc[np.isfinite(g.anat) & np.isfinite(g.functional)]
        check(
            len(g) == row.n_participants and len(good) == row.n_valid_participants,
            "Summary participant counts disagree",
        )
        if len(good):
            delta = (good.functional - good.anat).to_numpy()
            check(
                np.isclose(good.anat.mean(), row.anat_mean, atol=1e-12),
                "Baseline summary mismatch",
            )
            check(
                np.isclose(good.functional.mean(), row.functional_mean, atol=1e-12),
                "Functional summary mismatch",
            )
            check(
                np.isclose(delta.mean(), row.mean_improvement, atol=1e-12),
                "Paired gain summary mismatch",
            )
            ix = np.random.default_rng(42).integers(
                0, len(delta), (int(row.bootstrap_draws), len(delta))
            )
            ci = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975], method="linear")
            err = float(np.max(np.abs(ci - [row.ci_low, row.ci_high])))
            max_ci_error = max(max_ci_error, err)
            check(err < 1e-10, "Exported bootstrap interval did not reproduce")
    mask_cols = [
        "participant_id",
        "run",
        "movie",
        "variant",
        "query_segment",
        "query_valid",
        "valid",
        "candidate_ids",
    ]
    sort_cols = mask_cols[:5]
    for h in ["L", "R"]:
        master = (
            b.loc[b.hemisphere.eq(h) & b.method.eq("GPA"), mask_cols]
            .sort_values(sort_cols)
            .reset_index(drop=True)
        )
        for method in METHODS:
            other = (
                b.loc[b.hemisphere.eq(h) & b.method.eq(method), mask_cols]
                .sort_values(sort_cols)
                .reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(master, other)
            for phase in ["training", "unseen_movie"]:
                for sid in meta["evaluation_ids"]:
                    q = b.loc[
                        b.hemisphere.eq(h)
                        & b.method.eq(method)
                        & b.phase.eq(phase)
                        & b.participant_id.eq(sid)
                        & b.variant.eq("primary")
                        & b.valid
                    ]
                    score = p.loc[
                        p.hemisphere.eq(h)
                        & p.method.eq(method)
                        & p.phase.eq(phase)
                        & p.participant_id.eq(sid)
                        & p.metric.eq("BSC")
                        & p.scope.eq("pooled")
                    ].iloc[0]
                    check(len(q) == score.n_queries, "BSC query count mismatch")
                    if len(q):
                        check(
                            np.isclose(q.correct_anat.mean(), score.anat),
                            "BSC baseline accuracy mismatch",
                        )
                        check(
                            np.isclose(q.correct_functional.mean(), score.functional),
                            "BSC functional accuracy mismatch",
                        )
                        check(
                            np.isclose((1 / q.n_candidates).mean(), score.chance),
                            "BSC chance mismatch",
                        )
    checks += [
        "Summary means and paired gains reproduce from participant scores",
        "All finite exported 95% participant-bootstrap intervals reproduce",
        "Primary BSC accuracy, query counts and chance reproduce from prediction rows",
        "Query validity and candidate sets are identical across all configured methods within each hemisphere",
        f"{N_VAL} validation IDs match manifests and are disjoint from {N_REF} reference IDs",
    ]
    return {
        "status": "passed",
        "checks": checks,
        "maximum_bootstrap_CI_error": max_ci_error,
        "not_checked": [
            "Raw BOLD, nuisance processing, fitted maps, event clocks, or source segment plan: not included in archive",
            "Model immutability is reported by manifests; model files are not included",
        ],
    }


BLUE, ORANGE = ("#2a78d6", "#eb6834")
HEMI_COLOR = {"L": BLUE, "R": ORANGE}
HEMI_MARK = {"L": "o", "R": "D"}
HEMI_NAME = {"L": "Left VT", "R": "Right VT"}
INK, INK2, MUTED, GRID, FAVOR = ("#1f2a33", "#52606b", "#8a96a0", "#e6eaed", "#f3f7f4")
GROUPS = [
    ("Full-vertex alignment  ·  vs anatomical", METHODS[:3]),
    ("Shared response model  ·  vs PCA with same K", METHODS[3:]),
]
PHASE = "unseen_movie"


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelcolor": INK2,
            "axes.labelsize": 10,
            "xtick.color": INK2,
            "ytick.color": INK,
            "axes.edgecolor": "#b9c2c9",
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
        }
    )


def finish(fig, out, stem, title, subtitle, footer):
    fig.text(0.05, 0.965, title, fontsize=17, fontweight="bold", color=INK, va="top", wrap=True)
    fig.text(0.05, 0.915, subtitle, fontsize=11, color=INK2, va="top", wrap=True)
    fig.text(0.05, 0.02, footer, fontsize=8.5, color=MUTED, va="bottom", wrap=True)
    fig.savefig(out / (stem + ".png"), dpi=180, facecolor="white")
    from ._storage import figure_formats
    if "svg" in figure_formats("png", ("svg",)):
        fig.savefig(out / (stem + ".svg"), facecolor="white")
    plt.close(fig)


def method_axis(ax, labels=True):
    """Methods top-to-bottom with a gap and a header between the two families."""
    pos, ticks, names = ({}, [], [])
    y = 0.0
    for g, (header, methods) in enumerate(GROUPS):
        if labels:
            ax.text(
                0.01,
                y + 0.08,
                header,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=9,
                color=MUTED,
                fontweight="bold",
                zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.5),
            )
        y += 0.55
        for m in methods:
            pos[m] = y
            ticks.append(y)
            names.append(LABELS[METHODS.index(m)])
            y += 1
        y += 0.35
    ax.set_yticks(ticks, names if labels else [""] * len(ticks))
    ax.set_ylim(y - 0.6, -0.4)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return pos


def favor_band(ax, text=True):
    lo, hi = ax.get_xlim()
    ax.axvspan(0, hi, color=FAVOR, zorder=0)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    ax.set_xlim(lo, hi)
    if text:
        ax.text(
            hi,
            1.0,
            "favours alignment →",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#4d7a5a",
        )


def gain_points(ax, rows, pos, scale=1.0):
    """Paired mean ± 95% CI; filled marker when the CI excludes zero."""
    for h, dy in [("L", -0.17), ("R", 0.17)]:
        d = rows.loc[rows.hemisphere.eq(h)].set_index("method")
        for m, y in pos.items():
            if m not in d.index or not np.isfinite(d.loc[m, "mean_improvement"]):
                continue
            x, lo, hi = (
                d.loc[m, k] * scale for k in ["mean_improvement", "ci_low", "ci_high"]
            )
            excl = lo > 0 or hi < 0
            ax.plot(
                [lo, hi],
                [y + dy] * 2,
                color=HEMI_COLOR[h],
                lw=1.8,
                solid_capstyle="round",
                zorder=2,
            )
            ax.plot(
                x,
                y + dy,
                HEMI_MARK[h],
                ms=7 if h == "L" else 6.3,
                mew=1.6,
                zorder=3,
                mec=HEMI_COLOR[h],
                mfc=HEMI_COLOR[h] if excl else "white",
            )


def symmetric_limits(values, floor, step):
    v = np.nanmax(np.abs(np.asarray(values, float))) if len(values) else floor
    return max(floor, float(np.ceil(v / step) * step))


def hemi_legend(fig, y=0.865, filled_note=True):
    h = [
        Line2D(
            [],
            [],
            marker=HEMI_MARK[k],
            color=HEMI_COLOR[k],
            mfc=HEMI_COLOR[k],
            ls="-",
            lw=1.8,
            label=HEMI_NAME[k],
        )
        for k in "LR"
    ]
    if filled_note:
        h += [
            Line2D(
                [],
                [],
                marker="o",
                color=INK2,
                mfc=INK2,
                ls="",
                label="95% CI excludes 0",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color=INK2,
                mfc="white",
                ls="",
                label="95% CI includes 0",
            ),
        ]
    fig.legend(
        handles=h,
        loc="upper left",
        bbox_to_anchor=(0.05, y),
        ncol=len(h),
        columnspacing=1.6,
    )


def configure_methods(summary):
    """Use every method present in the results; group by baseline (anatomical vs PCA)."""
    global METHODS, LABELS, GROUPS
    preferred = ["GPA", "HA", "HA_rigid"]
    rows = summary[["method", "baseline"]].drop_duplicates()
    full = [
        m for m in rows.loc[~rows.baseline.astype(str).str.startswith("PCA"), "method"]
    ]
    srm = [
        m for m in rows.loc[rows.baseline.astype(str).str.startswith("PCA"), "method"]
    ]
    full = [m for m in preferred if m in full] + sorted(
        (m for m in full if m not in preferred)
    )
    k = lambda m: int(m.split("K")[-1]) if m.split("K")[-1].isdigit() else 10 ** 6
    srm = sorted(srm, key=lambda m: (m.split("_K")[0], k(m)))
    METHODS = full + srm
    LABELS = [
        m.replace("HA_rigid", "HA rigid").replace("_K", " ").replace("_", " ")
        for m in METHODS
    ]
    GROUPS = [
        g
        for g in [
            ("Full-vertex alignment  ·  vs anatomical", full),
            ("Shared response model  ·  vs PCA with same K", srm),
        ]
        if g[1]
    ]
    return METHODS


def retrieval_rows(data):
    b = data["bsc_predictions"]
    b = b.loc[b.phase.eq(PHASE) & b.variant.eq("primary")].copy()
    b["clip"] = b.movie.str.extract("content-([^.]+)")[0].fillna(b.movie)
    return b


def retrieval_stats(data):
    b = retrieval_rows(data)
    clips_total = (
        data["evaluation_times"].loc[lambda d: d.phase.eq(PHASE), "movie"].nunique()
    )

    def summarize(one):
        good = one.loc[one.valid]
        per = good.groupby(["hemisphere", "participant_id"]).size()
        return {
            "test_valid": int(one.valid.sum()),
            "test_total": len(one),
            "q_lo": int(per.min()) if len(per) else 0,
            "q_hi": int(per.max()) if len(per) else 0,
            "c_lo": int(good.n_candidates.min()) if len(good) else 0,
            "c_hi": int(good.n_candidates.max()) if len(good) else 0,
            "clips": int(good.movie.nunique()),
            "clips_total": int(clips_total),
            "mean_chance": float((1 / good.n_candidates).mean())
            if len(good)
            else float("nan"),
        }

    one = b.loc[b.method.eq("GPA")]
    result = summarize(one)
    result["by_hemisphere"] = {
        h: summarize(one.loc[one.hemisphere.eq(h)]) for h in ["L", "R"]
    }
    return result


def span(lo, hi):
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def heatmap(ax, mat, lim, xlabels, ylabels, fmt="{:+.0f}"):
    im = ax.imshow(
        mat,
        aspect="auto",
        cmap="RdBu",
        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
    )
    ax.set_xticks(range(mat.shape[1]), xlabels)
    ax.set_yticks(range(mat.shape[0]), ylabels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(mat.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(mat.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    ax.axhline(len(GROUPS[0][1]) - 0.5, color="white", lw=5) if len(
        GROUPS
    ) > 1 else None
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if abs(v) > 0.55 * lim else INK,
                )
    return im


@matplotlib.rc_context(rc={"figure.autolayout": False, "figure.constrained_layout.use": False, "savefig.bbox": None})
def make_figures(data, out, label=""):
    # Fixed header/footer bands and manually positioned colorbars must not be
    # rearranged by an automatic layout engine inherited from the QC stage.
    setup_style()
    s = data["summary"].loc[lambda d: d.scope.eq("pooled")]
    p = data["participant_metrics"]
    st = retrieval_stats(data)
    tag = "  ·  " + label if label else ""
    base_note = "Full-vertex methods are compared with anatomical alignment; each SRM K with a reference-only PCA of the same K."
    stems = []
    specs = [
        ("ISC", 1, "Inter-subject correlation", "Change in mean feature-wise r", 0.02),
        ("BSC", 100, "Segment retrieval", "Change in accuracy (percentage points)", 5),
        (
            "Frobenius",
            1,
            "Pattern agreement (Frobenius)",
            "Change in normalized agreement",
            0.01,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2 + 0.42 * len(METHODS)))
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.17, top=0.74, wspace=0.12)
    for j, (metric, scale, title, xlabel, step) in enumerate(specs):
        rows = s.loc[s.metric.eq(metric) & s.phase.eq(PHASE)]
        pos = method_axis(axes[j], labels=j == 0)
        gain_points(axes[j], rows, pos, scale)
        lim = symmetric_limits(
            rows[["ci_low", "ci_high"]].to_numpy().ravel() * scale, step, step
        )
        axes[j].set_xlim(-lim * 1.05, lim * 1.05)
        favor_band(axes[j])
        axes[j].set(title=title, xlabel=xlabel)
    hemi_legend(fig)
    stem = "01_main_result"
    finish(
        fig,
        out,
        stem,
        "Unseen movies: does functional alignment beat its baseline?",
        f"Points are mean paired change across {N_VAL} validation participants; bars are 95% participant-bootstrap intervals.",
        base_note
        + tag
        + f"\nCalibrated on runs 01–02, scored on runs 03–04 (new clips). Intervals are unadjusted for the number of comparisons and conditional on the fixed {N_REF} references.",
    )
    stems.append(stem)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4))
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.17, top=0.74, wspace=0.12)
    for j, (phase, title, xlabel) in enumerate(
        [
            (
                "training",
                "Calibration movies (data used to fit the maps)",
                "Change in agreement",
            ),
            (PHASE, "Unseen movies (new clips)", "Change in agreement"),
        ]
    ):
        rows = s.loc[s.metric.eq("Frobenius") & s.phase.eq(phase)]
        pos = method_axis(axes[j], labels=j == 0)
        gain_points(axes[j], rows, pos)
        vals = rows[["ci_low", "ci_high"]].to_numpy().ravel()
        if j == 0:
            axes[j].set_xlim(min(-0.02, np.nanmin(vals) * 1.1), np.nanmax(vals) * 1.1)
        else:
            lim = symmetric_limits(vals, 0.01, 0.01)
            axes[j].set_xlim(-lim * 1.05, lim * 1.05)
        favor_band(axes[j], text=j == 1)
        axes[j].set(title=title, xlabel=xlabel)
    hemi_legend(fig)
    stem = "02_fit_vs_transfer"
    finish(
        fig,
        out,
        stem,
        "Large gains on calibration data shrink on unseen movies",
        "Same maps, same participants, same metric (Frobenius pattern agreement). Note the different horizontal scales.",
        "The left panel scores the frames the maps were fitted on, so it measures fit, not generalization."
        + tag,
    )
    stems.append(stem)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4), sharex=True)
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.17, top=0.76, wspace=0.12)
    for j, h in enumerate("LR"):
        chance = st["by_hemisphere"][h]["mean_chance"] * 100
        d = s.loc[
            s.metric.eq("BSC") & s.phase.eq(PHASE) & s.hemisphere.eq(h)
        ].set_index("method")
        pos = method_axis(axes[j], labels=j == 0)
        for m, y in pos.items():
            if m not in d.index:
                continue
            a, f = (d.loc[m, "anat_mean"] * 100, d.loc[m, "functional_mean"] * 100)
            axes[j].plot(
                [a, f], [y, y], color="#c5ced5", lw=3, solid_capstyle="round", zorder=1
            )
            axes[j].plot(a, y, "o", ms=8, mfc="white", mec=INK2, mew=1.6, zorder=2)
            axes[j].plot(f, y, HEMI_MARK[h], ms=8, color=HEMI_COLOR[h], zorder=3)
        axes[j].axvline(chance, color=MUTED, ls=(0, (2, 2)), lw=1.2)
        axes[j].text(
            chance + 0.8,
            1.0,
            f"chance {chance:.0f}%",
            transform=axes[j].get_xaxis_transform(),
            fontsize=9,
            color=MUTED,
            va="bottom",
        )
        axes[j].set(
            xlim=(0, 100), title=HEMI_NAME[h], xlabel="Mean retrieval accuracy (%)"
        )
    leg = [
        Line2D(
            [], [], marker="o", mfc="white", mec=INK2, ls="", ms=8, label="Baseline"
        ),
        Line2D([], [], marker="o", color=BLUE, ls="", ms=8, label="Aligned (left)"),
        Line2D([], [], marker="D", color=ORANGE, ls="", ms=7, label="Aligned (right)"),
    ]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.05, 0.865), ncol=3)
    stem = "03_retrieval_accuracy"
    finish(
        fig,
        out,
        stem,
        "Segment retrieval: accuracy against chance",
        f"Which 18-s window of a clip a participant is watching, matched against the reference group. {span(st['q_lo'], st['q_hi'])} queries per participant; {span(st['c_lo'], st['c_hi'])} candidates per query.",
        base_note
        + tag
        + "\nChance differs by clip (it is 1 / number of candidate windows); the line shows the mean. Paired uncertainty for the change is in figure 1.",
    )
    stems.append(stem)
    b = retrieval_rows(data)
    good = b.loc[b.valid]
    clips = (
        good.loc[good.hemisphere.eq("L") & good.method.eq("GPA")]
        .groupby("clip")
        .agg(n=("valid", "size"), chance=("n_candidates", lambda x: (1 / x).mean()))
        .sort_values("n", ascending=False)
    )
    by = good.groupby(["hemisphere", "method", "clip"]).agg(
        base=("correct_anat", "mean"), al=("correct_functional", "mean")
    )
    by["gain"] = (by.al - by.base) * 100
    mats = {
        h: np.array(
            [[by.gain.get((h, m, c), np.nan) for c in clips.index] for m in METHODS]
        )
        for h in "LR"
    }
    lim = symmetric_limits(np.concatenate([m.ravel() for m in mats.values()]), 10, 5)
    xl = [
        f"{c}\n{int(r.n)} queries\nchance {r.chance:.0%}" for c, r in clips.iterrows()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4))
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.2, top=0.78, wspace=0.08)
    for j, h in enumerate("LR"):
        im = heatmap(
            axes[j], mats[h], lim, xl, LABELS if j == 0 else [""] * len(LABELS)
        )
        axes[j].set_title(HEMI_NAME[h])
        axes[j].tick_params(axis="x", labelsize=8.5)
    cax = fig.add_axes([0.935, 0.3, 0.012, 0.4])
    fig.colorbar(im, cax=cax, label="Accuracy change (pp)")
    stem = "04_retrieval_by_clip"
    finish(
        fig,
        out,
        stem,
        "Segment retrieval: change by test clip",
        "Columns are ordered by number of queries. Clips with few candidates sit near ceiling and cannot show much change.",
        "Values pool all validation participants (query-level, not a participant bootstrap); with ~100 queries a clip can move about ±5 points by chance."
        + tag,
    )
    stems.append(stem)
    pp = p.loc[p.metric.eq("BSC") & p.phase.eq(PHASE) & p.scope.eq("pooled")].copy()
    pp["gain"] = (pp.functional - pp.anat) * 100
    people = sorted(pp.participant_id.unique())
    mats = {
        h: pp.loc[pp.hemisphere.eq(h)]
        .pivot(index="method", columns="participant_id", values="gain")
        .reindex(index=METHODS, columns=people)
        .to_numpy()
        for h in "LR"
    }
    lim = symmetric_limits(np.concatenate([m.ravel() for m in mats.values()]), 10, 5)
    fig, axes = plt.subplots(2, 1, figsize=(15, 4.0 + 0.7 * len(METHODS)))
    fig.subplots_adjust(left=0.09, right=0.9, bottom=0.12, top=0.82, hspace=0.32)
    for i, h in enumerate("LR"):
        im = heatmap(
            axes[i], mats[h], lim, [x.removeprefix("sub-") for x in people], LABELS
        )
        axes[i].set_title(HEMI_NAME[h])
    cax = fig.add_axes([0.925, 0.3, 0.012, 0.4])
    fig.colorbar(im, cax=cax, label="Accuracy change (pp)")
    stem = "05_retrieval_by_participant"
    finish(
        fig,
        out,
        stem,
        "Segment retrieval: change by participant",
        f"Each cell is one participant's aligned minus baseline accuracy. One changed answer moves a score by about {100 / max(st['q_hi'], 1):.1f}–{100 / max(st['q_lo'], 1):.1f} points.",
        "Blue favours alignment. All methods and participants are shown; nothing is selected."
        + tag,
    )
    stems.append(stem)
    left_st = st["by_hemisphere"]["L"]
    one = b.loc[b.hemisphere.eq("L") & b.method.eq("GPA")]
    grid = (
        data["evaluation_times"]
        .loc[lambda d: d.phase.eq(PHASE) & d.hemisphere.eq("L") & d.method.eq("GPA")]
        .groupby("movie", sort=False)
        .grid_frames.first()
    )
    n_people = one.participant_id.nunique() or 1
    rows = []
    for movie, frames in grid.items():
        c = one.loc[one.movie.eq(movie)]
        name = str(movie).split("content-")[-1].removesuffix(".mp4")
        ch = (1 / c.loc[c.valid, "n_candidates"]).mean() if c.valid.any() else np.nan
        rows.append((name, int(frames // 39), c.valid.sum() / n_people, ch))
    rows.sort(key=lambda r: -r[1])
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.2, top=0.76, wspace=0.3)
    ax = axes[0]
    y = np.arange(len(rows))
    ax.barh(
        y, [r[1] for r in rows], color="#e3e8ec", height=0.62, label="Windows in clip"
    )
    ax.barh(
        y,
        [r[2] for r in rows],
        color=BLUE,
        height=0.62,
        label="Usable (mean per participant)",
    )
    for k, (name, w, u, ch) in enumerate(rows):
        note = (
            "shorter than one window"
            if w == 0
            else f"{u:.1f} / {w}   ·   chance {ch:.0%}"
        )
        ax.text(max(w, u) + 0.3, k, note, va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max((r[1] for r in rows)) * 1.55 + 1)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set(title="Usable 39-frame windows per test clip", xlabel="Windows")
    ax.legend(loc="lower right")
    ax = axes[1]
    per = one.loc[one.valid].groupby("participant_id").size().reindex(people).fillna(0)
    ax.bar(range(len(per)), per.values, color=BLUE, width=0.7)
    maxq = int(sum((r[1] for r in rows if r[1] >= 2)))
    ax.axhline(maxq, color=MUTED, ls=(0, (2, 2)), lw=1.2)
    ax.text(
        -0.5,
        maxq * 1.03,
        f"maximum possible: {maxq}",
        ha="left",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )
    ax.set_xticks(
        range(len(per)),
        [x.removeprefix("sub-") for x in per.index],
        rotation=45,
        ha="right",
    )
    ax.set(
        ylim=(0, maxq * 1.2),
        title="Usable queries per participant",
        ylabel="Queries",
        xlabel="Validation participant",
    )
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    stem = "06_retrieval_data"
    finish(
        fig,
        out,
        stem,
        "What the retrieval scores are based on",
        f"{left_st['test_valid']} of {left_st['test_total']} possible test queries usable ({left_st['test_valid'] / max(left_st['test_total'], 1):.0%}), from {left_st['clips']} of {left_st['clips_total']} test clips. Left hemisphere shown; methods are paired within each hemisphere. See tables for right coverage.",
        "Matching is within each clip, so a clip with N usable windows gives N candidates (chance 1/N). Query records share stimuli and are not independent observations."
        + tag,
    )
    stems.append(stem)
    return (stems, st)


def build_pdf(out, stems, label=""):
    dest = out / "VT_validation_figures.pdf"
    c = canvas.Canvas(str(dest), pagesize=(1080, 720))
    c.setTitle("VT functional alignment - validation figures")
    for i, stem in enumerate(stems, 1):
        image = ImageReader(str(out / (stem + ".png")))
        w, h = image.getSize()
        scale = min(1040 / w, 660 / h)
        c.drawImage(
            image,
            (1080 - w * scale) / 2,
            40 + (660 - h * scale) / 2,
            width=w * scale,
            height=h * scale,
        )
        c.setFont("Helvetica", 8)
        c.setFillColorRGB(0.35, 0.4, 0.45)
        c.drawString(
            25,
            18,
            f"Validation only | {FRACTION:.0%} calibration | {N_VAL} participants | fixed reference group"
            + (" | " + label if label else ""),
        )
        c.drawRightString(1055, 18, f"{i} / {len(stems)}")
        c.showPage()
    c.save()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--label",
        default="",
        help='Short tag added to every footer, e.g. "BSC: >=16/20 references"',
    )
    args = ap.parse_args()
    bundle = args.output.parent / (args.output.name + "_visualizations.zip")
    if bundle.exists():
        bundle.unlink()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    data, manifests = read_data(args.input)
    meta = json.loads((args.input / "vt_manifest.json").read_text())
    global N_REF, N_VAL
    N_REF = len(manifests["L"]["fixed_references"])
    N_VAL = len(meta["evaluation_ids"])
    check(
        meta["participant_split"] == "validation",
        "These figures are written for validation results",
    )
    global FRACTION
    FRACTION = float(meta["calibration_fraction"])
    print("Methods found:", configure_methods(data["summary"]), flush=True)
    result = audit(data, manifests, meta)
    stems, stats = make_figures(data, args.output, args.label)
    build_pdf(args.output, stems, args.label)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "retrieval_coverage.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    shutil.copy2(__file__, args.output / "plot_validation_results.py")
    provenance = {
        "source_files": sorted(
            str(p.relative_to(args.input)) for p in args.input.rglob("*") if p.is_file()
        ),
        "summary_audit": result,
        "label": args.label,
        "reproduce": 'python plot_validation_results.py --input <validation folder> --output <new folder> --label "<tag>"',
    }
    (args.output / "analysis_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    (args.output / "README.md").write_text(
        "# VT validation figures\n\nVT_validation_figures.pdf holds all figures in reading order:\n\n1. Main result: change vs matched baseline on unseen movies (ISC, retrieval, Frobenius)\n2. Fit vs transfer: calibration-data gains vs unseen-movie gains\n3. Retrieval accuracy against chance\n4. Retrieval change by test clip\n5. Retrieval change by participant\n6. What the retrieval scores are based on\n\nPNG copies are included. Editable SVG exports are optional in config/storage.json. audit.json lists the consistency checks.\n"
    )
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(args.output.iterdir()):
            if p.is_file():
                z.write(p, arcname=args.output.name + "/" + p.name)
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(args.output),
                "bundle": str(bundle),
                "figures": stems,
                "audit": result["status"],
            },
            indent=2,
        )
    )
