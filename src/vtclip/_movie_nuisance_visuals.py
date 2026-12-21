"""Explain saved movie nuisance fits without changing the preprocessing model."""
import argparse
import html
import importlib.metadata
import json
from pathlib import Path
import shlex
import sys
import numpy as np
import pandas as pd
from ._movie_nuisance import (
    MOTION,
    load_config,
    inspect_sources,
    frame_table,
    partitions_for_run,
    write_json,
    correlations,
    preflight_run,
    extract_features,
    feature_contract,
    EXPORT_SCHEMA_VERSION,
)
from ._cortical_geometry import HEMIS

COLORS = {
    "original": "#245b83",
    "fit": "#ad7034",
    "residual": "#247b72",
    "motion": "#94643c",
    "drift": "#8366a4",
    "tissue": "#3f788b",
    "excluded": "#b34f54",
}


def load_clip_example(run, c):
    from ._movie_clip_nuisance import reconstruct_clips

    m = json.loads((run / "manifest.json").read_text())
    if (
        m["status"] != "complete"
        or m["configuration"] != c
        or m["nuisance_fit_scope"] != "clip"
    ):
        raise ValueError(
            "Stage 02 outputs were made with different nuisance settings; rerun stage 02"
        )
    if m["schema_version"] != EXPORT_SCHEMA_VERSION:
        raise ValueError("Unsupported clip export schema")
    representation = feature_contract(c)
    if m["feature_representation"] != representation:
        raise ValueError("Clip feature contract changed")
    paths = {k: Path(v["path"]) for k, v in m["inputs"].items()}
    image, cf, _, _, _ = inspect_sources(paths)
    raw, features, _ = extract_features(image, c)
    pd.testing.assert_frame_equal(
        pd.read_csv(run / "features.csv"), features, check_dtype=False
    )
    validate_feature_order(features, representation)
    frames = pd.read_csv(run / "run_frames.csv").fillna(
        {"movie_id": "", "role": "", "partition": "", "exclusion_reason": ""}
    )
    expected = frame_table(image, paths["events"], c["event_time_offset_seconds"])
    for col in ["acquisition_index", "acquisition_time_s", "movie_relative_time_s"]:
        np.testing.assert_allclose(
            frames[col], expected[col], atol=1e-12, rtol=0, equal_nan=True
        )
    np.testing.assert_array_equal(frames.movie_id, expected.movie_id)
    prediction, components, error, _ = reconstruct_clips(run, m, raw, features, frames)
    with np.load(run / "run_cleaned.npz", allow_pickle=False) as saved:
        cleaned, valid = (saved["responses"].astype(float), saved["valid_time"])
    if not valid.any():
        raise ValueError("No usable clips to visualize; inspect clip_qc_summary.csv")
    return {
        "run": run,
        "directory": run,
        "manifest": m,
        "raw": raw,
        "clean": cleaned,
        "frames": frames,
        "features": features,
        "design": pd.read_csv(run / "run_design.csv"),
        "fit": None,
        "valid": valid,
        "prediction": prediction,
        "components": components,
        "reconstruction_max_abs_error": error,
        "qc": json.loads((run / "run_qc.json").read_text()),
        "confounds": cf,
        "paths": paths,
        "feature_contract": representation,
    }


def require_files(root, names):
    for name in names:
        if not (Path(root) / name).is_file():
            raise FileNotFoundError(
                "Required completed preprocessing output is missing: "
                + str(Path(root) / name)
            )


def require_keys(mapping, keys, label):
    missing = set(keys) - set(mapping)
    if missing:
        raise ValueError(
            "Incomplete " + label + "; missing fields: " + ", ".join(sorted(missing))
        )


def validate_feature_order(features, representation):
    if features.feature_id.duplicated().any():
        raise ValueError("Duplicate saved feature identities")
    if representation["kind"] == "vt_vertices":
        from ._vt_features import identity_hash

        if not {"structure", "vertex", "grayordinate_index"} <= set(features):
            raise ValueError(
                "VT feature identities lack hemisphere/surface vertex metadata"
            )
        keys = list(zip(features.structure, features.vertex.astype(int)))
        if (
            not features.structure.isin(HEMIS).all()
            or features.vertex.lt(0).any()
            or len(set(keys)) != len(keys)
            or (keys != sorted(keys, key=lambda key: (HEMIS.index(key[0]), key[1])))
            or (identity_hash(features) != representation["identity_sha256"])
            or (len(features) != representation["n_features"])
        ):
            raise ValueError(
                "VT feature contract/hemisphere ordering differs from canonical left/right surface vertex identities"
            )


def hemisphere_indices(features, representation):
    if representation["kind"] == "vt_vertices":
        return {
            label: np.flatnonzero(features.structure.eq(structure))
            for label, structure in zip(["L", "R"], HEMIS)
        }
    groups = {
        label: np.flatnonzero(features.feature_id.str.startswith(label + "_"))
        for label in ["L", "R"]
    }
    if sum(map(len, groups.values())) != len(features):
        raise ValueError(
            "Parcel atlas identifiers must identify L_/R_ hemispheres for grouped carpets"
        )
    return groups


def select_examples(features, representation, requested=None):
    groups = hemisphere_indices(features, representation)
    if requested:
        if len(set(requested)) != len(requested) or not set(requested) <= set(
            features.feature_id
        ):
            raise ValueError(
                "Example feature identifiers must be distinct members of the saved feature contract"
            )
        chosen = features.set_index("feature_id").loc[requested].reset_index()
        if representation["kind"] == "vt_vertices":
            if len(
                chosen
            ) != 4 or chosen.structure.value_counts().to_dict() != dict.fromkeys(
                HEMIS, 2
            ):
                raise ValueError(
                    "VT examples require exactly four vertices, two per hemisphere"
                )
            chosen = features.loc[features.feature_id.isin(requested)].copy()
        return chosen
    indices = []
    for label, members in groups.items():
        if representation["kind"] == "vt_vertices" and len(members) < 2:
            raise ValueError(
                "At least two represented VT vertices per hemisphere are required"
            )
        if len(members) <= 2:
            indices.extend(members)
        else:
            indices.extend(
                members[np.floor(np.array([1 / 3, 2 / 3]) * len(members)).astype(int)]
            )
    return features.iloc[indices].copy()


def display_responses(raw, cleaned, intercept, valid):
    """Same fitted baseline; no independent response centering or scaling."""
    before = raw - intercept
    after = cleaned.copy()
    before[~valid], after[~valid] = (np.nan, np.nan)
    limit = float(np.percentile(np.abs(before[valid]), 98))
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Degenerate before-response display scale")
    return (before, after, limit)


def summary_tables(example):
    raw, clean, valid = (example[k] for k in ["raw", "clean", "valid"])
    ids = example["features"].feature_id
    variance = pd.DataFrame(
        {
            "feature_id": ids,
            "variance_before": raw[valid].var(axis=0, ddof=1),
            "variance_after": clean[valid].var(axis=0, ddof=1),
        }
    )
    variance["fraction_variance_remaining"] = (
        variance.variance_after / variance.variance_before
    )
    design, cf = (example["design"], example["confounds"])
    drift = [k for k in design if k.startswith(("dct_", "cosine"))]
    tissue = [
        k for k in design if k in ("csf", "white_matter") or k.startswith("a_comp_cor_")
    ]
    columns = [*MOTION, *tissue, *drift[:1]]
    rows = []
    for name in [*columns, "framewise_displacement"]:
        x = (cf[name] if name == "framewise_displacement" else design[name]).to_numpy(
            dtype=float
        )
        if not np.isfinite(x[valid]).all():
            raise ValueError("Nonfinite selected summary regressor on eligible frames")
        for fid, a, b in zip(
            ids,
            correlations(raw[valid], x[valid]),
            correlations(clean[valid], x[valid]),
        ):
            rows.append(
                {
                    "feature_id": fid,
                    "regressor": name,
                    "r_before": a,
                    "r_after": b,
                    "used_as_regression_column": name
                    in example["qc"]["retained_columns"],
                }
            )
    associations = pd.DataFrame(rows)
    means = (
        associations.groupby("regressor", sort=False)[["r_before", "r_after"]]
        .agg(lambda a: a.abs().mean())
        .reset_index()
    )
    return (variance, associations, means)


def setup_plotting():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.constrained_layout.use": True,
        }
    )
    return plt


def spans(example):
    t = example["frames"].acquisition_time_s.to_numpy()
    tr = example["qc"]["TR_seconds"]
    invalid = ~example["valid"]
    edges = np.diff(np.r_[False, invalid, False].astype(int))
    excluded = [
        (t[a] - 0.5 * tr, t[b - 1] + 0.5 * tr)
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]
    events = pd.read_csv(example["paths"]["events"], sep="\t")
    videos = events.loc[events.trial_type.eq("video")].sort_values("onset")
    offset = example["manifest"]["configuration"]["event_time_offset_seconds"]
    return (
        excluded,
        [
            (
                float(r.onset) - offset,
                float(r.onset + r.duration) - offset,
                str(r.stim_file),
            )
            for r in videos.itertuples()
        ],
    )


def decorate_time(ax, example, annotate=False):
    excluded, movies = spans(example)
    t = example["frames"].acquisition_time_s.to_numpy()
    tr = example["qc"]["TR_seconds"]
    for start, stop, category in exclusion_spans(example):
        ax.axvspan(
            start, stop, color=EXCLUSION_COLORS[category], alpha=0.16, lw=0, zorder=5
        )
    for i, (start, stop, _) in enumerate(movies, 1):
        ax.axvline(start, color="#6a757c", ls=":", lw=0.65, alpha=0.75)
        ax.axvline(stop, color="#6a757c", ls=":", lw=0.65, alpha=0.75)
        if annotate:
            ax.text(
                (start + stop) / 2,
                1.01,
                f"Movie {i}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xlim(t[0] - 0.5 * tr, t[-1] + 0.5 * tr)
    ax.grid(axis="y", alpha=0.12)


def save_figure(fig, name, output, plt):
    from ._storage import figure_formats
    for ext in figure_formats("png", ("pdf",)):
        fig.savefig(output / (name + "." + ext), dpi=200, facecolor="white")
    plt.close(fig)


def figure_carpet(e, output, plt):
    before, after, limit = display_responses(
        e["raw"], e["clean"], e["components"]["intercept"], e["valid"]
    )
    t = e["frames"].acquisition_time_s.to_numpy()
    tr = e["qc"]["TR_seconds"]
    groups = hemisphere_indices(e["features"], e["feature_contract"])
    order = np.concatenate(list(groups.values()))
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 0.45, 2.5, 2.5]},
    )
    cutoff = e["manifest"]["configuration"]["censor"]["fd_mm"]
    axes[0].plot(
        t, e["confounds"].framewise_displacement, color="#384c59", lw=0.8, label="FD"
    )
    if cutoff is not None:
        axes[0].axhline(
            cutoff,
            color=COLORS["excluded"],
            ls="--",
            lw=1,
            label=f"Cutoff {cutoff:g} mm",
        )
    axes[0].set_ylabel("FD (mm)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    decorate_time(axes[0], e, annotate=True)
    excluded, movies = spans(e)
    for a, b, category in exclusion_spans(e):
        axes[1].axvspan(a, b, color=EXCLUSION_COLORS[category], alpha=0.8, lw=0)
    from matplotlib.patches import Patch

    axes[1].legend(
        handles=[
            Patch(color=color, label=name) for name, color in EXCLUSION_COLORS.items()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.45),
        ncol=4,
        fontsize=7,
    )
    axes[1].set(
        ylim=(0, 1),
        yticks=[],
        ylabel="Excluded"
        if e["manifest"].get("nuisance_fit_scope") == "clip"
        else "Censored",
    )
    axes[1].spines[["left", "bottom"]].set_visible(False)
    for a, b, _ in movies:
        axes[1].axvline(a, color="#777777", ls=":", lw=0.6)
        axes[1].axvline(b, color="#777777", ls=":", lw=0.6)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#dedede")
    unit = "vertices" if e["feature_contract"]["kind"] == "vt_vertices" else "parcels"
    centers, labels, count = ([], [], 0)
    for hemisphere, members in groups.items():
        if len(members):
            centers.append(count + (len(members) - 1) / 2)
            labels.append(f"{hemisphere} · {len(members):,} {unit}")
        count += len(members)
    for ax, values, title in zip(
        axes[2:], [before, after], ["Raw − saved intercept", "Saved residual"]
    ):
        im = ax.imshow(
            values[:, order].T,
            origin="upper",
            aspect="auto",
            interpolation="none",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            extent=[t[0] - 0.5 * tr, t[-1] + 0.5 * tr, len(order) - 0.5, -0.5],
            rasterized=True,
        )
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_yticks(centers, labels, fontsize=9)
        if len(groups["L"]) and len(groups["R"]):
            ax.axhline(len(groups["L"]) - 0.5, color="#333333", lw=0.7)
        for a, b, _ in movies:
            ax.axvline(a, color="#777777", ls=":", lw=0.55)
            ax.axvline(b, color="#777777", ls=":", lw=0.55)
    axes[-1].set_xlabel("Original acquisition time (s)")
    bar = fig.colorbar(im, ax=axes[2:], shrink=0.85, pad=0.02, extend="both")
    bar.set_label("BOLD units · shared scale")
    fig.suptitle(
        f"Matched {unit} carpets · all {len(order):,} features · gray gaps retain excluded acquisitions",
        fontsize=12,
    )
    save_figure(fig, "matched_carpets", output, plt)
    return {
        "color_limit": limit,
        "color_rule": "98th percentile of absolute raw-minus-saved-intercept on retained frames",
        "before_fraction_clipped": float((np.abs(before[e["valid"]]) > limit).mean()),
        "after_fraction_clipped": float((np.abs(after[e["valid"]]) > limit).mean()),
        "feature_order": e["features"].feature_id.iloc[order].tolist(),
        "hemisphere_counts": {h: len(ii) for h, ii in groups.items()},
        "row_order": "Top to bottom: L then R; saved order within each hemisphere",
        "baseline_rule": "Raw and saved prediction subtract the same fitted intercept; residuals are unchanged.",
        "gap_rule": "Invalid acquisition bins remain NaN in both carpets; no time compression or interpolation.",
        "time_rule": "Original CIFTI acquisition times; movie boundaries from manifest events and configured offset.",
    }


def figure_examples(e, examples, output, plt):
    t, valid = (e["frames"].acquisition_time_s.to_numpy(), e["valid"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, squeeze=False)
    axes = (
        axes.T.ravel()
        if e["feature_contract"]["kind"] == "vt_vertices"
        else axes.ravel()
    )
    records, limits = ([], {})
    for ax, feature_id in zip(axes, examples.feature_id):
        j = e["features"].feature_id.tolist().index(feature_id)
        baseline = e["components"]["intercept"][:, j]
        signals = {
            "centered_raw": e["raw"][:, j] - baseline,
            "centered_nuisance_prediction": e["prediction"][:, j] - baseline,
            "residual": e["clean"][:, j],
        }
        for (key, values), color, label in zip(
            signals.items(),
            [COLORS["original"], COLORS["fit"], COLORS["residual"]],
            ["Raw − intercept", "Saved fit − intercept", "Residual"],
        ):
            ax.plot(
                t,
                np.where(valid, values, np.nan),
                color=color,
                lw=0.7,
                alpha=0.9,
                label=label,
            )
        limit = (
            max((float(np.max(np.abs(v[valid]))) for v in signals.values())) * 1.05
            or 1.0
        )
        ax.set_ylim(-limit, limit)
        limits[feature_id] = limit
        ax.set_title(feature_id, loc="left", fontsize=10)
        ax.set_ylabel("BOLD units")
        ax.set_xlabel("Acquisition time (s)")
        ax.axhline(0, color="#999999", lw=0.5)
        decorate_time(ax, e)
        records.extend(
            (
                {
                    "feature_id": feature_id,
                    "acquisition_index": int(e["frames"].acquisition_index.iloc[i]),
                    "acquisition_time_s": float(time),
                    "valid": bool(valid[i]),
                    "saved_intercept": float(baseline[i]),
                    **{
                        key: float(values[i]) if valid[i] else np.nan
                        for key, values in signals.items()
                    },
                }
                for i, time in enumerate(t)
            )
        )
    for ax in axes[len(examples) :]:
        ax.set_visible(False)
    axes[0].legend(loc="upper left", ncol=3, fontsize=7, framealpha=0.9)
    fig.suptitle(
        "Fixed example features · raw − intercept = saved fit − intercept + residual",
        fontsize=12,
    )
    save_figure(fig, "example_features", output, plt)
    pd.DataFrame(records).to_csv(
        output.parent / "example_feature_timeseries.csv", index=False
    )
    return limits


def report_summary(e, variance):
    qc = e["qc"]
    valid = e["valid"]
    tr = float(qc["TR_seconds"])
    return {
        "clip_fits": qc.get("clip_fits", []),
        "n_features": len(e["features"]),
        "feature_unit": e["feature_contract"]["feature_unit"],
        "total_frames": len(valid),
        "retained_frames": int(valid.sum()),
        "excluded_frames": int((~valid).sum()),
        "retained_duration_s": float(valid.sum() * tr),
        "retained_movie_frames": int(
            (valid & e["frames"].movie_id.ne("").to_numpy()).sum()
        ),
        "TR_seconds": tr,
        "nuisance_fit_scope": e["manifest"].get(
            "nuisance_fit_scope", "legacy whole-run calibration"
        ),
        "design_rank": int(qc["design_rank"]),
        "residual_df": int(qc["residual_df"]),
        "condition_number": float(qc["condition_number"]),
        "median_fraction_variance_remaining": float(
            variance.fraction_variance_remaining.median()
        ),
        "fraction_variance_remaining_q25": float(
            variance.fraction_variance_remaining.quantile(0.25)
        ),
        "fraction_variance_remaining_q75": float(
            variance.fraction_variance_remaining.quantile(0.75)
        ),
        "reconstruction_max_abs_error": e["reconstruction_max_abs_error"],
        "summary_scope": qc.get("summary_scope", "run_fit")
        + "; paired variance summaries use the same retained observations",
        "response_regression_fits_in_visualization": 0,
    }


def write_report(output, e, examples, summary, display, command, selection):
    esc = lambda value: html.escape(str(value))
    qc = summary
    values = [
        ("Features", f"{qc['n_features']:,} {qc['feature_unit']} features"),
        (
            "Retained frames",
            f"{qc['retained_frames']:,} / {qc['total_frames']:,} ({qc['excluded_frames']} excluded)",
        ),
        (
            "Retained duration",
            f"{qc['retained_duration_s']:.2f} s · sum of retained TR bins",
        ),
        (
            "Variance remaining",
            f"{qc['median_fraction_variance_remaining']:.1%} median · IQR {qc['fraction_variance_remaining_q25']:.1%}–{qc['fraction_variance_remaining_q75']:.1%}",
        ),
        ("Design rank / residual df", f"{qc['design_rank']} / {qc['residual_df']}"),
        ("Scaled condition number", f"{qc['condition_number']:.3g}"),
        (
            "Reconstruction max |error|",
            f"{qc['reconstruction_max_abs_error']:.3g} BOLD units",
        ),
    ]
    fit_policy = (
        "Clip-local complete-event fits. Rank/df above are sums over usable clips; condition is their maximum. Fractions select shared residuals. Drift is clip-local DCT with no added trend; zero nonconstant terms removes only the intercept for drift."
        if qc["clip_fits"]
        else "Run-level rank, residual df and condition number describe the saved joint fit over all eligible run frames. Calibration fractions limit alignment inputs; nuisance estimation uses the full run."
    )
    clip_table = (
        pd.DataFrame(qc["clip_fits"])[
            [
                "movie_id",
                "total_frames",
                "eligible_observations",
                "dct_nonconstant_terms",
                "design_rank",
                "condition_number",
                "residual_df",
                "usable",
                "reason",
            ]
        ].to_html(index=False, escape=True)
        if qc["clip_fits"]
        else ""
    )
    rows = "".join((f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in values))
    titles = [
        (
            "matched_carpets",
            "FD, censoring and paired carpets",
            f"Movie boundaries are dotted lines; bands distinguish outside-movie, QC, boundary and unsupported clips. Both carpets use the same saved-intercept baseline, acquisition times, hemisphere grouping and color limits ±{display['color_limit']:.1f} BOLD units. Gray gaps are NaNs. No response z-scoring or time compression is applied.",
        ),
        (
            "example_features",
            "Saved-model reconstruction at fixed features",
            "Blue: raw minus the saved intercept. Ochre: saved nuisance prediction minus that same intercept. Green: saved residual. All three share each panel’s scale; NaN gaps remain visible. Panel scales may differ across features. Selection uses identities alone, without inspecting responses.",
        ),
    ]
    figures = "".join(
        (
            f'<figure><h2>{esc(title)}</h2><img src="figures/{name}.png" alt="{esc(title)}"><figcaption>{esc(caption)}</figcaption>'
            + (f'<p><a href="figures/{name}.pdf">PDF</a></p>' if (output / "figures" / (name + ".pdf")).is_file() else "")
            + '</figure>'
            for name, title, caption in titles
        )
    )
    vertex_mode = e["feature_contract"]["kind"] == "vt_vertices"
    description = "VT vertices on fsLR32k" if vertex_mode else "atlas parcel means"
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Saved-run nuisance QC</title>\n<style>body{{font:15px/1.5 system-ui;color:#283b46;max-width:1100px;margin:24px auto;padding:0 18px}}h1{{font-size:25px}}h2{{font-size:20px}}img{{width:100%;height:auto}}figure{{margin:24px 0}}figcaption{{color:#4e5e67}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid #ddd;padding:6px 12px}}th{{width:36%;font-weight:500}}.note{{background:#f0f3f4;padding:12px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}a{{color:#245b83}}</style></head><body>\n<h1>Movie nuisance QC · {esc(description)}</h1><p>{esc(e['run'])}</p>\n<table>{rows}</table><p>{esc(selection)}</p>\n<p class="note">Descriptive run diagnostics. Reduced variance or correlation with fitted regressors does not establish neural preservation, complete artifact removal, or an alignment benefit. Fitted-regressor correlation decreases by construction on the nuisance-fit rows.</p>\n{figures}<p>{esc(fit_policy)} No regression was fitted by this report.</p>{clip_table}\n<p>Raw responses were re-extracted from the exact manifest CIFTI using its saved mask/atlas configuration. Saved design normalization and coefficients reconstruct the predictions; residuals are read directly from preprocessing outputs. Movie timing uses the saved event offset and original CIFTI clock, without an HRF shift. Clock origin remains an upstream assumption.</p>\n<h2>Reproduce</h2><pre>{esc(command)}</pre>\n<p><a href="example_features.csv">Fixed feature identities</a> · <a href="example_feature_timeseries.csv">Example traces</a> · <a href="feature_variance.csv">Feature variances</a> · <a href="summary.json">Summary</a> · <a href="report_manifest.json">Hashes and validation</a> · <a href="README.md">Details</a></p></body></html>"""
    (output / "index.html").write_text(report)
    (output / "README.md").write_text(
        f"# Saved-run movie nuisance visualization\n\nSource run: `{e['run']}`. Representation: {description}. {selection}\nExamples: {', '.join(examples.feature_id)}.\n\n```bash\n{command}\n```\n\nChoose a fresh report directory. This viewer reads completed outputs; it never\ncalls preprocessing or fits regression. Raw features are deterministically\nre-extracted because preprocessing did not save them. Mask/atlas contracts,\nfeature identities/order, timestamps, model dimensions and saved-coefficient\nreconstruction are checked before rendering. Existing inputs and outputs are\nhashed before and after report generation.\n\nThe raw trace and nuisance prediction subtract the same saved fitted intercept;\nthe residual already has that intercept removed. This is display centering,\nnot independent before/after centering or scaling. Carpets share one scale from\nthe 98th absolute percentile of retained raw-minus-intercept values. Clipping\nfractions and exact row ordering are in `display_conventions.json`. NaN gaps\nretain the original TR-wide bins. Duration is retained frames × TR.\n\nFeature variances use identical eligible observations (sample variance, ddof=1).\nZero raw-variance fractions are undefined and remain NaN. Correlation tables are\ndescriptive; fitted-regressor correlation reduction is expected mathematically.\nNeither reduced variance nor correlation establishes neural preservation.\n{fit_policy}\nNo alignment, decoder, held-out evaluation or model tuning is performed here.\n"
    )


EXCLUSION_COLORS = {
    "outside movie": "#a7adb4",
    "QC censor": "#b34f54",
    "clip boundary": "#d99c35",
    "unsupported clip": "#8665a4",
}


def exclusion_spans(example):
    """Display categories only; preserve original overlapping reasons in tables."""
    t = example["frames"].acquisition_time_s.to_numpy()
    tr = example["qc"]["TR_seconds"]
    out = []
    reasons = example["frames"].exclusion_reason.fillna("").astype(str).to_numpy()
    labels = []
    for valid, reason in zip(example["valid"], reasons):
        if valid:
            labels.append("")
        elif reason == "outside_movie_clip":
            labels.append("outside movie")
        elif reason.startswith("unusable_clip:"):
            labels.append("unsupported clip")
        elif any(
            (x and x != "partition_initial_derivative" for x in reason.split(";"))
        ):
            labels.append("QC censor")
        else:
            labels.append("clip boundary")
    for category in EXCLUSION_COLORS:
        mask = np.array([x == category for x in labels])
        edges = np.diff(np.r_[False, mask, False].astype(int))
        out.extend(
            (
                (t[a] - 0.5 * tr, t[b - 1] + 0.5 * tr, category)
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            )
        )
    return out


def load_example(run, c):
    if c.get("fit_scope") != "clip":
        raise ValueError("Standalone QC requires complete-clip residuals")
    return load_clip_example(Path(run), c)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--features", nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run_dir
    if args.output_dir.exists():
        import shutil

        shutil.rmtree(args.output_dir)
    if run.resolve() in args.output_dir.resolve().parents:
        raise ValueError("QC output must be outside completed preprocessing")
    c = load_config(args.config)
    e = load_example(run, c)
    examples = select_examples(e["features"], e["feature_contract"], args.features)
    selection = "Explicit saved run. Examples selected by fixed vertex identities, never response values."
    args.output_dir.mkdir(parents=True, exist_ok=False)
    figures = args.output_dir / "figures"
    figures.mkdir()
    examples.to_csv(args.output_dir / "example_features.csv", index=False)
    pd.DataFrame(e["qc"]["clip_fits"]).to_csv(
        args.output_dir / "clip_fit_diagnostics.csv", index=False
    )
    variance, associations, means = summary_tables(e)
    variance.to_csv(args.output_dir / "feature_variance.csv", index=False)
    associations.to_csv(args.output_dir / "feature_associations.csv", index=False)
    means.to_csv(args.output_dir / "mean_absolute_correlations.csv", index=False)
    summary = report_summary(e, variance)
    write_json(args.output_dir / "summary.json", summary)
    import matplotlib
    with matplotlib.rc_context():
        plt = setup_plotting()
        display = figure_carpet(e, figures, plt)
        display["example_y_limits"] = figure_examples(e, examples, figures, plt)
    write_json(args.output_dir / "display_conventions.json", display)
    command = shlex.join(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts/04_qc.py"),
            "--run",
            run.parents[3].name,
            "--qc-participant",
            run.parents[1].name,
            "--qc-run",
            run.name.removeprefix("run-"),
        ]
    )
    write_report(args.output_dir, e, examples, summary, display, command, selection)
    write_json(
        args.output_dir / "report_manifest.json",
        {
            "status": "complete",
            "command": command,
            "preprocessing_manifest": str(run / "manifest.json"),
            "configuration": str(args.config),
            "feature_contract": e["feature_contract"],
            "fixed_features": examples.feature_id.tolist(),
            "summary": summary,
            "preprocessing_executed": False,
            "regression_refitted": False,
            "software": {
                k: importlib.metadata.version(k)
                for k in ["numpy", "pandas", "scipy", "nibabel", "matplotlib"]
            },
            "report_outputs": sorted(
                str(p.relative_to(args.output_dir))
                for p in args.output_dir.rglob("*")
                if p.is_file()
            ),
        },
    )
    print(
        json.dumps(
            {
                "report": str(args.output_dir / "index.html"),
                "retained_frames": int(e["valid"].sum()),
            },
            indent=2,
        )
    )
