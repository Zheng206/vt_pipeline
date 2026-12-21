"""Movie nuisance regression with explicit whole_run (legacy default) or clip scope.

No temporal interpolation, response standardization, or alignment is done here.
Intervals and calibration budgets select from shared residuals without refitting. Invalid
rows stay at their acquisition indices and contain NaNs in exports. Low-level
explicit-interval design helpers remain available for historical sensitivity code.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import time
import nibabel as nib
import numpy as np
from ._storage import save_npz
import pandas as pd
from scipy import linalg, sparse
from ._cortical_geometry import atlas_vertex_join, HEMIS

MOTION = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")
ROLES = {"calibration", "checking", "validation", "test"}
EXPORT_SCHEMA_VERSION = 2
DENOISING_SCOPE = "whole_run"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_config(path):
    c = json.loads(Path(path).read_text())
    required = {
        "schema_version",
        "motion",
        "tissue",
        "drift",
        "censor",
        "global_signal",
        "calibration_fractions",
        "minimum_residual_df",
        "maximum_condition_number",
        "event_time_offset_seconds",
        "event_time_origin_assumption",
        "input_history",
        "chunk_frames",
    }
    if c.get("schema_version") == 1:
        required |= {"atlas", "atlas_sha256"}
    elif c.get("schema_version") == 2:
        required |= {"feature_extraction"}
        from ._vt_features import validate_spec

        validate_spec(c["feature_extraction"])
    else:
        raise ValueError("Unknown nuisance configuration schema")
    required |= set(c) & {"fit_scope"}
    if set(c) != required:
        raise ValueError("Unknown/missing configuration keys or schema")
    if c.get("fit_scope", "whole_run") not in {"whole_run", "clip"}:
        raise ValueError("Unknown nuisance fit_scope")
    if c.get("fit_scope") == "clip" and (
        c["tissue"]["strategy"] == "acompcor"
        or c["drift"]["strategy"] == "fmriprep_cosines"
    ):
        raise ValueError("Clip fits cannot use upstream whole-run CompCor/cosines")
    nested = {
        "motion": {"derivatives", "squares"},
        "tissue": {"strategy", "columns", "acompcor_count", "acompcor_mask"},
        "drift": {"strategy", "high_pass_hz"},
        "censor": {
            "fd_mm",
            "std_dvars",
            "use_motion_outlier_columns",
            "non_steady_state",
            "before",
            "after",
        },
        "input_history": {
            "nuisance_regression",
            "temporal_filter",
            "standardization",
            "evidence",
        },
    }
    for key, keys in nested.items():
        if set(c[key]) != keys:
            raise ValueError("Unknown/missing nested configuration keys: " + key)
    for value in [
        c["global_signal"],
        *c["motion"].values(),
        c["censor"]["non_steady_state"],
        c["censor"]["use_motion_outlier_columns"],
    ]:
        if type(value) is not bool:
            raise ValueError("Configuration switches must be JSON booleans")
    for key in ("nuisance_regression", "temporal_filter", "standardization"):
        if c["input_history"].get(key) is not False:
            raise ValueError("Already processed or unknown input history: " + key)
    if not c["input_history"].get("evidence") or not c["event_time_origin_assumption"]:
        raise ValueError("Document input history and event-origin assumptions")
    if c["tissue"]["strategy"] not in {"none", "means", "acompcor"}:
        raise ValueError("Unknown tissue strategy")
    if c["tissue"]["columns"] != ["csf", "white_matter"]:
        raise ValueError(
            "Means strategy uses only CSF and WM; no redundant tissue pools"
        )
    if c["drift"]["strategy"] not in {"partition_dct", "fmriprep_cosines", "none"}:
        raise ValueError("Unknown drift strategy")
    if not 0 < c["drift"]["high_pass_hz"] < 1:
        raise ValueError("Invalid high-pass frequency")
    f = c["calibration_fractions"]
    if not f or len(set(f)) != len(f) or any((x not in (0.25, 0.5, 1.0) for x in f)):
        raise ValueError("Calibration fractions must be unique values in .25, .5, 1")
    if (
        c["minimum_residual_df"] < 1
        or c["maximum_condition_number"] <= 1
        or c["chunk_frames"] < 1
    ):
        raise ValueError("Invalid numerical limits")
    for key in ("before", "after"):
        if type(c["censor"][key]) is not int or c["censor"][key] < 0:
            raise ValueError("Censor neighbors must be nonnegative integers")
    for key in ("fd_mm", "std_dvars"):
        v = c["censor"][key]
        if v is not None and (not np.isfinite(v) or v <= 0):
            raise ValueError("Invalid censor threshold")
    if not np.isfinite(c["event_time_offset_seconds"]):
        raise ValueError("Invalid event offset")
    return c


def feature_contract(c):
    """Resolve a fixed representation without reading time-series response data."""
    if c["schema_version"] == 2:
        from ._vt_features import contract

        return contract(c["feature_extraction"])
    if sha256(c["atlas"]) != c["atlas_sha256"]:
        raise ValueError("Atlas unavailable or differs from documented hash")
    return {
        "kind": "parcel_means",
        "feature_unit": "parcel",
        "atlas_sha256": c["atlas_sha256"],
    }


def feature_sources(c):
    if c["schema_version"] == 1:
        return {"atlas": Path(c["atlas"])}
    from ._vt_features import load_mask

    _, provenance = load_mask(c["feature_extraction"])
    sources = {"vt_mask": Path(c["feature_extraction"]["mask"])}
    if c["feature_extraction"].get("provenance"):
        sources["vt_provenance"] = Path(c["feature_extraction"]["provenance"])
    for k, v in provenance.get("mapping", {}).get("artifacts", {}).items():
        sources["vt_mapping_" + k] = Path(v["path"])
    return sources


def extract_features(image, c):
    if c["schema_version"] == 2:
        from ._vt_features import extract_vertices

        return extract_vertices(image, c["feature_extraction"], c["chunk_frames"])
    return parcel_features(image, c["atlas"], c["atlas_sha256"], c["chunk_frames"])


def source_paths(imaging, events_dir, derivatives):
    imaging = Path(imaging)
    match = re.fullmatch(
        "(sub-\\w+)_(ses-\\w+)_task-alignvideo_acq-\\w+_run-(\\d+)_space-fsLR_den-91k_bold.dtseries.nii",
        imaging.name,
    )
    if not match:
        raise ValueError(
            "Require direct fMRIPrep fsLR91k movie CIFTI, not cleaned caches"
        )
    sid, session, run = match.groups()
    prefix = imaging.name.split("_space-")[0]
    return (
        {
            "imaging": imaging,
            "imaging_json": imaging.with_name(
                imaging.name.replace(".dtseries.nii", ".json")
            ), # returns a new Path object in the same directory, but with a different filename
            "confounds": imaging.with_name(prefix + "_desc-confounds_timeseries.tsv"),
            "confounds_json": imaging.with_name(
                prefix + "_desc-confounds_timeseries.json"
            ),
            "events": Path(events_dir)
            / sid
            / session
            / "func"
            / (prefix + "_events.tsv"),
            "dataset_description": Path(derivatives) / "dataset_description.json",
        },
        (sid, session, run),
    )


def inspect_sources(paths):
    for key in (
        "imaging",
        "imaging_json",
        "confounds",
        "events",
        "dataset_description",
    ):
        if not paths[key].is_file():
            raise ValueError("Missing local input (no download): " + str(paths[key]))
    image = nib.load(paths["imaging"])
    axis = image.header.get_axis(0)
    if not isinstance(axis, nib.cifti2.SeriesAxis) or axis.unit != "SECOND":
        raise ValueError("Expected CIFTI seconds SeriesAxis")
    if not isinstance(image.header.get_axis(1), nib.cifti2.BrainModelAxis):
        raise ValueError("Expected grayordinate BrainModelAxis")
    if not np.isfinite([axis.start, axis.step]).all() or axis.step <= 0:
        raise ValueError("Invalid acquisition timing")
    meta = json.loads(paths["imaging_json"].read_text())
    if not np.isclose(meta["RepetitionTime"], axis.step, rtol=0, atol=1e-09):
        raise ValueError("Sidecar TR disagrees with CIFTI")
    reference = meta.get("SpatialReference", {})
    if not all(
        (
            "fsLR" in str(reference.get(k, ""))
            for k in ("CIFTI_STRUCTURE_LEFT_CORTEX", "CIFTI_STRUCTURE_RIGHT_CORTEX")
        )
    ):
        raise ValueError("Missing fsLR spatial-reference evidence")
    dataset = json.loads(paths["dataset_description"].read_text())
    generated = dataset.get("GeneratedBy", [])
    if not generated or any(
        (x.get("Name", "").lower() != "fmriprep" for x in generated)
    ):
        raise ValueError("Unrecognized processing history; inspect upstream denoising")
    for obj in (meta, dict(image.header.matrix.metadata or {})):
        for k, v in obj.items():
            if re.search(
                "denois|nuisance|standardiz|high.?pass|low.?pass|temporal.?filter",
                k,
                re.I,
            ) and v not in (False, None, "none", "None"):
                raise ValueError("Possible duplicate preprocessing: " + k)
    confounds = pd.read_csv(paths["confounds"], sep="\t")
    if len(confounds) != image.shape[0]:
        raise ValueError(
            f"Confound rows {len(confounds)} != volumes {image.shape[0]}; no truncation"
        )
    confmeta = (
        json.loads(paths["confounds_json"].read_text())
        if paths["confounds_json"].is_file()
        else None
    )
    return (image, confounds, confmeta, meta, dataset)


def frame_table(image, events_path, offset):
    axis = image.header.get_axis(0)
    times = axis.start + np.arange(image.shape[0]) * axis.step
    events = pd.read_csv(events_path, sep="\t")
    needed = ["onset", "duration", "trial_type", "stim_file"]
    if not set(needed) <= set(events):
        raise ValueError("Missing movie event columns")
    videos = events.loc[events.trial_type.eq("video"), needed].copy()
    if videos.empty or videos.isna().any().any() or videos.stim_file.duplicated().any():
        raise ValueError("Missing/ambiguous movie events")
    numeric = videos[["onset", "duration"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric[:, 1] <= 0).any():
        raise ValueError("Invalid event times")
    videos = videos.sort_values("onset")
    spans = videos[["onset", "duration"]].to_numpy(dtype=float) # selects only the onset and duration columns
    if np.any(spans[1:, 0] < spans[:-1].sum(axis=1)):
        raise ValueError("Overlapping video events")
    table = pd.DataFrame(
        {
            "acquisition_index": np.arange(len(times)),
            "acquisition_time_s": times,
            "event_time_s": times + offset,
            "movie_id": "",
            "movie_relative_time_s": np.nan,
        }
    )
    for row in videos.itertuples():
        keep = (times + offset >= row.onset) & (
            times + offset < row.onset + row.duration
        )
        if (
            not keep.any()
            or row.onset < times[0] + offset - axis.step
            or row.onset + row.duration > times[-1] + offset + axis.step
        ):
            raise ValueError("Movie outside acquisition coverage; verify event origin")
        table.loc[keep, "movie_id"] = row.stim_file
        table.loc[keep, "movie_relative_time_s"] = times[keep] + offset - row.onset
    return table


def parcel_features(image, atlas_path, expected_hash, chunk_frames):
    if sha256(atlas_path) != expected_hash:
        raise ValueError("Atlas hash differs from documented plan")
    atlas = nib.load(atlas_path)
    axis, aa = (image.header.get_axis(1), atlas.header.get_axis(1))
    if axis.nvertices != aa.nvertices:
        raise ValueError("Atlas/response mesh densities differ")
    ii = np.flatnonzero(np.isin(axis.name, HEMIS))
    names = {int(k): v[0] for k, v in atlas.header.get_axis(0).label[0].items()}
    labels = atlas_vertex_join(
        axis.name[ii],
        axis.vertex[ii],
        aa.name,
        aa.vertex,
        np.asarray(atlas.dataobj)[0],
        names,
    )
    codes = sorted(set(labels) - {0})
    if set(codes) != set(names) - {0}:
        raise ValueError("Incomplete documented cortical parcellation")
    selected = labels != 0
    ii, labels = (ii[selected], labels[selected])
    lookup = {v: j for j, v in enumerate(codes)}
    jj = np.array([lookup[v] for v in labels])
    counts = np.bincount(jj, minlength=len(codes))
    weights = sparse.csr_matrix(
        (1.0 / counts[jj], (ii, jj)), shape=(image.shape[1], len(codes))
    )
    out = np.empty((image.shape[0], len(codes)), dtype=np.float64)
    for start in range(0, len(out), chunk_frames):
        stop = min(start + chunk_frames, len(out))
        block = np.asarray(image.dataobj[start:stop, :], dtype=np.float64)
        if not np.isfinite(block[:, ii]).all():
            raise ValueError("Nonfinite cortical responses; no silent imputation")
        out[start:stop] = block[:, ii] @ weights[ii]
    features = pd.DataFrame(
        {
            "feature_id": [names[c] for c in codes],
            "atlas_label": codes,
            "vertex_count": counts,
        }
    )
    members = {
        "grayordinate_index": ii,
        "structure": axis.name[ii],
        "vertex": axis.vertex[ii],
        "atlas_label": labels,
    }
    return (out, features, members)


def partitions_for_run(segments, sid, session, run, n, single_role=None):
    if single_role is not None:
        if single_role not in ROLES:
            raise ValueError("Invalid partition role")
        return [{"partition": "run", "role": single_role, "start": 0, "stop": n}]
    d = segments.loc[
        segments.participant_id.isin(["*", sid])
        & segments.session.eq(session)
        & segments.run.eq(run)
    ]
    if d.empty:
        raise ValueError("No explicit partition assignment for run")
    occupied = np.zeros(n, dtype=bool)
    result = []
    for row in d.itertuples():
        start = float(row.start_index)
        stop = n if pd.isna(row.stop_index) else float(row.stop_index)
        if (
            not start.is_integer()
            or not float(stop).is_integer()
            or (not 0 <= start < stop <= n)
        ):
            raise ValueError("Invalid half-open acquisition-index partition")
        start, stop = (int(start), int(stop))
        if (
            occupied[start:stop].any()
            or row.role not in ROLES
            or (not re.fullmatch("[A-Za-z0-9_-]+", row.partition))
        ):
            raise ValueError("Overlapping partitions, invalid role or partition name")
        occupied[start:stop] = True
        result.append(
            {"partition": row.partition, "role": row.role, "start": start, "stop": stop}
        )
    if len({p["partition"] for p in result}) != len(result):
        raise ValueError("Each partition must be a single contiguous interval")
    return result


def numeric_column(confounds, column, initial_undefined=False):
    if column not in confounds:
        raise ValueError("Missing required confound: " + column)
    x = pd.to_numeric(confounds[column], errors="raise").to_numpy(dtype=float).copy()
    bad = ~np.isfinite(x)
    if initial_undefined and len(x) and np.isnan(x[0]):
        bad[0] = False
        x[0] = 0.0
    if bad.any():
        raise ValueError("Unexpected missing/nonfinite confound: " + column)
    return x


def construct_design(confounds, metadata, part, tr, c):
    """Build the requested original acquisition grid for a run or complete clip.

    Explicit shorter grids are retained for separate historical sensitivity
    callers. Export partitions/budgets never change the grid passed here.
    """
    start, stop = (part["start"], part["stop"])
    n = stop - start
    if n < 2 or c["drift"]["high_pass_hz"] >= 0.5 / tr:
        raise ValueError("Too few partition frames or high-pass at/above Nyquist")
    whole = start == 0 and stop == len(confounds)
    local = confounds.iloc[start:stop].reset_index(drop=True)
    columns = {}
    repairs = []
    for name in MOTION:
        x = numeric_column(local, name)
        columns[name] = x
        if c["motion"]["derivatives"]:
            dx = np.r_[0.0, np.diff(x)]
            columns[name + "_derivative1"] = dx
            repairs.append(name + "_derivative1: partition-initial difference set to 0")
        if c["motion"]["squares"]:
            columns[name + "_power2"] = x * x
            if c["motion"]["derivatives"]:
                columns[name + "_derivative1_power2"] = dx * dx
    strategy = c["tissue"]["strategy"]
    if strategy == "means":
        for name in c["tissue"]["columns"]:
            columns[name] = numeric_column(local, name)
    if strategy == "acompcor":
        if not whole or metadata is None:
            raise ValueError(
                "CompCor needs local metadata and a whole-run partition; upstream PCA uses full run"
            )
        if c["drift"]["strategy"] != "fmriprep_cosines":
            raise ValueError("CompCor requires its supplied fMRIPrep cosine basis")
        chosen = sorted(
            (
                k
                for k, v in metadata.items()
                if k.startswith("a_comp_cor_")
                and v.get("Mask") == c["tissue"]["acompcor_mask"]
                and (v.get("Retained") is True)
                and (v.get("Method") == "aCompCor")
            )
        )
        count = c["tissue"]["acompcor_count"]
        if type(count) is not int or count < 1 or len(chosen) < count:
            raise ValueError(
                "Insufficient metadata-verified retained aCompCor components"
            )
        for name in chosen[:count]:
            columns[name] = numeric_column(local, name)
    if c["global_signal"]:
        columns["global_signal"] = numeric_column(local, "global_signal")
    drift = c["drift"]["strategy"]
    if drift == "fmriprep_cosines":
        if not whole:
            raise ValueError(
                "Use partition_dct for protected within-run partitions/fractions"
            )
        cosines = sorted((k for k in local if re.fullmatch("cosine_?\\d+", k)))
        if not cosines:
            raise ValueError("Requested fMRIPrep cosine basis is unavailable")
        for name in cosines:
            columns[name] = numeric_column(local, name)
    elif drift == "partition_dct":
        order = int(np.floor(2 * n * tr * c["drift"]["high_pass_hz"]))
        if order >= n:
            raise ValueError("High-pass basis exhausts partition observations")
        for k in range(1, order + 1):
            columns[f"dct_{k:02d}"] = np.cos(np.pi * (np.arange(n) + 0.5) * k / n)
    reasons = np.full(n, "", dtype=object)

    def flag(mask, label):
        for i in np.flatnonzero(mask):
            reasons[i] += (";" if reasons[i] else "") + label

    censor = c["censor"]
    for col, threshold, reason in [
        ("framewise_displacement", censor["fd_mm"], "FD"),
        ("std_dvars", censor["std_dvars"], "std_DVARS"),
    ]:
        if threshold is not None:
            x = numeric_column(local, col, initial_undefined=start == 0)
            flag(x > threshold, reason)
            if start == 0 and pd.isna(local[col].iloc[0]):
                flag(np.arange(n) == 0, "undefined_initial_" + col)
                repairs.append(
                    col
                    + ": initial undefined value excluded, not used as measured zero"
                )
    patterns = []
    if censor["non_steady_state"]:
        patterns.append(("non_steady_state_outlier", "non_steady_state"))
    if censor["use_motion_outlier_columns"]:
        patterns.append(("motion_outlier", "fmriprep_motion_outlier"))
    for prefix, label in patterns:
        for name in local:
            if name.startswith(prefix):
                x = numeric_column(local, name)
                if not np.isin(x, [0, 1]).all():
                    raise ValueError("Nonbinary outlier indicator")
                flag(x == 1, label)
    flagged = np.flatnonzero(reasons != "")
    expanded = np.zeros(n, dtype=bool)
    for i in flagged:
        expanded[max(0, i - censor["before"]) : min(n, i + censor["after"] + 1)] = True
    flag(expanded & (reasons == ""), "censor_neighbor")
    if c["motion"]["derivatives"]:
        flag(np.arange(n) == 0, "partition_initial_derivative")
    return (
        pd.DataFrame({"intercept": np.ones(n), **columns}),
        reasons == "",
        reasons,
        repairs,
    )


def prepare_regression(design, valid, c):
    """Validate/normalize a nuisance design without fitting any response columns."""
    valid = np.asarray(valid)
    if valid.dtype != np.bool_ or valid.shape != (len(design),):
        raise ValueError("Design eligibility must be a matching Boolean mask")
    if not np.isfinite(design.to_numpy()).all():
        raise ValueError("Nonfinite regression input")
    n = int(valid.sum())
    if n < 2:
        raise ValueError("Insufficient eligible observations")
    a = design.to_numpy(dtype=float)
    center = a[valid, 1:].mean(axis=0)
    scale = a[valid, 1:].std(axis=0)
    active = np.flatnonzero(scale > np.maximum(1.0, np.abs(center)) * 1e-12) + 1
    z = np.ones_like(a)
    z[:, 1:] = (a[:, 1:] - center) / np.where(scale > 0, scale, 1.0)
    if len(active):
        _, r, pivot = linalg.qr(z[valid][:, active], mode="economic", pivoting=True)
        diag = np.abs(np.diag(r))
        rank = int(
            (diag > diag.max() * max(n, len(active)) * np.finfo(float).eps).sum()
        )
        independent = active[pivot[:rank]]
    else:
        independent = np.array([], dtype=int)
    keep = np.r_[0, np.sort(independent)]
    x = z[:, keep]
    rank = int(np.linalg.matrix_rank(x[valid]))
    condition = float(np.linalg.cond(x[valid]))
    df = n - rank
    if (
        rank != len(keep)
        or df < c["minimum_residual_df"]
        or condition > c["maximum_condition_number"]
    ):
        raise ValueError(
            f"Unusable design: rank={rank}, df={df}, condition={condition}"
        )
    if c.get("fit_scope") == "clip" and len(keep) != a.shape[1]:
        raise ValueError(
            f"Unsupported clip design: requested={a.shape[1]}, rank={rank}; constant/dependent columns; no simplification"
        )
    retained = design.columns[keep].tolist()
    info = {
        "total_frames": len(design),
        "usable_frames": n,
        "excluded_fraction": 1 - n / len(design),
        "requested_regressor_count": a.shape[1],
        "retained_regressor_count": len(keep),
        "design_rank": rank,
        "residual_df": df,
        "condition_number": condition,
        "maximum_abs_regressor_correlation": float(
            np.max(
                np.abs(np.corrcoef(x[valid, 1:], rowvar=False) - np.eye(len(keep) - 1))
            )
        )
        if len(keep) > 2
        else 0.0,
        "retained_columns": retained,
        "dropped_constant_or_dependent_columns": [
            k for k in design if k not in retained
        ],
    }
    normalization = {
        "columns": np.array(retained),
        "regressor_center": np.r_[0.0, center][keep],
        "regressor_scale": np.r_[1.0, scale][keep],
    }
    return (x, info, normalization)


def regress_partition(y, design, valid, c):
    """Fit one complete run or clip response matrix; invalid rows remain NaN."""
    if y.ndim != 2 or len(y) != len(design) or (not np.isfinite(y).all()):
        raise ValueError("Nonfinite or mismatched regression input")
    x, info, normalization = prepare_regression(design, valid, c)
    beta = np.linalg.lstsq(x[valid], y[valid], rcond=None)[0]
    clean = np.full(y.shape, np.nan)
    clean[valid] = y[valid] - x[valid] @ beta
    info.update(
        {
            "raw_mean": float(y[valid].mean()),
            "clean_mean": float(clean[valid].mean()),
            "raw_mean_feature_sd": float(y[valid].std(axis=0).mean()),
            "clean_mean_feature_sd": float(clean[valid].std(axis=0).mean()),
        }
    )
    if c["schema_version"] == 1:
        info.update(
            raw_mean_parcel_sd=info["raw_mean_feature_sd"],
            clean_mean_parcel_sd=info["clean_mean_feature_sd"],
        )
    return (clean, info, {**normalization, "beta": beta})


def export_intervals(partitions, n, c):
    """Validate labels and create prefix budgets; these are selections, not fits."""
    if not partitions:
        raise ValueError("No output partitions requested")
    occupied = np.zeros(n, dtype=bool)
    names = set()
    intervals = []
    for part in partitions:
        start, stop = (part["start"], part["stop"])
        name, role = (part["partition"], part["role"])
        if (
            not isinstance(start, (int, np.integer))
            or not isinstance(stop, (int, np.integer))
            or (not 0 <= start < stop <= n)
        ):
            raise ValueError("Invalid half-open acquisition-index partition")
        if (
            occupied[start:stop].any()
            or role not in ROLES
            or name in names
            or (not isinstance(name, str))
            or (not re.fullmatch("[A-Za-z0-9_-]+", name))
        ):
            raise ValueError("Overlapping partitions, invalid role or partition name")
        occupied[start:stop] = True
        names.add(name)
        for fraction in c["calibration_fractions"] if role == "calibration" else [1.0]:
            end = start + int(np.floor((stop - start) * fraction))
            if end <= start:
                raise ValueError("Calibration budget selects no acquisition frames")
            intervals.append(
                {
                    **part,
                    "stop": end,
                    "partition_stop": stop,
                    "calibration_fraction": float(fraction),
                    "directory": name + f"_fraction-{fraction:g}",
                }
            )
    return intervals


def preflight_run(confounds, metadata, tr, c, partitions, frames=None):
    """Check one full-run design and interval selections; never fit dummy responses."""
    if c.get("fit_scope") == "clip":
        from ._movie_clip_nuisance import plan_clips

        if frames is None:
            raise ValueError("Clip preflight requires event frames")
        plans = plan_clips(confounds, metadata, tr, c, frames)
        valid = np.zeros(len(confounds), dtype=bool)
        for item in plans:
            if item["qc"]["usable"]:
                valid[item["start"] : item["stop"]] = item["valid"]
        intervals = export_intervals(partitions, len(confounds), c)
        return (
            {
                "usable_frames": int(valid.sum()),
                "design_rank": sum((p["qc"].get("design_rank", 0) for p in plans)),
                "residual_df": sum(
                    (p["qc"].get("residual_df", 0) for p in plans if p["qc"]["usable"])
                ),
                "condition_number": max(
                    (p["qc"].get("condition_number") or 0 for p in plans), default=0
                ),
                "planned_nuisance_fits": sum((p["qc"]["usable"] for p in plans)),
                "clip_diagnostics": [p["qc"] for p in plans],
            },
            [
                {
                    **p,
                    "selected_frames": p["stop"] - p["start"],
                    "usable_frames": int(valid[p["start"] : p["stop"]].sum()),
                }
                for p in intervals
            ],
        )
    intervals = export_intervals(partitions, len(confounds), c)
    design, valid, reasons, repairs = construct_design(
        confounds, metadata, dict(start=0, stop=len(confounds)), tr, c
    )
    _, diagnostics, _ = prepare_regression(design, valid, c)
    selections = [
        {
            "partition": p["partition"],
            "role": p["role"],
            "calibration_fraction": p["calibration_fraction"],
            "start_index": p["start"],
            "stop_index_exclusive": p["stop"],
            "selected_frames": p["stop"] - p["start"],
            "usable_frames": int(valid[p["start"] : p["stop"]].sum()),
        }
        for p in intervals
    ]
    return (diagnostics, selections)


def correlations(y, x):
    a, b = (y - y.mean(axis=0), x - x.mean())
    denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum())
    return np.divide(b @ a, denom, out=np.full(y.shape[1], np.nan), where=denom > 0)


def motion_qc(raw, clean, valid, confounds, features):
    rows = []
    summary = {}
    for name in ("framewise_displacement", "dvars", "std_dvars", *MOTION):
        if name not in confounds:
            continue
        x = pd.to_numeric(confounds[name], errors="raise").to_numpy(dtype=float)
        eligible = valid & np.isfinite(x)
        if not eligible.any():
            continue
        finite = x[np.isfinite(x)]
        summary[name] = {
            "mean_all_finite": float(finite.mean()),
            "max_all_finite": float(finite.max()),
            "p95_all_finite": float(np.percentile(finite, 95)),
            "mean_retained": float(x[eligible].mean()),
            "max_retained": float(x[eligible].max()),
        }
        if eligible.sum() < 3:
            continue
        before, after = (
            correlations(raw[eligible], x[eligible]),
            correlations(clean[eligible], x[eligible]),
        )
        rows.extend(
            (
                {"feature_id": f, "motion_measure": name, "r_before": b, "r_after": a}
                for f, b, a in zip(features.feature_id, before, after)
            )
        )
    return (
        pd.DataFrame(
            rows, columns=["feature_id", "motion_measure", "r_before", "r_after"]
        ),
        summary,
    )


def plot_qc(path, frames, raw, clean, features, fd):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    t = frames.acquisition_time_s.to_numpy()
    axes[0].plot(t, fd, lw=0.6)
    axes[0].set_ylabel("FD (mm)")
    for ax, j in zip(axes[1:], range(min(3, raw.shape[1]))):
        ax.plot(
            t,
            raw[:, j] - np.nanmean(raw[:, j]),
            label="before (centered for display)",
            lw=0.6,
            alpha=0.6,
        )
        ax.plot(t, clean[:, j], label="residual", lw=0.6)
        ax.set_ylabel(features.feature_id.iloc[j])
    for ax in axes:
        ax.scatter(
            t[~frames.valid.to_numpy()],
            np.zeros((~frames.valid).sum()),
            s=2,
            c="red",
            label="excluded",
        )
    axes[1].legend(fontsize=7)
    axes[-1].set_xlabel("Original CIFTI acquisition time (seconds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def process_run(
    paths, c, config_path, output, partitions, source_ids, request_inputs=None
):
    """Fit eligible rows at configured scope, then export masked interval selections."""
    output = Path(output)
    if output.exists():
        import shutil # built-in Python library for file operations
        shutil.rmtree(output) # Stands for remove tree. It permanently deletes the entire folder
    image, confounds, metadata, imaging_meta, dataset = inspect_sources(paths)
    n = image.shape[0]
    intervals = export_intervals(partitions, n, c)
    table = frame_table(image, paths["events"], c["event_time_offset_seconds"])
    tr = float(image.header.get_axis(0).step)
    scope = c.get("fit_scope", DENOISING_SCOPE)
    if scope == "whole_run":
        design, run_valid, run_reasons, repairs = construct_design(
            confounds, metadata, dict(start=0, stop=n), tr, c
        )
    representation = feature_contract(c)
    raw, features, members = extract_features(image, c)
    if scope == "clip":
        from ._movie_clip_nuisance import fit_clips

        output.mkdir(parents=True, exist_ok=False)
        clean, run_valid, run_reasons, design, run_qc = fit_clips(
            raw, confounds, metadata, tr, c, table, output, features
        )
        repairs = ["Motion differences recomputed per clip; first clip row excluded"]
        fit_count = run_qc["nuisance_fit_count"]
    else:
        clean, run_qc, model = regress_partition(raw, design, run_valid, c)
        fit_count = 1
    stored_clean = clean.astype(np.float32)
    output.mkdir(parents=True, exist_ok=scope == "clip")
    features.to_csv(output / "features.csv", index=False)
    save_npz(output / "feature_membership.npz", **members)
    run_frames = table.copy()
    run_frames["partition"] = ""
    run_frames["role"] = ""
    for part in partitions:
        run_frames.loc[part["start"] : part["stop"] - 1, ["partition", "role"]] = [
            part["partition"],
            part["role"],
        ]
    run_frames["valid"] = run_valid
    run_frames["exclusion_reason"] = run_reasons
    run_frames["movie_valid"] = run_valid & table.movie_id.ne("").to_numpy()
    run_frames.to_csv(output / "run_frames.csv", index=False)
    run_design = design.copy()
    run_design.insert(0, "acquisition_index", np.arange(n))
    run_design.insert(1, "eligible", run_valid)
    run_design.to_csv(output / "run_design.csv", index=False)
    if scope == "whole_run":
        save_npz(
            output / "nuisance_fit.npz",
            **model,
            feature_id=features.feature_id.to_numpy(dtype=str),
            schema_version=np.array(EXPORT_SCHEMA_VERSION),
            fit_scope=np.array(scope),
            fit_count=np.array(1),
            fit_start_index=np.array(0),
            fit_stop_index_exclusive=np.array(n),
            fit_valid_time=run_valid,
            acquisition_index=np.arange(n),
        )

    def save_responses(path, responses, frames, fraction, selection):
        save_npz(
            path,
            responses=responses,
            valid_time=frames.valid.to_numpy(),
            movie_valid_time=frames.movie_valid.to_numpy(),
            run_valid_time=run_valid,
            selection_mask=selection,
            alignment_fit_time=frames.valid.to_numpy()
            & frames.role.eq("calibration").to_numpy(),
            acquisition_index=frames.acquisition_index.to_numpy(),
            acquisition_time_s=frames.acquisition_time_s.to_numpy(),
            movie_id=frames.movie_id.to_numpy(dtype=str),
            movie_relative_time_s=frames.movie_relative_time_s.to_numpy(),
            partition=frames.partition.to_numpy(dtype=str),
            role=frames.role.to_numpy(dtype=str),
            exclusion_reason=frames.exclusion_reason.to_numpy(dtype=str),
            feature_id=features.feature_id.to_numpy(dtype=str),
            calibration_fraction=np.array(fraction),
            schema_version=np.array(EXPORT_SCHEMA_VERSION),
            nuisance_fit_scope=np.array(scope),
        )

    save_responses(
        output / "run_cleaned.npz",
        stored_clean,
        run_frames,
        1.0,
        np.ones(n, dtype=bool),
    )
    run_associations, run_motion = motion_qc(raw, clean, run_valid, confounds, features)
    run_associations.to_csv(output / "run_motion_associations.csv", index=False)
    run_qc.update(
        {
            "summary_scope": "clip_fit_aggregate" if scope == "clip" else "run_fit",
            "nuisance_fit_scope": scope,
            "feature_unit": representation["feature_unit"],
            "n_features": len(features),
            "nuisance_fit_count": fit_count,
            "participant_id": source_ids[0],
            "session": source_ids[1],
            "run": source_ids[2],
            "TR_seconds": tr,
            "fit_start_index": 0,
            "fit_stop_index_exclusive": n,
            "expected_initial_values": repairs,
            "motion": run_motion,
            "fit_uses_all_eligible_run_observations": scope == "whole_run",
            "calibration_fractions_limit": "alignment data only; nuisance estimation uses complete "
            + scope,
            "correlation_interpretation": "Orthogonality holds on eligible rows separately at the configured fit scope, not necessarily in selected fractions.",
        }
    )
    write_json(output / "run_qc.json", run_qc)
    pd.DataFrame(
        [{k: v for k, v in run_qc.items() if not isinstance(v, (list, dict))}]
    ).to_csv(output / "run_qc_summary.csv", index=False)
    full_fd = numeric_column(
        confounds, "framewise_displacement", initial_undefined=True
    )
    plot_qc(output / "run_qc.png", run_frames, raw, stored_clean, features, full_fd)
    records = []
    for p in intervals:
        fraction = p["calibration_fraction"]
        sl = slice(p["start"], p["stop"])
        selected = np.zeros(n, dtype=bool)
        selected[sl] = True
        target = output / p["directory"]
        target.mkdir(exist_ok=False)
        frames = table.copy()
        frames["partition"] = ""
        frames["role"] = ""
        frames.loc[selected, ["partition", "role"]] = [p["partition"], p["role"]]
        frames["valid"] = run_valid & selected
        frames["exclusion_reason"] = "outside_partition_or_budget"
        frames.loc[selected, "exclusion_reason"] = run_reasons[selected]
        frames["movie_valid"] = frames.valid & frames.movie_id.ne("")
        allclean = np.full(raw.shape, np.nan, dtype=np.float32)
        allclean[frames.valid] = stored_clean[frames.valid]
        save_responses(target / "cleaned.npz", allclean, frames, fraction, selected)
        frames.to_csv(target / "frames.csv", index=False)
        valid = run_valid[sl]
        associations, motion = motion_qc(
            raw[sl], clean[sl], valid, confounds.iloc[sl], features
        )
        associations.to_csv(target / "motion_associations.csv", index=False)
        count = int(valid.sum())
        movie_count = int(frames.movie_valid.sum())
        qc = {
            "summary_scope": "selected_interval",
            "nuisance_fit_scope": scope,
            "nuisance_refit": False,
            "nuisance_model": "../clips/*/nuisance_fit.npz"
            if scope == "clip"
            else "../nuisance_fit.npz",
            "run_fit_diagnostics": "../run_qc.json",
            "participant_id": source_ids[0],
            "session": source_ids[1],
            "run": source_ids[2],
            "partition": p["partition"],
            "role": p["role"],
            "calibration_fraction": fraction,
            "run_total_frames": n,
            "partition_full_budget_frames": p["partition_stop"] - p["start"],
            "total_frames": p["stop"] - p["start"],
            "usable_frames": count,
            "excluded_fraction": 1 - count / (p["stop"] - p["start"]),
            "start_index": p["start"],
            "stop_index_exclusive": p["stop"],
            "usable_duration_s": count * tr,
            "TR_seconds": tr,
            "usable_movie_duration_s": movie_count * tr,
            "usable_movie_frames": movie_count,
            "raw_mean": float(raw[sl][valid].mean()) if count else None,
            "clean_mean": float(clean[sl][valid].mean()) if count else None,
            "feature_unit": representation["feature_unit"],
            "n_features": len(features),
            "raw_mean_feature_sd": float(raw[sl][valid].std(axis=0).mean())
            if count
            else None,
            "clean_mean_feature_sd": float(clean[sl][valid].std(axis=0).mean())
            if count
            else None,
            "motion": motion,
            "alignment_fit_allowed": p["role"] == "calibration",
            "correlation_interpretation": "Descriptive interval summary; no interval regression was fitted and interval orthogonality is not required.",
        }
        if c["schema_version"] == 1:
            qc.update(
                raw_mean_parcel_sd=qc["raw_mean_feature_sd"],
                clean_mean_parcel_sd=qc["clean_mean_feature_sd"],
            )
        write_json(target / "qc.json", qc)
        plot_qc(
            target / "qc.png",
            frames,
            np.where(selected[:, None], raw, np.nan),
            allclean,
            features,
            full_fd,
        )
        records.append(
            {
                "output": str(target),
                **{k: v for k, v in qc.items() if not isinstance(v, (list, dict))},
            }
        )
    pd.DataFrame(records).to_csv(output / "qc_summary.csv", index=False)
    inputs = {}
    clip_source = (
        {"clip_module": Path(__file__).with_name("_movie_clip_nuisance.py")}
        if scope == "clip"
        else {}
    )
    for k, path in {
        **clip_source,
        **paths,
        "configuration": Path(config_path),
        **feature_sources(c),
        "module": Path(__file__),
        "entry_point": Path(__file__).with_name("_preprocess.py"),
    }.items():
        inputs[k] = {
            "path": str(path),
            "local": path.is_file(),
            "symlink_target": str(path.readlink()) if path.is_symlink() else None,
        }
    manifest = {
        "status": "complete",
        "schema_version": EXPORT_SCHEMA_VERSION,
        "feature_representation": representation,
        "n_features": len(features),
        "nuisance_fit_scope": scope,
        "nuisance_fit_count": fit_count,
        "nuisance_model": "clips/*/nuisance_fit.npz"
        if scope == "clip"
        else "nuisance_fit.npz",
        "run_fit_diagnostics": "run_qc.json",
        "shared_cleaned_run": "run_cleaned.npz",
        "interval_exports": intervals,
        "inputs": inputs,
        "request_inputs": request_inputs or {},
        "configuration": c,
        "partitions": partitions,
        "imaging_shape": list(image.shape),
        "series_start_s": float(image.header.get_axis(0).start),
        "TR_seconds": float(image.header.get_axis(0).step),
        "imaging_metadata": imaging_meta,
        "upstream_generated_by": dataset["GeneratedBy"],
        "confounds_json_available": metadata is not None,
        "spatial_policy": "All represented published-mask VT vertices, individually retained in canonical hemisphere/vertex order; no parcel averaging."
        if c["schema_version"] == 2
        else "Fixed HCP-MMP1 cortical vertex means before regression; verified structure/vertex join; no sampled-vertex pilot features.",
        "temporal_policy": "Construct motion derivatives/cosines on the full original acquisition grid; censor once; fit once on all eligible run frames. Select labeled intervals/budgets from the same residuals without refitting. No convolution, interpolation, smoothing, or response standardization.",
        "calibration_budget_policy": "Fractions limit alignment input to the acquired calibration-interval prefix; all fractions use the same full-run nuisance fit.",
        "within_run_information_policy": "Nuisance estimation uses eligible calibration, checking, validation, test and unassigned frames of this run. It is not temporally partition-isolated. Alignment fitting remains restricted to selected calibration frames.",
        "upstream_limit": "Motion estimates and tissue masks/registration are inherited fMRIPrep products. Nuisance coefficients are estimated within this acquisition run and shared by its output selections, not across runs/participants. Optional supplied CompCor components remain upstream full-run estimates. Raw scanner/stimulus clock offset and slice timing remain unverified.",
        "software": {
            "python": platform.python_version(),
            **{
                k: importlib.metadata.version(k)
                for k in ["numpy", "scipy", "pandas", "nibabel", "matplotlib"]
            },
        },
        "outputs": sorted(
            str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()
        ),
    }
    if scope == "clip":
        manifest.update(
            clip_fits=run_qc["clip_fits"],
            temporal_policy="Half-open unshifted video event windows on original acquisition clock; motion derivatives and DCT recomputed within complete clips; censoring retained; invalid/nonmovie rows NaN. Lag applied only by downstream sampling.",
            calibration_budget_policy="Fractions select interval prefixes of shared complete-clip residuals; never refit fractions.",
            within_run_information_policy="Clip isolated. Nuisance uses all eligible rows of each complete clip, including rows beyond calibration prefixes. This is offline denoising, not within-clip temporal prediction.",
            upstream_limit="Motion/tissue estimates inherited from fMRIPrep; clip nuisance coefficients estimated independently. Event origin remains an assumption.",
        )
    write_json(output / "manifest.json", manifest)
    return records


SAMPLE_ARRAY_KEYS = (
    "responses",
    "calibration_fraction",
    "role",
    "movie_id",
    "movie_relative_time_s",
    "valid_time",
    "partition",
    "acquisition_index",
)


def load_export_arrays(path, keys=None):
    """Materialize each requested NPZ member once; caller owns its file scope.

    No process-wide cache: a verifier releases this dictionary before opening
    the next interval. Arrays remain usable after the ZIP file is closed.
    """
    with np.load(path, allow_pickle=False) as saved:
        return {
            key: saved[key]
            for key in dict.fromkeys(saved.files if keys is None else keys)
        }


def validate_movie_export(path, manifest=None):
    """Check the run manifest is complete and the export exists."""
    path = Path(path)
    root = path.parent.parent
    if manifest is None:
        manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "complete" or not path.is_file():
        raise ValueError("Incomplete movie preprocessing output: " + str(path))
    return manifest


def sampling_progress(path, stage, started):
    path = Path(path)
    run = path.parent.parent
    print(
        f"[sampling] {run.parent.parent.name}/{run.parent.name}/{run.name} export={path.parent.name}/{path.name} {stage}; elapsed={time.perf_counter() - started:.3f}s",
        flush=True,
    )


def _validate_sampling_scope(path, manifest, expected_role, for_alignment_fit):
    if for_alignment_fit and Path(path).name != "cleaned.npz":
        raise ValueError(
            "Alignment fitting requires a calibration interval export, not the unrestricted run"
        )
    if manifest.get("status") != "complete":
        raise ValueError("Incomplete or changed movie preprocessing output")
    if expected_role not in ROLES:
        raise ValueError("Unknown expected partition role")
    if for_alignment_fit and expected_role != "calibration":
        raise ValueError("Alignment fitting requires designated calibration data")
    if for_alignment_fit and (
        manifest.get("schema_version") != EXPORT_SCHEMA_VERSION
        or manifest.get("nuisance_fit_scope") not in {"whole_run", "clip"}
    ):
        raise ValueError(
            "Alignment input must use current complete-run or complete-clip denoising exports"
        )


def sample_movie_arrays(
    arrays,
    movie_id,
    relative_times,
    expected_role,
    expected_fraction=1.0,
    *,
    manifest,
    path,
    for_alignment_fit=False,
):
    """Sample already-loaded arrays from a manifest/hash-validated file scope.

    The caller must validate the export hash before loading. File wrappers do
    this via validate_movie_export; the verifier reuses its run output checks.
    This function performs all request/role/budget/interpolation checks without
    opening a file, decompressing a member or changing the requested time grid.
    """
    path = Path(path)
    _validate_sampling_scope(path, manifest, expected_role, for_alignment_fit)
    if not isinstance(arrays, dict) or any(
        (not isinstance(v, np.ndarray) for v in arrays.values())
    ):
        raise TypeError(
            "Sampling requires materialized NumPy arrays, not an open NPZ archive"
        )
    responses = arrays["responses"]
    roles, partitions = (arrays["role"], arrays["partition"])
    valid_time = arrays["valid_time"]
    movie_ids, movie_times = (arrays["movie_id"], arrays["movie_relative_time_s"])
    acquisition_index = arrays["acquisition_index"]
    alignment_fit_time = arrays["alignment_fit_time"] if for_alignment_fit else None
    if float(arrays["calibration_fraction"]) != expected_fraction:
        raise ValueError("Calibration-budget mismatch")
    if set(roles[roles != ""]) != {expected_role}:
        raise ValueError("Protected partition role mismatch")
    times = np.asarray(relative_times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("Invalid requested movie-relative grid")
    ii = np.flatnonzero(movie_ids == movie_id)
    if not len(ii):
        raise ValueError("Movie not in this acquisition")
    t = movie_times[ii]
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError(
            "Movie-relative acquisition times must be finite and strictly increasing"
        )
    out = np.full((len(times), responses.shape[1]), np.nan)
    valid = np.zeros(len(times), dtype=bool)
    for j, wanted in enumerate(times):
        hi = int(np.searchsorted(t, wanted))
        if hi < len(t) and np.isclose(t[hi], wanted, rtol=0, atol=1e-09):
            lo = hi
        else:
            lo = hi - 1
        if lo < 0 or hi >= len(t):
            continue
        a, b = (ii[lo], ii[hi])
        if (
            a != b
            and (b != a + 1 or acquisition_index[b] != acquisition_index[a] + 1)
            or not (valid_time[a] and valid_time[b])
        ):
            continue
        if partitions[a] != partitions[b] or roles[a] != expected_role:
            continue
        if for_alignment_fit and (
            not (alignment_fit_time[a] and alignment_fit_time[b])
        ):
            continue
        w = 0.0 if a == b else (wanted - t[lo]) / (t[hi] - t[lo])
        value = (1 - w) * responses[a] + w * responses[b]
        if not np.isfinite(value).all():
            raise ValueError("Valid-time response is nonfinite")
        out[j], valid[j] = (value, True)
    return (out, valid)


def sample_movie(
    path,
    movie_id,
    relative_times,
    expected_role,
    expected_fraction=1.0,
    *,
    for_alignment_fit=False,
    progress=False,
):
    """Safe file adapter: load once, then sample valid same-partition neighbors.

    Returns requested movie-relative grid unchanged and a validity mask. A caller
    must intersect masks across participants on this grid, never renumber rows.
    No implicit HRF shift or interpolation across censored frames is permitted.
    Set for_alignment_fit=True (or use sample_calibration_movie) for fitting;
    validation/test exports are then rejected even if their labels are requested.
    """
    started = time.perf_counter()
    path = Path(path)
    if for_alignment_fit and path.name != "cleaned.npz":
        raise ValueError(
            "Alignment fitting requires a calibration interval export, not the unrestricted run"
        )
    if progress:
        sampling_progress(path, "validating/loading", started)
    manifest = validate_movie_export(path)
    _validate_sampling_scope(path, manifest, expected_role, for_alignment_fit)
    keys = (
        (*SAMPLE_ARRAY_KEYS, "alignment_fit_time")
        if for_alignment_fit
        else SAMPLE_ARRAY_KEYS
    )
    arrays = load_export_arrays(path, keys)
    result = sample_movie_arrays(
        arrays,
        movie_id,
        relative_times,
        expected_role,
        expected_fraction,
        manifest=manifest,
        path=path,
        for_alignment_fit=for_alignment_fit,
    )
    if progress:
        sampling_progress(path, "complete", started)
    return result


def sample_calibration_movie(
    path, movie_id, relative_times, expected_fraction=1.0, *, progress=False
):
    """Alignment-fit adapter: only designated calibration data within its budget."""
    return sample_movie(
        path,
        movie_id,
        relative_times,
        "calibration",
        expected_fraction,
        for_alignment_fit=True,
        progress=progress,
    )
