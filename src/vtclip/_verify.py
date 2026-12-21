"""Read-only validation of completed movie nuisance exports and source hashes."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from ._movie_nuisance import (
    sample_movie_arrays,
    load_export_arrays,
    write_json,
    inspect_sources,
    frame_table,
    construct_design,
    prepare_regression,
    export_intervals,
    feature_contract,
    EXPORT_SCHEMA_VERSION,
    DENOISING_SCOPE,
)


def verify(root, *, progress=True):
    """Validate one run fit and exact interval selections; never fit responses."""
    root = Path(root)
    completion = json.loads((root / "completion.json").read_text())
    if completion["status"] != "complete":
        raise ValueError("Incomplete cohort execution")
    if completion.get("schema_version") != EXPORT_SCHEMA_VERSION or completion.get(
        "nuisance_fit_scope"
    ) not in {"whole_run", "clip"}:
        raise ValueError(
            "Expected v2 complete-run or clip denoising; historical partition fits are not equivalent"
        )
    checks, run_checks = ([], [])
    manifests = list(root.glob("sub-*/ses-*/run-*/manifest.json"))
    if len(manifests) != completion["runs"]:
        raise ValueError("Run manifest count mismatch")
    for manifest_path in manifests:
        run_check, interval_checks = _verify_run(manifest_path, progress)
        if run_check["nuisance_fit_scope"] != completion["nuisance_fit_scope"]:
            raise ValueError("Completion and run nuisance scopes differ")
        run_checks.append(run_check)
        checks.extend(interval_checks)
    if len(checks) != completion["partitions_and_budgets"]:
        raise ValueError("Partition/budget count mismatch")
    if completion.get("nuisance_fits") != sum((r["nuisance_fits"] for r in run_checks)):
        raise ValueError("Completion nuisance fit count differs from saved models")
    return {
        "status": "passed",
        "schema_version": EXPORT_SCHEMA_VERSION,
        "nuisance_fit_scope": completion["nuisance_fit_scope"],
        "runs": len(manifests),
        "nuisance_fits": completion["nuisance_fits"],
        "run_fit_checks": run_checks,
        "partitions_and_budgets": checks,
        "outputs_present": True,
    }


def _progress(run, export, stage, started, enabled):
    if enabled:
        print(
            f"[verify] {run.parent.parent.name}/{run.parent.name}/{run.name} export={export} {stage}; elapsed={time.perf_counter() - started:.3f}s",
            flush=True,
        )


def _verify_run(manifest_path, progress):
    run = manifest_path.parent
    started = time.perf_counter()
    checks, run_checks = ([], [])
    _progress(run, "manifest", "checking outputs", started, progress)
    m = json.loads(manifest_path.read_text())
    if (
        m["status"] != "complete"
        or m.get("schema_version") != EXPORT_SCHEMA_VERSION
        or m.get("nuisance_fit_scope") not in {"whole_run", "clip"}
        or (
            m.get("nuisance_fit_scope")
            != m["configuration"].get("fit_scope", "whole_run")
        )
    ):
        raise ValueError("Incomplete or incompatible nuisance fit scope")
    for name in m["outputs"]:
        if not (run / name).is_file():
            raise ValueError("Missing output listed in manifest: " + str(run / name))
    paths = {
        k: Path(m["inputs"][k]["path"])
        for k in [
            "imaging",
            "imaging_json",
            "confounds",
            "confounds_json",
            "events",
            "dataset_description",
        ]
    }
    image, confounds, metadata, _, _ = inspect_sources(paths)
    n = image.shape[0]
    table = frame_table(
        image, paths["events"], m["configuration"]["event_time_offset_seconds"]
    )
    intervals = export_intervals(m["partitions"], n, m["configuration"])
    if intervals != m["interval_exports"]:
        raise ValueError("Manifest interval/budget policy mismatch")
    expected_paths = {run / p["directory"] / "cleaned.npz" for p in intervals}
    if set(run.glob("*/cleaned.npz")) != expected_paths:
        raise ValueError("Missing or unexpected interval export")
    if m["nuisance_fit_scope"] == "clip":
        return _verify_clip_run(run, m, image, table, intervals, progress)
    if list(run.rglob("nuisance_fit.npz")) != [run / "nuisance_fit.npz"]:
        raise ValueError("Expected one shared nuisance model per run")
    design = pd.read_csv(run / "run_design.csv")
    run_frames = pd.read_csv(run / "run_frames.csv").fillna(
        {"partition": "", "role": "", "exclusion_reason": "", "movie_id": ""}
    )
    runqc = json.loads((run / "run_qc.json").read_text())
    run_arrays = load_export_arrays(run / "run_cleaned.npz")
    _progress(run, "run_cleaned.npz", "loaded arrays once", started, progress)
    y_run, valid_run = (run_arrays["responses"], run_arrays["valid_time"])
    if not np.isfinite(y_run[valid_run]).all() or not np.isnan(y_run[~valid_run]).all():
        raise ValueError("Invalid full-run residual mask")
    features = pd.read_csv(run / "features.csv")
    representation = feature_contract(m["configuration"])
    if representation != m["feature_representation"] or m["n_features"] != len(
        features
    ):
        raise ValueError("Saved feature representation differs from pinned sources")
    if m["configuration"]["schema_version"] == 2:
        from ._vt_features import feature_table

        expected_features = feature_table(
            image, m["configuration"]["feature_extraction"]
        )
        pd.testing.assert_frame_equal(features, expected_features, check_dtype=False)
    if y_run.shape != (n, len(features)):
        raise ValueError("QC/feature count mismatch")
    np.testing.assert_array_equal(run_arrays["feature_id"], features.feature_id)
    if (
        int(run_arrays["schema_version"]) != EXPORT_SCHEMA_VERSION
        or str(run_arrays["nuisance_fit_scope"]) != DENOISING_SCOPE
    ):
        raise ValueError("Cleaned run has wrong nuisance scope")
    original, expected_valid, reasons, _ = construct_design(
        confounds, metadata, dict(start=0, stop=n), m["TR_seconds"], m["configuration"]
    )
    x, fit_qc, normalization = prepare_regression(
        original, expected_valid, m["configuration"]
    )
    np.testing.assert_array_equal(valid_run, expected_valid)
    np.testing.assert_array_equal(design.acquisition_index, np.arange(n))
    np.testing.assert_array_equal(design.eligible, valid_run)
    np.testing.assert_allclose(
        design[original.columns], original, atol=1e-12, rtol=1e-12
    )
    for key in [
        "design_rank",
        "residual_df",
        "usable_frames",
        "retained_regressor_count",
    ]:
        if runqc[key] != fit_qc[key]:
            raise ValueError("Run fit diagnostics disagree: " + key)
    if (
        runqc["summary_scope"] != "run_fit"
        or runqc["nuisance_fit_count"] != 1
        or runqc["nuisance_fit_scope"] != DENOISING_SCOPE
        or (runqc["fit_start_index"] != 0)
        or (runqc["fit_stop_index_exclusive"] != n)
    ):
        raise ValueError("Run fit diagnostics have interval scope")
    fit = load_export_arrays(run / "nuisance_fit.npz")
    np.testing.assert_array_equal(fit["feature_id"], features.feature_id)
    if int(fit["schema_version"]) != EXPORT_SCHEMA_VERSION:
        raise ValueError("Nuisance model export version mismatch")
    if str(fit["fit_scope"]) != DENOISING_SCOPE or int(fit["fit_count"]) != 1:
        raise ValueError("Nuisance model scope/count mismatch")
    if int(fit["fit_start_index"]) != 0 or int(fit["fit_stop_index_exclusive"]) != n:
        raise ValueError("Nuisance model did not fit full run")
    np.testing.assert_array_equal(fit["fit_valid_time"], valid_run)
    np.testing.assert_array_equal(fit["acquisition_index"], np.arange(n))
    for key, expected in normalization.items():
        if key == "columns":
            np.testing.assert_array_equal(fit[key], expected)
        else:
            np.testing.assert_allclose(fit[key], expected, atol=1e-12, rtol=1e-12)
    if (
        fit["beta"].shape != (x.shape[1], y_run.shape[1])
        or not np.isfinite(fit["beta"]).all()
    ):
        raise ValueError("Invalid saved run nuisance coefficients")
    del fit
    _progress(run, "nuisance_fit.npz", "checked saved model arrays", started, progress)
    normalized = x[valid_run] / np.maximum(np.linalg.norm(x[valid_run], axis=0), 1e-20)
    relative_error = float(
        np.linalg.norm(normalized.T @ y_run[valid_run])
        / max(np.linalg.norm(y_run[valid_run]), 1e-20)
    )
    if relative_error > 1e-06:
        raise ValueError("Full-run residual projection failed after float32 export")
    expected_partition = np.full(n, "", dtype=object)
    expected_role = np.full(n, "", dtype=object)
    for part in m["partitions"]:
        expected_partition[part["start"] : part["stop"]] = part["partition"]
        expected_role[part["start"] : part["stop"]] = part["role"]
    for key, expected in [
        ("partition", expected_partition),
        ("role", expected_role),
        ("valid", valid_run),
        ("movie_valid", valid_run & table.movie_id.ne("").to_numpy()),
        ("exclusion_reason", reasons),
    ]:
        np.testing.assert_array_equal(run_frames[key], expected)
    np.testing.assert_array_equal(run_arrays["partition"], expected_partition)
    np.testing.assert_array_equal(run_arrays["role"], expected_role)
    np.testing.assert_array_equal(run_arrays["run_valid_time"], valid_run)
    np.testing.assert_array_equal(run_arrays["selection_mask"], np.ones(n, dtype=bool))
    np.testing.assert_array_equal(run_arrays["exclusion_reason"], reasons)
    np.testing.assert_array_equal(
        run_arrays["movie_valid_time"], run_frames.movie_valid
    )
    np.testing.assert_array_equal(
        run_arrays["alignment_fit_time"], valid_run & (expected_role == "calibration")
    )
    for key in ["acquisition_index", "acquisition_time_s", "movie_relative_time_s"]:
        np.testing.assert_allclose(
            run_arrays[key], table[key], atol=1e-12, rtol=0, equal_nan=True
        )
        np.testing.assert_allclose(
            run_frames[key], table[key], atol=1e-12, rtol=0, equal_nan=True
        )
    np.testing.assert_array_equal(run_arrays["movie_id"], table.movie_id)
    np.testing.assert_array_equal(run_frames.movie_id, table.movie_id)
    run_checks.append(
        {
            "run": str(run),
            "nuisance_fits": 1,
            "nuisance_fit_scope": "whole_run",
            "usable_frames": int(valid_run.sum()),
            "run_residual_projection_relative_error": relative_error,
        }
    )
    for interval in intervals:
        checks.append(
            _verify_interval(run, m, interval, run_arrays, features, n, progress)
        )
    _progress(run, "all exports", "complete", started, progress)
    return (run_checks[0], checks)


def _verify_interval(run, m, interval, run_arrays, features, n, progress):
    """One export's array/validation scope; no arrays survive its return."""
    path = run / interval["directory"] / "cleaned.npz"
    started = time.perf_counter()
    _progress(
        run, str(path.relative_to(run)), "loading validated export", started, progress
    )
    y_run, valid_run = (run_arrays["responses"], run_arrays["valid_time"])
    reasons = run_arrays["exclusion_reason"]
    qc = json.loads((path.parent / "qc.json").read_text())
    frames = pd.read_csv(path.parent / "frames.csv").fillna(
        {"partition": "", "role": "", "movie_id": "", "exclusion_reason": ""}
    )
    start, stop = (interval["start"], interval["stop"])
    selected = np.zeros(n, dtype=bool)
    selected[start:stop] = True
    expected_valid = valid_run & selected
    f = load_export_arrays(path)
    y, valid = (f["responses"], f["valid_time"])
    if not np.isfinite(y[valid]).all() or not np.isnan(y[~valid]).all():
        raise ValueError("Invalid rows contain responses or valid rows are nonfinite")
    np.testing.assert_array_equal(f["acquisition_index"], np.arange(len(y)))
    np.testing.assert_allclose(
        f["acquisition_time_s"],
        m["series_start_s"] + np.arange(len(y)) * m["TR_seconds"],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(valid, frames.valid)
    np.testing.assert_array_equal(f["movie_valid_time"], valid & (f["movie_id"] != ""))
    if valid.sum() != qc["usable_frames"] or y.shape != y_run.shape:
        raise ValueError("QC/feature count mismatch")
    if (
        qc["summary_scope"] != "selected_interval"
        or qc["nuisance_refit"] is not False
        or qc["nuisance_fit_scope"] != m["nuisance_fit_scope"]
        or ("residual_df" in qc)
        or ("design_rank" in qc)
        or (qc["start_index"] != start)
        or (qc["stop_index_exclusive"] != stop)
        or (qc["role"] != interval["role"])
        or (qc["calibration_fraction"] != interval["calibration_fraction"])
    ):
        raise ValueError("Interval summary incorrectly describes a separate fit")
    if (
        int(f["schema_version"]) != EXPORT_SCHEMA_VERSION
        or str(f["nuisance_fit_scope"]) != m["nuisance_fit_scope"]
    ):
        raise ValueError("Interval nuisance scope mismatch")
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_array_equal(f["selection_mask"], selected)
    np.testing.assert_array_equal(f["run_valid_time"], valid_run)
    np.testing.assert_array_equal(y[valid], y_run[valid])
    np.testing.assert_array_equal(f["feature_id"], features.feature_id)
    np.testing.assert_array_equal(
        f["partition"], np.where(selected, interval["partition"], "")
    )
    np.testing.assert_array_equal(f["role"], np.where(selected, interval["role"], ""))
    np.testing.assert_array_equal(
        f["exclusion_reason"],
        np.where(selected, reasons, "outside_partition_or_budget"),
    )
    np.testing.assert_array_equal(
        f["alignment_fit_time"],
        valid if interval["role"] == "calibration" else np.zeros(n, dtype=bool),
    )
    if float(f["calibration_fraction"]) != interval["calibration_fraction"]:
        raise ValueError("Interval budget mismatch")
    for key in ["acquisition_index", "acquisition_time_s", "movie_relative_time_s"]:
        np.testing.assert_allclose(
            f[key], run_arrays[key], atol=0, rtol=0, equal_nan=True
        )
    np.testing.assert_array_equal(f["movie_id"], run_arrays["movie_id"])
    for key in [
        "partition",
        "role",
        "exclusion_reason",
        "acquisition_index",
        "movie_id",
    ]:
        np.testing.assert_array_equal(frames[key], f[key])
    for key in ["acquisition_time_s", "movie_relative_time_s"]:
        np.testing.assert_allclose(
            frames[key], f[key], atol=1e-12, rtol=0, equal_nan=True
        )
    np.testing.assert_array_equal(frames.movie_valid, f["movie_valid_time"])
    for movie in set(f["movie_id"]) - {""}:
        ii = np.flatnonzero(f["movie_id"] == movie)
        sampled, mask = sample_movie_arrays(
            f,
            movie,
            f["movie_relative_time_s"][ii],
            qc["role"],
            qc["calibration_fraction"],
            manifest=m,
            path=path,
        )
        np.testing.assert_array_equal(mask, valid[ii])
        np.testing.assert_array_equal(sampled[mask], y[ii][mask])
        if interval["role"] == "calibration":
            fitted, fit_mask = sample_movie_arrays(
                f,
                movie,
                f["movie_relative_time_s"][ii],
                "calibration",
                qc["calibration_fraction"],
                manifest=m,
                path=path,
                for_alignment_fit=True,
            )
            np.testing.assert_array_equal(fit_mask, valid[ii])
            np.testing.assert_array_equal(fitted[fit_mask], sampled[mask])
    _progress(run, str(path.relative_to(run)), "complete", started, progress)
    return {
        "output": str(path),
        "usable_frames": int(valid.sum()),
        "exact_selection_from_shared_run": True,
        "timestamps_masks_and_safe_sampling_pass": True,
    }


def _verify_clip_run(run, m, image, table, intervals, progress):
    from ._movie_nuisance import extract_features
    from ._movie_clip_nuisance import reconstruct_clips

    raw, features, _ = extract_features(image, m["configuration"])
    pd.testing.assert_frame_equal(
        pd.read_csv(run / "features.csv"), features, check_dtype=False
    )
    if feature_contract(m["configuration"]) != m["feature_representation"]:
        raise ValueError("Clip feature contract changed")
    frames = pd.read_csv(run / "run_frames.csv").fillna(
        {"movie_id": "", "partition": "", "role": "", "exclusion_reason": ""}
    )
    arrays = load_export_arrays(run / "run_cleaned.npz")
    if (
        str(arrays["nuisance_fit_scope"]) != "clip"
        or int(arrays["schema_version"]) != EXPORT_SCHEMA_VERSION
    ):
        raise ValueError("Clip residual scope/schema changed")
    np.testing.assert_array_equal(arrays["feature_id"], features.feature_id)
    for key in ["acquisition_index", "acquisition_time_s", "movie_relative_time_s"]:
        np.testing.assert_allclose(
            arrays[key], table[key], rtol=0, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            frames[key], table[key], rtol=0, atol=1e-12, equal_nan=True
        )
    np.testing.assert_array_equal(arrays["movie_id"], table.movie_id)
    np.testing.assert_array_equal(frames.movie_id, table.movie_id)
    _, _, reconstruction, projection = reconstruct_clips(run, m, raw, features, frames)
    role, partition = (np.full(len(table), "", object), np.full(len(table), "", object))
    for p in m["partitions"]:
        role[p["start"] : p["stop"]] = p["role"]
        partition[p["start"] : p["stop"]] = p["partition"]
    for key, expected in [
        ("role", role),
        ("partition", partition),
        ("exclusion_reason", arrays["exclusion_reason"]),
    ]:
        np.testing.assert_array_equal(frames[key], expected)
        np.testing.assert_array_equal(arrays[key], expected)
    valid = arrays["valid_time"]
    for key, expected in [
        ("run_valid_time", valid),
        ("selection_mask", np.ones(len(valid), bool)),
        ("alignment_fit_time", valid & (role == "calibration")),
        ("movie_valid_time", valid & (table.movie_id.to_numpy() != "")),
    ]:
        np.testing.assert_array_equal(arrays[key], expected)
    qc = json.loads((run / "run_qc.json").read_text())
    good = [q for q in m["clip_fits"] if q["usable"]]
    if (
        qc["clip_fits"] != m["clip_fits"]
        or qc["nuisance_fit_count"] != len(good)
        or qc["usable_frames"] != int(valid.sum())
        or (qc["design_rank"] != sum((q["design_rank"] for q in good)))
        or (qc["residual_df"] != sum((q["residual_df"] for q in good)))
    ):
        raise ValueError("Clip aggregate diagnostics mismatch")
    checks = [
        _verify_interval(run, m, p, arrays, features, len(table), progress)
        for p in intervals
    ]
    return (
        {
            "run": str(run),
            "nuisance_fits": m["nuisance_fit_count"],
            "nuisance_fit_scope": "clip",
            "usable_frames": int(valid.sum()),
            "clip_diagnostics": m["clip_fits"],
            "reconstruction_max_abs_error": reconstruction,
            "clip_projection_max_error": projection,
        },
        checks,
    )
