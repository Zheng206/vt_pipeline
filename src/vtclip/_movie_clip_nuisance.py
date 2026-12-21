"""Complete video-event nuisance fits; no lag, fraction fitting, or model fallback."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from ._storage import save_npz
import pandas as pd
from ._movie_nuisance import (
    MOTION,
    construct_design,
    prepare_regression,
    regress_partition,
    write_json,
    EXPORT_SCHEMA_VERSION,
)


def plan_clips(confounds, metadata, tr, c, frames):
    """Header/confound-only checks. Keep acquisition censor neighbors across boundaries."""
    if c.get("fit_scope") != "clip":
        raise ValueError("Expected clip fit scope")
    censor_config = deepcopy(c)
    censor_config["motion"] = {"derivatives": False, "squares": False}
    censor_config["tissue"]["strategy"] = "none"
    censor_config["drift"]["strategy"] = "none"
    censor_config["global_signal"] = False
    dummy = confounds.copy()
    for name in MOTION:
        dummy[name] = 0.0
    _, _, acquisition_reasons, _ = construct_design(
        dummy, None, dict(start=0, stop=len(dummy)), tr, censor_config
    )
    plans = []
    for number, movie in enumerate(
        pd.unique(frames.loc[frames.movie_id.ne(""), "movie_id"]), 1
    ):
        ii = np.flatnonzero(frames.movie_id.eq(movie))
        if not np.array_equal(ii, np.arange(ii[0], ii[-1] + 1)):
            raise ValueError("Noncontiguous clip event membership")
        start, stop = (int(ii[0]), int(ii[-1] + 1))
        qc = {
            "movie_id": movie,
            "directory": f"clips/clip-{number:02d}",
            "start_index": start,
            "stop_index_exclusive": stop,
            "total_frames": stop - start,
            "TR_seconds": tr,
            "drift_strategy": c["drift"]["strategy"],
            "high_pass_hz": c["drift"]["high_pass_hz"],
            "dct_nonconstant_terms": int(
                np.floor(2 * (stop - start) * tr * c["drift"]["high_pass_hz"])
            )
            if c["drift"]["strategy"] == "partition_dct"
            else 0,
            "drift_policy": "Clip-local DCT k=1..floor(2*N*TR*cutoff); intercept always present; no linear trend or run cosines added. Zero terms means intercept-only drift removal.",
            "usable": False,
            "reason": "",
            "eligible_observations": 0,
            "design_rank": 0,
            "condition_number": None,
            "residual_df": 0,
        }
        item = {"start": start, "stop": stop, "qc": qc}
        try:
            design, valid, reasons, _ = construct_design(
                confounds, metadata, dict(start=start, stop=stop), tr, c
            )
            for j, reason in enumerate(acquisition_reasons[start:stop]):
                if reason:
                    reasons[j] = ";".join(
                        dict.fromkeys(
                            filter(None, [*reasons[j].split(";"), *reason.split(";")])
                        )
                    )
            valid = reasons == ""
            item.update(design=design, valid=valid, reasons=reasons)
            a = design.to_numpy(float)
            n = int(valid.sum())
            qc.update(
                eligible_observations=n,
                usable_frames=n,
                requested_regressor_count=a.shape[1],
            )
            if n:
                center = a[valid, 1:].mean(axis=0)
                scale = a[valid, 1:].std(axis=0)
                z = np.ones_like(a)
                z[:, 1:] = (a[:, 1:] - center) / np.where(scale > 0, scale, 1.0)
                rank = int(np.linalg.matrix_rank(z[valid]))
                condition = float(np.linalg.cond(z[valid]))
                qc.update(
                    design_rank=rank,
                    residual_df=n - rank,
                    condition_number=condition if np.isfinite(condition) else None,
                )
            _, info, _ = prepare_regression(design, valid, c)
            qc.update(info, usable=True)
        except ValueError as error:
            qc["reason"] = str(error)
        plans.append(item)
    if not plans:
        raise ValueError("No complete clips available")
    return plans


def fit_clips(raw, confounds, metadata, tr, c, frames, output, features):
    plans = plan_clips(confounds, metadata, tr, c, frames)
    clean = np.full(raw.shape, np.nan)
    valid = np.zeros(len(raw), dtype=bool)
    reasons = np.full(len(raw), "outside_movie_clip", dtype=object)
    designs = []
    for item in plans:
        start, stop, qc = (item["start"], item["stop"], item["qc"])
        dest = output / qc["directory"]
        dest.mkdir(parents=True)
        if "design" in item:
            design = item["design"].copy()
            design.insert(0, "acquisition_index", np.arange(start, stop))
            design.insert(1, "eligible", item["valid"])
            design.to_csv(dest / "design.csv", index=False)
            designs.append(design)
        if qc["usable"]:
            residual, info, model = regress_partition(
                raw[start:stop], item["design"], item["valid"], c
            )
            clean[start:stop] = residual
            valid[start:stop] = item["valid"]
            reasons[start:stop] = item["reasons"]
            qc.update(info)
            save_npz(
                dest / "nuisance_fit.npz",
                **model,
                feature_id=features.feature_id.to_numpy(dtype=str),
                schema_version=np.array(EXPORT_SCHEMA_VERSION),
                fit_scope=np.array("clip"),
                fit_count=np.array(1),
                movie_id=np.array(qc["movie_id"]),
                fit_start_index=np.array(start),
                fit_stop_index_exclusive=np.array(stop),
                fit_valid_time=item["valid"],
                acquisition_index=np.arange(start, stop),
            )
        else:
            reasons[start:stop] = "unusable_clip:" + qc["reason"]
        write_json(dest / "qc.json", qc)
    joined = (
        pd.concat(designs, ignore_index=True).set_index("acquisition_index")
        if designs
        else pd.DataFrame()
    )
    joined = (
        joined.reindex(np.arange(len(raw)))
        .drop(columns=["eligible"], errors="ignore")
        .fillna(0.0)
    )
    joined.index.name = None
    qcs = [p["qc"] for p in plans]
    good = [q for q in qcs if q["usable"]]
    summary = {
        "total_frames": len(raw),
        "usable_frames": int(valid.sum()),
        "design_rank": sum((q["design_rank"] for q in good)),
        "residual_df": sum((q["residual_df"] for q in good)),
        "condition_number": max((q["condition_number"] for q in good), default=0.0),
        "retained_columns": sorted(
            set((k for q in good for k in q["retained_columns"]))
        ),
        "nuisance_fit_count": len(good),
        "clip_fits": qcs,
        "unusable_clips": len(qcs) - len(good),
        "correlation_interpretation": "Orthogonality holds separately within usable clips; aggregate rank/df are sums, condition is maximum.",
    }
    pd.DataFrame(
        [{k: v for k, v in q.items() if not isinstance(v, (list, dict))} for q in qcs]
    ).to_csv(output / "clip_qc_summary.csv", index=False)
    return (clean, valid, reasons, joined, summary)


def reconstruct_clips(run, manifest, raw, features, frames, *, check_design=True):
    """Validate saved clip models and reconstruct predictions without estimating beta."""
    from ._movie_nuisance import load_export_arrays

    c = manifest["configuration"]
    paths = {k: Path(v["path"]) for k, v in manifest["inputs"].items()}
    cf = pd.read_csv(paths["confounds"], sep="\t")
    import json

    metadata = (
        json.loads(paths["confounds_json"].read_text())
        if paths["confounds_json"].is_file()
        else None
    )
    plans = plan_clips(cf, metadata, manifest["TR_seconds"], c, frames)
    arrays = load_export_arrays(run / "run_cleaned.npz")
    clean, valid = (arrays["responses"], arrays["valid_time"])
    expected_valid = np.zeros(len(raw), dtype=bool)
    prediction = np.full(raw.shape, np.nan)
    intercept = np.full(raw.shape, np.nan)
    expected_reasons = np.full(len(raw), "outside_movie_clip", dtype=object)
    errors, projections, models = ([], [], [])
    if len(plans) != len(manifest["clip_fits"]):
        raise ValueError("Clip fit count differs from source events")
    for item, saved_qc in zip(plans, manifest["clip_fits"]):
        qc = item["qc"]
        start, stop = (item["start"], item["stop"])
        dest = run / qc["directory"]
        disk_qc = json.loads((dest / "qc.json").read_text())
        if disk_qc != saved_qc:
            raise ValueError("Clip QC differs from manifest")
        for key in [
            "movie_id",
            "directory",
            "start_index",
            "stop_index_exclusive",
            "usable",
            "reason",
            "eligible_observations",
            "design_rank",
            "residual_df",
            "condition_number",
            "dct_nonconstant_terms",
        ]:
            if saved_qc[key] != qc[key]:
                raise ValueError("Recomputed clip diagnostics differ: " + key)
        if "design" in item and check_design:
            design = pd.read_csv(dest / "design.csv")
            np.testing.assert_array_equal(
                design.acquisition_index, np.arange(start, stop)
            )
            np.testing.assert_array_equal(design.eligible, item["valid"])
            np.testing.assert_allclose(
                design[item["design"].columns], item["design"], atol=1e-12, rtol=1e-12
            )
        if not qc["usable"]:
            expected_reasons[start:stop] = "unusable_clip:" + qc["reason"]
            if (dest / "nuisance_fit.npz").exists():
                raise ValueError("Unusable clip has a fitted model")
            continue
        local = item["valid"]
        expected_valid[start:stop] = local
        expected_reasons[start:stop] = item["reasons"]
        x, info, normalization = prepare_regression(item["design"], local, c)
        model_path = dest / "nuisance_fit.npz"
        models.append(model_path)
        fit = load_export_arrays(model_path)
        for key in normalization:
            if key == "columns":
                np.testing.assert_array_equal(fit[key], normalization[key])
            else:
                np.testing.assert_allclose(
                    fit[key], normalization[key], rtol=1e-12, atol=1e-12
                )
        np.testing.assert_array_equal(fit["feature_id"], features.feature_id)
        np.testing.assert_array_equal(fit["fit_valid_time"], local)
        np.testing.assert_array_equal(fit["acquisition_index"], np.arange(start, stop))
        if (
            str(fit["fit_scope"]) != "clip"
            or int(fit["fit_count"]) != 1
            or str(fit["movie_id"]) != qc["movie_id"]
            or (int(fit["fit_start_index"]) != start)
            or (int(fit["fit_stop_index_exclusive"]) != stop)
            or (int(fit["schema_version"]) != EXPORT_SCHEMA_VERSION)
        ):
            raise ValueError("Saved clip model scope mismatch")
        predicted = x @ fit["beta"]
        residual = raw[start:stop][local] - predicted[local]
        np.testing.assert_allclose(
            residual, clean[start:stop][local], atol=3e-05, rtol=2e-06
        )
        errors.append(float(np.max(np.abs(residual - clean[start:stop][local]))))
        prediction[start:stop] = predicted
        intercept[start:stop] = fit["beta"][0]
        normalized = x[local] / np.maximum(np.linalg.norm(x[local], axis=0), 1e-20)
        y = clean[start:stop][local]
        error = float(np.linalg.norm(normalized.T @ y) / max(np.linalg.norm(y), 1e-20))
        if error > 1e-06:
            raise ValueError("Clip residual projection failed")
        projections.append(error)
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_array_equal(arrays["exclusion_reason"], expected_reasons)
    np.testing.assert_array_equal(frames.valid, valid)
    if not np.isfinite(clean[valid]).all() or not np.isnan(clean[~valid]).all():
        raise ValueError("Clip residual validity mismatch")
    if (
        set(run.rglob("nuisance_fit.npz")) != set(models)
        or len(models) != manifest["nuisance_fit_count"]
    ):
        raise ValueError("Unexpected clip fit or full-run fallback model")
    return (
        prediction,
        {"intercept": intercept, "nuisance": prediction - intercept},
        max(errors, default=0.0),
        max(projections, default=0.0),
    )
