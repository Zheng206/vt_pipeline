"""Frozen VT clip calibration preparation and hemisphere-specific FA orchestration."""
from pathlib import Path
import json
import numpy as np
from ._storage import save_npz
import pandas as pd
from ._cortical_geometry import HEMIS
from ._aim1_update_utils import write_json
from ._movie_nuisance import (
    load_config,
    feature_contract,
    sample_movie,
    sample_calibration_movie,
    EXPORT_SCHEMA_VERSION,
)
from ._vt_features import identity_hash, feature_table
from ._denoised_experiments import fit_full_models, evaluate_movies, method_transform


def configuration(path):
    e = json.loads(Path(path).read_text())
    n = load_config(e["nuisance_config"])
    if n["schema_version"] != 2 or e["conditions"] != ["denoised"]:
        raise ValueError(
            "VT workflow requires vertex configuration and explicitly denoised condition"
        )
    if e["training_runs"] != ["01", "02"] or e["evaluation_runs"] != ["03", "04"]:
        raise ValueError("Preserve movie calibration01/02 and held-out03/04")
    if (
        e["calibration_fractions"] != n["calibration_fractions"]
        or e["hemisphere_alignment"] != "separate"
    ):
        raise ValueError("VT budgets/hemisphere policy disagree")
    if "promises" in e:
        from ._promises import parent_configuration, COMMIT

        parent_configuration(e)
        p = e["promises"]
        if (
            p["scaling"] is not False
            or p["reflection"] is not True
            or p["upstream_commit"] != COMMIT
            or (p["distance_scale_mm"] <= 0)
            or (p["max_iterations"] < 1)
            or (p["tolerance"] <= 0)
            or (len(set(p["strength_grid"])) != len(p["strength_grid"]))
            or any((not np.isfinite(k) or k < 0 for k in p["strength_grid"]))
        ):
            raise ValueError(
                "Unsupported ProMises flags or invalid prespecified prior/CV settings"
            )
    if (
        n.get("fit_scope") == "clip"
        and e.get("participant_scope") != "reference_validation_only"
    ):
        raise ValueError("Clip rerun must exclude final-test responses")
    return (e, n)


def split_table(e):
    d = pd.read_csv(e["analysis_split"], dtype=str)
    participants = pd.read_csv(e["cohort"], dtype=str)
    if (
        d.participant_id.duplicated().any()
        or participants.participant_id.duplicated().any()
    ):
        raise ValueError("Duplicate participant IDs")
    if not d.session_id.eq(e["movie_session"]).all():
        raise ValueError("Movie participant session mismatch")
    expected = d[["participant_id", "session_id", "alignment_role"]].rename(
        columns={"alignment_role": "role"}
    )
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True), participants.reset_index(drop=True)
    )
    if not set(d.split_role) <= {"reference", "validation", "final_test"}:
        raise ValueError("Unknown participant split role")
    if not d.alignment_role.eq(
        np.where(d.split_role.eq("reference"), "reference", "evaluation")
    ).all():
        raise ValueError("Participant alignment and evaluation roles disagree")
    meta = json.loads(Path(e["selection_metadata"]).read_text())
    for role, key in [
        ("reference", "reference_ids"),
        ("validation", "validation_ids"),
        ("final_test", "final_test_ids"),
    ]:
        if d.loc[d.split_role.eq(role), "participant_id"].tolist() != meta[key]:
            raise ValueError(
                "Participant tables disagree; regenerate them with scripts/make_configs.py"
            )
    if d.split_role.eq("reference").sum() < 2 or not d.split_role.eq("validation").any():
        raise ValueError("Need at least 2 reference and 1 validation participant")
    return d


def check_resources(e, n):
    d = split_table(e)
    if e.get("participant_scope") == "reference_validation_only":
        active = pd.read_csv(e["preprocessing_cohort"], dtype=str)
        expected = (
            d.loc[
                ~d.split_role.eq("final_test"),
                ["participant_id", "session_id", "alignment_role"],
            ]
            .rename(columns={"alignment_role": "role"})
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(active, expected)
    contract = feature_contract(n)
    if "promises" in e:
        import nibabel as nib
        for code, name in [("L", "CortexLeft"), ("R", "CortexRight")]:
            surface = e["promises"]["surfaces"][code]
            image = nib.load(surface["path"])
            pointset = next((a for a in image.darrays if a.intent == 1008))
            if (
                pointset.meta.get("AnatomicalStructurePrimary") != name
                or pointset.meta.get("AnatomicalStructureSecondary") != "MidThickness"
            ):
                raise ValueError(
                    "Prior coordinates require the correctly labelled anatomical midthickness hemisphere"
                )
    return {
        "status": "ready",
        "feature_contract": contract,
        "participant_counts": d.split_role.value_counts().to_dict(),
        "new_outputs": e["output_dir"],
        "final_test_response_access": e.get("participant_scope")
        != "reference_validation_only",
        "pain_transfer": "Requires new vertex-level joint GLM betas, the same ordered VT identities and new decoders; parcel models cannot be reused.",
    }


def budget_name(fraction):
    return "fraction-" + format(fraction, "g")


def synchronize(e, n, contract, sid, run, fraction, segments):
    if (
        e.get("participant_scope") == "reference_validation_only"
        and sid
        in split_table(e)
        .loc[lambda d: d.split_role.eq("final_test"), "participant_id"]
        .tolist()
    ):
        raise ValueError("Final-test response access is disabled for this rerun")
    root = Path(e["preprocessed_root"]) / sid / e["movie_session"] / ("run-" + run)
    m = json.loads((root / "manifest.json").read_text())
    scope = n.get("fit_scope", "whole_run")
    if (
        m.get("schema_version") != EXPORT_SCHEMA_VERSION
        or (scope == "whole_run" and m.get("nuisance_fit_count") != 1)
        or m.get("nuisance_fit_scope") != scope
        or (m.get("feature_representation") != contract)
        or (m["configuration"] != n)
    ):
        raise ValueError(
            f"Stage 02 output for {sid} run {run} was made with different nuisance "
            "settings or an older pipeline version; rerun stage 02"
        )
    features = pd.read_csv(root / "features.csv")
    if identity_hash(features) != contract["identity_sha256"]:
        raise ValueError("VT vertex identity/order mismatch")
    fitting = run in e["training_runs"]
    role = "calibration" if fitting else e["evaluation_role"]
    budget = fraction if fitting else 1.0
    choices = [
        p
        for p in m["interval_exports"]
        if p["role"] == role and p["calibration_fraction"] == budget
    ]
    if not choices:
        raise ValueError(
            f"No designated {role} export for {sid}/{run}, budget={budget}"
        )
    arrays, masks, rows = ([], [], [])
    for clip in (
        segments.loc[segments.run.eq(run)]
        .sort_values("video_n")
        .itertuples(index=False)
    ):
        relative = np.arange(int(clip.sampled_TRs)) * m["TR_seconds"]
        x = np.full((len(relative), len(features)), np.nan)
        good = np.zeros(len(relative), dtype=bool)
        for part in choices:
            path = root / part["directory"] / "cleaned.npz"
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["feature_id"], features.feature_id)
            if fitting:
                value, keep = sample_calibration_movie(
                    path, clip.video, relative + e["lag_seconds"], fraction
                )
            else:
                value, keep = sample_movie(
                    path, clip.video, relative + e["lag_seconds"], role, 1.0
                )
            if (good & keep).any():
                raise ValueError("Overlapping calibration/evaluation interval samples")
            x[keep] = value[keep]
            good |= keep
        arrays.append(x)
        masks.append(good)
        rows.extend(
            (
                {
                    "participant_id": sid,
                    "run": run,
                    "movie": clip.video,
                    "movie_relative_s": float(t),
                    "valid": bool(v),
                    "calibration_fraction": fraction if fitting else 1.0,
                }
                for t, v in zip(relative, good)
            )
        )
    if not arrays:
        raise ValueError("No frozen movie segments for run " + run)
    return (
        np.concatenate(arrays),
        np.concatenate(masks),
        rows,
        str(root / "manifest.json"),
    )


def prepare(e, n, output, *, calibration_indices=None):
    import nibabel as nib

    resources = check_resources(e, n)
    if output.exists():
        import shutil

        print("Replacing previous cache: " + str(output), flush=True)
        shutil.rmtree(output)
    d = split_table(e)
    refs = d.loc[d.alignment_role.eq("reference"), "participant_id"].tolist()
    active = (
        d.loc[~d.split_role.eq("final_test")]
        if e.get("participant_scope") == "reference_validation_only"
        else d
    )
    ev = active.loc[active.alignment_role.eq("evaluation"), "participant_id"].tolist()
    ids = refs + ev
    contract = resources["feature_contract"]
    features = feature_table(
        nib.load(n["feature_extraction"]["reference_cifti"]), n["feature_extraction"]
    )
    segments = pd.read_csv(e["movie_segments"], dtype={"run": str})
    output.mkdir(parents=True)
    from datetime import datetime

    built_at = datetime.now().isoformat(timespec="seconds")
    features.to_csv(output / "features.csv", index=False)
    d.to_csv(output / "analysis_split.csv", index=False)
    # Optional movie-variety experiment: select rows from the full-budget
    # residual exports before estimating any normalization or fitting a map.
    # The default fraction workflow below is unchanged.
    for fraction in ([1.0] if calibration_indices is not None else e["calibration_fractions"]):
        arrays, masks, provenance, time_rows = ({}, {}, [], [])
        for sid in ids:
            for run in e["training_runs"] + e["evaluation_runs"]:
                x, good, times, digest = synchronize(
                    e, n, contract, sid, run, fraction, segments
                )
                arrays[sid + "_" + run], masks[sid + "_" + run] = (x, good)
                time_rows.extend(times)
                provenance.append(
                    {"participant_id": sid, "run": run, "manifest": digest}
                )
        common = np.concatenate(
            [
                np.all([masks[s + "_" + r] for s in ids], axis=0)
                for r in e["training_runs"]
            ]
        )
        if calibration_indices is not None:
            selected = np.asarray(calibration_indices)
            if (selected.ndim != 1 or selected.dtype.kind not in "iu"
                    or len(np.unique(selected)) != len(selected)
                    or not len(selected) or selected.min() < 0
                    or selected.max() >= len(common)):
                raise ValueError("Invalid movie-variety calibration indices")
            if not common[selected].all():
                raise ValueError("Movie-variety rows lost synchronized calibration eligibility")
            keep = np.zeros_like(common)
            keep[selected] = True
            common &= keep
        if common.sum() < 2:
            raise ValueError("Insufficient common calibration observations")
        for hemi, code in zip(HEMIS, ["L", "R"]):
            indices = np.flatnonzero(features.structure.eq(hemi))
            dest = output / budget_name(fraction) / code
            dest.mkdir(parents=True)
            table = features.iloc[indices].reset_index(drop=True)
            train, movies, norm = ({}, {}, {})
            for sid in ids:
                x = np.concatenate(
                    [arrays[sid + "_" + r][:, indices] for r in e["training_runs"]]
                )
                mu, sd = (x[common].mean(axis=0), x[common].std(axis=0))
                if not np.isfinite(sd).all() or (sd < 1e-06).any():
                    raise ValueError(
                        "Constant/invalid VT training vertex: all ROI vertices must be retained; no silent exclusion or scaling fallback"
                    )
                train["X_" + sid] = (x[common] - mu) / sd
                norm["mean_denoised_" + sid], norm["sd_denoised_" + sid] = (mu, sd)
                for run in e["training_runs"] + e["evaluation_runs"]:
                    movies[sid + "_" + run] = (
                        (arrays[sid + "_" + run][:, indices] - mu) / sd
                    ).astype(np.float32)
                    movies["valid_" + sid + "_" + run] = masks[sid + "_" + run]
            meta = {"reference_ids": np.array(refs), "evaluation_ids": np.array(ev)}
            feature_data = {
                k: table[k].to_numpy(dtype=np.int64 if k == "vertex" else str)
                for k in ["feature_id", "structure", "vertex"]
            }
            save_npz(
                dest / "denoised_training.npz",
                cache_role=np.array("training_runs_01_02_only"),
                hemisphere=np.array(hemi),
                **feature_data,
                **meta,
                **train,
            )
            save_npz(dest / "denoised_movies.npz", **meta, **movies)
            save_npz(dest / "normalization.npz", **norm)
            np.save(dest / "common_training_valid.npy", common)
            table.to_csv(dest / "features.csv", index=False)
            segments.to_csv(dest / "segments.csv", index=False)
            pd.DataFrame(time_rows).to_csv(
                dest / "stimulus_time_masks.csv.gz", index=False
            )
            write_json(
                dest / "manifest.json",
                {
                    "status": "complete",
                    "built_at": built_at,
                    "configuration": e,
                    "hemisphere": hemi,
                    "feature_contract": contract,
                    "identity_sha256": identity_hash(table),
                    "nuisance_configuration": n,
                    "n_features": len(table),
                    "calibration_fraction": fraction,
                    "common_training_observations": int(common.sum()),
                    "all_represented_roi_vertices_retained": True,
                    "source_run_manifests": provenance,
                    "rank_upper_bound_per_subject": min(
                        int(common.sum()) - 1, len(table)
                    ),
                    "dense_square_map_bytes_per_subject_float64": 8 * len(table) ** 2,
                    "mask_policy": "Intersection of calibration QC support across the fixed included participants; personalized calibration, not zero-shot. No checking response enters training.",
                },
            )
    write_json(
        output / "manifest.json",
        {
            "status": "complete",
            "configuration": e,
            "feature_contract": contract,
            "nuisance_policy": n.get("fit_scope", "whole_run")
            + " complete fits; fractions select alignment rows only",
            "calibration_fractions": ([1.0] if calibration_indices is not None else e["calibration_fractions"]),
            "hemisphere_alignment": "separate",
        },
    )


# Settings that change what is inside the calibration cache. If any of these
# differ between the cache and the current run settings, rerun stage 05 prepare.
CACHE_KEYS = [
    "cohort",
    "analysis_split",
    "selection_metadata",
    "preprocessing_cohort",
    "participant_scope",
    "movie_segments",
    "movie_session",
    "training_runs",
    "evaluation_runs",
    "evaluation_role",
    "lag_seconds",
    "calibration_fractions",
    "hemisphere_alignment",
    "conditions",
]


def verify_cache(cache, e):
    """Check a hemisphere cache exists and matches the current settings."""
    manifest = cache / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"No calibration cache at {cache}; run stage 05 --action prepare first"
        )
    m = json.loads(manifest.read_text())
    from ._promises import parent_configuration

    current = parent_configuration(e)
    changed = [k for k in CACHE_KEYS if m["configuration"].get(k) != current.get(k)]
    if m.get("nuisance_configuration") != load_config(e["nuisance_config"]):
        changed.append("nuisance settings")
    if changed:
        raise ValueError(
            "The calibration cache was built with different settings ("
            + ", ".join(changed)
            + "); rerun stage 05 --action prepare"
        )
    features = pd.read_csv(cache / "features.csv")
    if (
        set(features.structure) != {m["hemisphere"]}
        or identity_hash(features) != m["identity_sha256"]
    ):
        raise ValueError("Cache mixes hemispheres or has changed vertex correspondence")
    return m


def fit(e, cache_root, model_root, fraction):
    if "ProMises" in e["methods"]:
        raise ValueError(
            "Use the CLI fit or fit-promises stage for the frozen-baseline ProMises extension"
        )
    if fraction not in e["calibration_fractions"]:
        raise ValueError("Unknown calibration fraction")
    root = model_root / budget_name(fraction)
    for code in ["L", "R"]:
        m = verify_cache(cache_root / budget_name(fraction) / code, e)
        if min(m["n_features"], m["common_training_observations"]) < max(
            e["srm_dimensions"]
        ):
            raise ValueError(
                "Configured SRM dimensions do not fit this hemisphere/budget; no silent K selection"
            )
    for code in ["L", "R"]:
        cache, dest = (cache_root / budget_name(fraction) / code, root / code)
        m = verify_cache(cache, e)
        fit_full_models(e, cache, dest)
        for condition in e["conditions"]:
            manifest = dest / condition / "manifest.json"
            info = json.loads(manifest.read_text())
            info["vt_feature_contract"] = m
            write_json(manifest, info)


def evaluate(
    e,
    cache_root,
    model_root,
    output,
    fraction,
    split="validation",
    bsc_min_references=None,
):
    if split not in {"validation", "final_test"}:
        raise ValueError("Choose one explicit evaluation split")
    if (
        e.get("participant_scope") == "reference_validation_only"
        and split != "validation"
    ):
        raise ValueError("Final-test participants are excluded from this rerun")
    d = split_table(e)
    evaluation_ids = d.loc[d.split_role.eq(split), "participant_id"].tolist()
    if output.exists():
        import shutil

        print("Replacing previous evaluation: " + str(output), flush=True)
        shutil.rmtree(output)
    for code in ["L", "R"]:
        cache, models = (
            cache_root / budget_name(fraction) / code,
            model_root / budget_name(fraction) / code,
        )
        m = verify_cache(cache, e)
        if not (models / "denoised/ProMises_manifest.json").is_file():
            raise FileNotFoundError(
                f"No fitted models in {models}; run stage 05 (native, srm, promises) first"
            )
        from ._promises import parent_configuration

        base_models = Path(parent_configuration(e)["output_dir"]) / "models" / budget_name(fraction) / code
        for name in ["denoised/manifest.json", "denoised/srm/manifest.json"]:
            if (base_models / name).read_text() != (models / name).read_text():
                raise ValueError(
                    "Native/SRM models were refitted after ProMises; rerun stage 05 promises"
                )
        native = json.loads((models / "denoised/manifest.json").read_text())
        source = native.get("vt_feature_contract", {})
        if (
            source.get("identity_sha256") != m["identity_sha256"]
            or source.get("built_at") != m.get("built_at")
        ):
            raise ValueError(
                "Native models were fitted from an older calibration cache; rerun stage 05 native, srm and promises"
            )
        srm = json.loads((models / "denoised/srm/manifest.json").read_text())
        if (
            srm.get("hemisphere") != m["hemisphere"]
            or srm.get("feature_identity_sha256") != m["identity_sha256"]
            or srm.get("cache_built_at") != m.get("built_at")
        ):
            raise ValueError(
                "SRM models were fitted from an older calibration cache; rerun stage 05 srm"
            )
        if "ProMises" in e["methods"]:
            pm = json.loads((models / "denoised/ProMises_manifest.json").read_text())
            if (
                pm["feature_identity_sha256"] != m["identity_sha256"]
                or pm.get("cache_built_at") != m.get("built_at")
                or pm["reference_ids"]
                != d.loc[d.split_role.eq("reference"), "participant_id"].tolist()
                or (pm["validation_ids"] != evaluation_ids)
                or (split != "validation")
            ):
                raise ValueError(
                    "ProMises models do not match the current cache/participants; rerun stage 05 promises"
                )
        evaluate_movies(
            e,
            cache,
            models,
            output / code,
            evaluation_ids=evaluation_ids,
            bsc_min_references=bsc_min_references,
        )
    write_json(
        output / "vt_manifest.json",
        {
            "status": "complete",
            "configuration": e,
            "participant_split": split,
            "evaluation_ids": evaluation_ids,
            "calibration_fraction": fraction,
            "hemisphere_alignment": "separate",
            "metric_policy": "Existing ISC/BSC/Frobenius definitions and per-hemisphere comparisons. No mixed-hemisphere map or automatic final-test selection.",
            "SRM_dimensions": "K per hemisphere; paired with that hemisphere reference-only PCA K",
        },
    )
