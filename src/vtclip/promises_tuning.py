"""Optional, calibration-only ProMises tuning; no large artifacts are written.

The evaluation command replays the locked final fit in memory. This deliberately
trades one extra fit for avoiding another set of dense participant maps on disk.
"""
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info

from ._promises import fit_template, fit_query, normalized_inputs, COMMIT
from ._movie_alignment_base import score
from ._vt_features import identity_hash
from ._cortical_geometry import HEMIS

PIPELINE = Path(__file__).resolve().parents[2]
FILES = ["tuning.json", "convergence.csv", "cv_scores.csv", "cv_summary.csv", "fit_summary.csv", "report.html"]
EVALUATION_FILES = ["paired_performance.csv", "performance_summary.csv", "evaluation_qc.csv", "evaluation.json"]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def signature(path):
    path = Path(path).resolve()
    result = {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    if path.suffix in {".json", ".csv", ".py"}:
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def digest(array):
    a = np.asarray(array)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def validate(c, *, require_cv=True):
    grid = c["strength_grid"]
    if (not grid or grid != sorted(set(grid)) or grid[0] != 0
            or any(not np.isfinite(k) or k < 0 for k in grid)):
        raise ValueError("Use a sorted, unique, nonnegative strength grid including zero")
    integers = ["max_iterations", "expected_references", "expected_validation", "expected_final_test", "expected_calibration_clips"]
    if require_cv:
        integers += ["cv_query_references", "minimum_fold_frames"]
    for key in integers:
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError("Positive integer required: " + key)
    if require_cv and c["cv_query_references"] >= c["expected_references"] - 1:
        raise ValueError("At least two template references must remain in CV")
    for key in ["tolerance", "relative_tolerance", "mapping_tolerance"]:
        if c[key] is not None and (not np.isfinite(c[key]) or c[key] <= 0):
            raise ValueError("Invalid convergence tolerance: " + key)
    if c["tolerance"] is None or type(c["require_convergence"]) is not bool:
        raise ValueError("Absolute tolerance and explicit convergence policy required")
    if not c["hemispheres"] or len(set(c["hemispheres"])) != len(c["hemispheres"]) or not set(c["hemispheres"]) <= {"L", "R"}:
        raise ValueError("Use separate L/R hemispheres")


def scope(c, pipeline=PIPELINE, *, require_cv=True):
    """Read role/configuration metadata only; no held-out responses/outcomes."""
    validate(c, require_cv=require_cv)
    run = Path(c["source_run"]).expanduser()
    run = (run if run.is_absolute() else pipeline / run).resolve()
    tag = c["validation_tag"]
    if not tag.startswith("validation_") or Path(tag).name != tag:
        raise ValueError("Only a validation_* source is allowed")
    folder = run / "promises/movie/fraction-1" / tag
    vm = read_json(folder / "vt_manifest.json")
    e = vm["configuration"]
    split = pd.read_csv(run / "cache/analysis_split.csv", dtype=str)
    refs = split.loc[split.split_role.eq("reference"), "participant_id"].tolist()
    ids = split.loc[split.split_role.eq("validation"), "participant_id"].tolist()
    if (split.participant_id.duplicated().any() or not split.session_id.eq("ses-01").all()
            or len(refs) != c["expected_references"] or len(ids) != c["expected_validation"]
            or int(split.split_role.eq("final_test").sum()) != c["expected_final_test"]
            or not split.split_role.isin(["reference", "validation", "final_test"]).all()
            or set(refs) & set(ids) or vm["evaluation_ids"] != ids
            or vm["status"] != "complete" or vm["participant_split"] != "validation"
            or vm["calibration_fraction"] != 1 or e["training_runs"] != ["01", "02"]
            or e["evaluation_runs"] != ["03", "04"] or e["movie_session"] != "ses-01"
            or e["participant_scope"] != "reference_validation_only" or e["conditions"] != ["denoised"]
            or e["promises"]["scaling"] is not False or e["promises"]["reflection"] is not True
            or e["promises"]["upstream_commit"] != COMMIT
            or e["promises"]["geometry_subject"] in set(split.participant_id)):
        raise ValueError("Source must be the frozen fraction-1 reference/validation ProMises design")
    for key, expected in [("cache_dir", run / "cache"), ("output_dir", run / "promises")]:
        if Path(e[key]).resolve() != expected:
            raise ValueError("Stale source path: " + key)
    return {"run": run, "folder": folder, "refs": refs, "ids": ids, "e": e,
            "inputs": [signature(run / "cache/analysis_split.csv"), signature(folder / "vt_manifest.json")]}


def clip_folds(segments, common, expected):
    """Whole clips on the existing lag/censoring-aware common training clock."""
    common = np.asarray(common)
    if common.ndim != 1 or common.dtype != bool:
        raise ValueError("Invalid synchronized calibration mask")
    labels, movies = [], []
    for run in ["01", "02"]:
        for row in segments.loc[segments.run.eq(run)].sort_values("video_n").itertuples():
            movies.append(row.video)
            labels.extend([row.video] * int(row.sampled_TRs))
    if len(movies) != expected or len(set(movies)) != expected or len(labels) != len(common):
        raise ValueError("Calibration clip identities/count/grid differ")
    labels = np.asarray(labels)[common]
    return [(movie, labels != movie, labels == movie) for movie in movies]


def calibration_source(s, hemi, c, *, include_folds=True):
    """Open calibration member arrays only. The movie archive is never opened."""
    cache = s["run"] / "cache/fraction-1" / hemi
    models = s["run"] / "promises/models/fraction-1" / hemi / "denoised"
    m, original = read_json(cache / "manifest.json"), read_json(models / "ProMises_manifest.json")
    features = pd.read_csv(cache / "features.csv")
    identity = identity_hash(features)
    if (m["status"] != "complete" or m["calibration_fraction"] != 1
            or m["identity_sha256"] != identity or set(features.structure) != {HEMIS[["L", "R"].index(hemi)]}
            or original["status"] != "complete" or original["cache_built_at"] != m["built_at"]
            or original["feature_identity_sha256"] != identity or original["reference_ids"] != s["refs"]
            or original["validation_ids"] != s["ids"] or original["final_test_loaded"]
            or original["upstream_commit"] != COMMIT
            or original["scaling"] is not False or original["reflection"] is not True):
        raise ValueError("Original ProMises/cache/role/feature provenance differs")
    prior = np.load(models / "promises_fit/spatial_prior.npy", allow_pickle=False)
    info = read_json(models / "promises_fit/prior.json")
    if (prior.shape != (len(features), len(features)) or not np.isfinite(prior).all()
            or np.any(prior < 0) or np.any(prior > 1 + 1e-12)
            or not np.allclose(prior, prior.T, rtol=0, atol=1e-12)
            or not np.allclose(np.diag(prior), 1, rtol=0, atol=1e-12)
            or info["identity_sha256"] != identity
            or info["length_scale_mm"] != s["e"]["promises"]["distance_scale_mm"]):
        raise ValueError("Saved unnormalized anatomical prior differs")
    common = np.load(cache / "common_training_valid.npy", allow_pickle=False)
    segments = pd.read_csv(cache / "segments.csv", dtype={"run": str})
    folds = clip_folds(segments, common, c["expected_calibration_clips"]) if include_folds else []
    path = cache / "denoised_training.npz"
    with np.load(path, allow_pickle=False) as f:
        if f["reference_ids"].tolist() != s["refs"] or f["evaluation_ids"].tolist() != s["ids"]:
            raise ValueError("Calibration archive roles differ")
        reference = {sid: f["X_" + sid].astype(float) for sid in s["refs"]}
    for x in reference.values():
        if x.shape != (int(common.sum()), len(features)) or not np.isfinite(x).all():
            raise ValueError("Invalid calibration dimensions/observations")
    # Movie archive is only stat'ed here, never opened during tuning. This
    # binds subsequent evaluation to the same saved preprocessing/cache.
    paths = [cache / name for name in ["manifest.json", "features.csv", "segments.csv", "common_training_valid.npy", "denoised_training.npz", "denoised_movies.npz"]]
    paths += [models / "ProMises_manifest.json", models / "ProMises.npz", models / "promises_fit/prior.json", models / "promises_fit/spatial_prior.npy"]
    return {"cache": cache, "models": models, "prior": prior, "prior_info": info, "original": original,
            "reference": reference, "folds": folds, "common_digest": digest(common), "inputs": [signature(p) for p in paths]}


def fit(data, prior, strength, c, label):
    diagnostics = []
    def progress(iteration, change):
        print(f"{label} k={strength:g} iteration={iteration} absolute_change={change:.6g}", flush=True)
    template, maps, _ = fit_template(data, prior, strength, c["max_iterations"], c["tolerance"],
                                   False, progress, diagnostics=diagnostics,
                                   relative_tolerance=c["relative_tolerance"], mapping_tolerance=c["mapping_tolerance"])
    rows = [{**label_fields(label), "strength": float(strength), **d} for d in diagnostics]
    return template, maps, rows


def label_fields(label):
    hemi, stage, fold = label.split("|", 2)
    return {"hemisphere": hemi, "stage": stage, "fold": fold}


def select_strength(scores, require_convergence=True):
    # Average queries within each clip, then average clips equally. The repeated
    # query/clip cells are not independent biological replicates.
    folds = scores.groupby(["strength", "fold"], sort=True).agg(
        agreement=("agreement", "mean"), converged=("converged", "all"))
    summary = folds.groupby("strength").agg(mean_agreement=("agreement", "mean"),
        clip_sd=("agreement", "std"), n_clips=("agreement", "size"), all_converged=("converged", "all")).reset_index()
    if not np.isfinite(scores.agreement).all():
        return None, summary, "nonfinite calibration CV score"
    if require_convergence and not summary.all_converged.all():
        return None, summary, "CV iteration limit reached; increase max_iterations before selection/evaluation"
    return float(summary.sort_values(["mean_agreement", "strength"], ascending=[False, True]).iloc[0].strength), summary, "selected"


def final_fit(s, source, hemi, strength, c, *, retain=False):
    template, rotations, trace = fit([source["reference"][sid] for sid in s["refs"]], source["prior"], strength, c, f"{hemi}|updated_final|all")
    maps = dict(zip(s["refs"], rotations))
    with np.load(source["cache"] / "denoised_training.npz", allow_pickle=False) as f:
        for sid in s["ids"]:
            x = f["X_" + sid].astype(float)
            if x.shape != template.shape or not np.isfinite(x).all():
                raise ValueError("Invalid validation CALIBRATION response")
            maps[sid] = fit_query(x, template, source["prior"], strength)
    errors = [float(np.linalg.norm(r.T @ r - np.eye(len(r)))) for r in maps.values()]
    if max(errors) > 1e-8:
        raise ValueError("ProMises orthogonality failed")
    summary = {"hemisphere": hemi, "stage": "updated_final", "strength": strength,
               "iterations": len(trace), "converged": trace[-1]["converged"],
               "stop_reason": "converged" if trace[-1]["converged"] else "iteration_limit",
               "maximum_orthogonality_error": max(errors),
               "mean_calibration_agreement": float(np.mean([score(x @ maps[sid], template) for x, sid in
                   zip(normalized_inputs([source["reference"][sid] for sid in s["refs"]]), s["refs"])])),
               "objective": trace[-1]["objective"], "data_loss": trace[-1]["data_loss"],
               "prior_penalty": trace[-1]["prior_penalty"], "template_digest": digest(template),
               **{key: trace[-1][key] for key in ["absolute_template_change", "relative_template_change", "mapping_change_max"]},
               "mapping_digests": {sid: digest(r) for sid, r in maps.items()}}
    return (maps if retain else None), summary, trace


def code_signatures():
    return [signature(Path(__file__).parent / name) for name in
            ["promises_tuning.py", "_promises.py", "_movie_isc_bsc.py", "_vt_comparison.py"]]


def tune(c, output, pipeline=PIPELINE):
    s = scope(c, pipeline)
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(s["run"]) or s["run"].is_relative_to(output):
        raise ValueError("Tuning must write outside the historical source run")
    convergence, cv, summaries, fits, hemispheres = [], [], [], [], []
    common_digest = None
    with threadpool_limits(limits=1):
        for hemi in c["hemispheres"]:
            source = calibration_source(s, hemi, c)
            if common_digest is not None and common_digest != source["common_digest"]:
                raise ValueError("Hemisphere calibration frame eligibility differs")
            common_digest = source["common_digest"]
            reference, prior, old = source["reference"], source["prior"], source["original"]
            original_settings = {**c, **{k: s["e"]["promises"][k] for k in ["max_iterations", "tolerance"]},
                                 "relative_tolerance": None, "mapping_tolerance": None}
            template, rotations, trace = fit(list(reference.values()), prior, old["selected_strength"], original_settings, f"{hemi}|original_final|all")
            with np.load(source["models"] / "ProMises.npz", allow_pickle=False) as f:
                if not np.allclose(template, f["common_response"], rtol=1e-10, atol=1e-12):
                    raise ValueError("Original full-calibration replay differs from saved template")
            if not np.allclose([r["absolute_template_change"] for r in trace], old["template_changes"], rtol=1e-10, atol=1e-12):
                raise ValueError("Original iteration trace could not be reproduced")
            fits.append({"hemisphere": hemi, "stage": "original_final", "strength": old["selected_strength"],
                "iterations": len(trace), "converged": old["converged"],
                "stop_reason": "converged" if old["converged"] else "iteration_limit",
                "maximum_orthogonality_error": old.get("max_orthogonality_error"),
                **{key: trace[-1][key] for key in ["absolute_template_change", "relative_template_change", "mapping_change_max"]},
                "mean_calibration_agreement": float(np.mean([score(x @ r, template) for x, r in zip(normalized_inputs(list(reference.values())), rotations)])),
                **{key: trace[-1][key] for key in ["objective", "data_loss", "prior_penalty"]}})
            convergence.extend(trace)
            del template, rotations
            count = c["cv_query_references"]
            train_ids, query_ids = s["refs"][:-count], s["refs"][-count:]
            hemi_cv = []
            for movie, train, check in source["folds"]:
                if min(int(train.sum()), int(check.sum())) < c["minimum_fold_frames"]:
                    raise ValueError("Insufficient synchronized observations for clip " + movie)
                fold_inputs = {}
                for sid, x in reference.items():
                    mean, sd = x[train].mean(axis=0), x[train].std(axis=0)
                    if not np.isfinite(sd).all() or (sd < 1e-6).any():
                        raise ValueError("Constant fold-fitting feature; no feature dropping")
                    fold_inputs[sid] = ((x[train] - mean) / sd, (x[check] - mean) / sd)
                for strength in c["strength_grid"]:
                    template, rr, trace = fit([fold_inputs[sid][0] for sid in train_ids], prior, strength, c, f"{hemi}|cv|{movie}")
                    maps = dict(zip(train_ids, rr))
                    target = np.mean([fold_inputs[sid][1] @ maps[sid] for sid in train_ids], axis=0)
                    anatomical = np.mean([fold_inputs[sid][1] for sid in train_ids], axis=0)
                    for sid in query_ids:
                        r = fit_query(fold_inputs[sid][0], template, prior, strength)
                        hemi_cv.append({"hemisphere": hemi, "strength": strength, "fold": movie, "participant_id": sid,
                            "agreement": score(fold_inputs[sid][1] @ r, target),
                            "anatomical_agreement": score(fold_inputs[sid][1], anatomical),
                            "training_frames": int(train.sum()), "checking_frames": int(check.sum()),
                            "iterations": len(trace), "converged": trace[-1]["converged"]})
                    convergence.extend(trace)
                    del maps, rr, template, target, r
            selected, summary, reason = select_strength(pd.DataFrame(hemi_cv), c["require_convergence"])
            summary["hemisphere"] = hemi
            summaries.append(summary)
            cv.extend(hemi_cv)
            final_summary = None
            if selected is not None:
                _, final_summary, trace = final_fit(s, source, hemi, selected, c)
                convergence.extend(trace)
                fits.append({k: v for k, v in final_summary.items() if k not in {"mapping_digests", "template_digest"}})
                if c["require_convergence"] and not final_summary["converged"]:
                    reason = "Final iteration limit reached; increase max_iterations before evaluation"
            hemispheres.append({"hemisphere": hemi, "selected_strength": selected, "selection_status": reason,
                "CV_template_reference_ids": train_ids, "CV_query_reference_ids": query_ids,
                "common_mask_digest": source["common_digest"], "prior_info": source["prior_info"],
                "prior_digest": digest(prior), "prior_frobenius": float(np.linalg.norm(prior)),
                "prior_diagonal_min": float(np.diag(prior).min()), "prior_diagonal_max": float(np.diag(prior).max()),
                "final_fit": final_summary, "inputs": source["inputs"]})
            del source, reference, prior, fold_inputs
    ready = all(h["selection_status"] == "selected" for h in hemispheres)
    metadata = {"analysis": "promises_tuning_v1", "status": "ready_for_evaluation" if ready else "blocked_nonconvergence", "configuration": c,
        "tuned_at_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": {name: version(name) for name in ["numpy", "scipy", "pandas", "matplotlib", "threadpoolctl"]},
        "BLAS_threads_during_fitting": 1,
        "BLAS_libraries": [{key: value for key, value in info.items() if key != "num_threads"} for info in threadpool_info()],
        "source_run": str(s["run"]), "reference_ids": s["refs"], "validation_ids": s["ids"], "hemispheres": hemispheres,
        "original_optimizer_settings": {key: s["e"]["promises"].get(key) for key in
                                        ["max_iterations", "tolerance", "strength_grid", "cv_query_references"]},
        "inputs": s["inputs"], "code": code_signatures(), "final_test_results_or_responses_read": False,
        "heldout_responses_or_outcomes_used_for_selection": False, "large_arrays_or_maps_saved": False,
        "strength_convention": "polar(X_normalized.T @ template + k * F), F=existing exp(-distance_mm/5mm), no row/spectral normalization",
        "objective": "0.5 sum_i ||X_i R_i - M||_F^2 - k sum_i tr(F.T R_i), R_i.T R_i=I; scaling=False, reflection=True",
        "selection": "Reference-only leave-one-calibration-clip-out; fit-only feature mean/SD; last fixed reference queries; equal clip means, smallest k on exact ties",
        "replay": "Final fit/maps held only in memory; evaluation repeats final fit with one BLAS thread and checks exact digests before opening held-out arrays"}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(convergence).to_csv(output / "convergence.csv", index=False)
    pd.DataFrame(cv).to_csv(output / "cv_scores.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(output / "cv_summary.csv", index=False)
    pd.DataFrame(fits).to_csv(output / "fit_summary.csv", index=False)
    # An explicit retune invalidates only this experiment's old evaluation.
    for name in EVALUATION_FILES:
        (output / name).unlink(missing_ok=True)
    write_json(output / "tuning.json", metadata)
    from ._report_promises_tuning import render
    render(output)
    if not ready:
        raise ValueError("Tuning did not converge. Inspect report.html and increase max_iterations; no evaluation was run")
    return metadata


def fixed_support(s, source, hemi, *, feature_counts=None):
    """Original validation-only feature eligibility and retrieval candidates."""
    folder = s["folder"] / hemi
    m = read_json(folder / "manifest.json")
    if (m["status"] != "complete" or m["fixed_references"] != s["refs"] or m["evaluation_ids"] != s["ids"]
            or m["final_test_response_arrays_loaded"] or not m["maps_frozen_before_evaluation"]
            or Path(m["cache_manifest"]).resolve() != (source["cache"] / "manifest.json").resolve()):
        raise ValueError("Original validation evaluation provenance differs")
    candidates = pd.read_csv(folder / "shared_candidate_sets.csv", dtype={"run": str, "participant_id": str})
    candidates = candidates.loc[candidates.phase.eq("unseen_movie")]
    if not set(candidates.participant_id) == set(s["ids"]) or not set(candidates.run) == {"03", "04"}:
        raise ValueError("Unexpected candidate participants/runs")
    masks = {}
    for row in candidates.itertuples():
        key = (row.participant_id, row.run, row.movie)
        if key in masks or row.minimum_references != m["minimum_references"]:
            raise ValueError("Ambiguous candidate or minimum-reference definition")
        ids = json.loads(row.joint_window_ids)
        mask = np.zeros(int(row.n_windows), dtype=bool)
        if len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < len(mask) for i in ids):
            raise ValueError("Invalid original candidate IDs")
        mask[ids] = True
        masks[key] = mask
    counts = {"ProMises": source["prior"].shape[0]} if feature_counts is None else feature_counts
    parts = []
    for chunk in pd.read_csv(folder / "isc_feature_clips.csv.gz", dtype={"run": str, "participant_id": str}, chunksize=100_000):
        parts.append(chunk.loc[chunk.phase.eq("unseen_movie") & chunk.method.isin(counts)])
    features = pd.concat(parts, ignore_index=True)
    fixed = {}
    for keys, group in features.groupby(["participant_id", "run", "movie", "method"], sort=False):
        g = group.sort_values("feature_index")
        if not np.array_equal(g.feature_index, np.arange(counts[keys[3]])):
            raise ValueError("Original ISC feature identities differ")
        valid = g.valid.astype(str).str.lower()
        if not valid.isin(["true", "false"]).all():
            raise ValueError("Invalid saved ISC validity flag")
        fixed[keys] = valid.eq("true").to_numpy()
    if set(fixed) != {(*key, method) for key in masks for method in counts}:
        raise ValueError("Original feature/candidate records are unmatched")
    return masks, fixed, m["minimum_references"]


def paired_results(original, updated, hemisphere):
    keys = ["participant_id", "scope", "metric"]
    def keep(d):
        return d.loc[d.phase.eq("unseen_movie") & d.scope.eq("pooled") & d.method.eq("ProMises")
                     & d.metric.isin(["BSC", "ISC", "Frobenius"]), keys + ["anat", "functional"]]
    a, b = keep(original), keep(updated)
    d = a.merge(b, on=keys, suffixes=("_original", "_updated"), validate="one_to_one", how="outer", indicator=True)
    if not d._merge.eq("both").all():
        raise ValueError("Unmatched original/updated participant outcomes")
    if not np.allclose(d.anat_original, d.anat_updated, rtol=1e-9, atol=1e-10, equal_nan=True):
        raise ValueError("Anatomical baseline changed: feature/frame/aggregation imbalance")
    if not np.array_equal(np.isfinite(d.functional_original), np.isfinite(d.functional_updated)):
        raise ValueError("Original/updated outcome eligibility differs")
    d = d.rename(columns={"anat_original": "anatomical", "functional_original": "original", "functional_updated": "updated"})
    d = d.drop(columns=["anat_updated", "_merge"])
    d["hemisphere"] = hemisphere
    d["original_gain"] = d.original - d.anatomical
    d["updated_gain"] = d.updated - d.anatomical
    d["updated_minus_original"] = d.updated - d.original
    return d


def performance_summary(paired, e):
    from ._movie_isc_bsc import paired_bootstrap
    rows = []
    for (hemi, metric), group in paired.groupby(["hemisphere", "metric"], sort=False):
        good = group.loc[np.isfinite(group[["anatomical", "original", "updated"]]).all(axis=1)].sort_values("participant_id")
        row = {"hemisphere": hemi, "metric": metric, "n_participants": len(group), "n_paired": len(good)}
        for col in ["anatomical", "original", "updated", "original_gain", "updated_gain", "updated_minus_original"]:
            row[col + "_mean"] = float(good[col].mean())
        for left, right, name in [("anatomical", "original", "original_gain"),
                                  ("anatomical", "updated", "updated_gain"), ("original", "updated", "updated_minus_original")]:
            ci = paired_bootstrap(good[left].to_numpy(), good[right].to_numpy(), e["bootstrap_draws"], e["seed"]) if len(good) else [np.nan, np.nan]
            row[name + "_ci_low"], row[name + "_ci_high"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(c, output, pipeline=PIPELINE):
    """Replay locked settings, then evaluate once; no selection is performed."""
    from ._vt_comparison import evaluate_movies
    m = read_json(output / "tuning.json")
    if m["status"] != "ready_for_evaluation" or m["configuration"] != c:
        raise ValueError("A completed, matching calibration-only tuning run is required")
    if any(m["software"][name] != version(name) for name in ["numpy", "scipy"]):
        raise ValueError("Use the same NumPy/SciPy versions as calibration tuning for exact replay")
    for p in m["inputs"] + m["code"] + [p for h in m["hemispheres"] for p in h["inputs"]]:
        if signature(p["path"]) != p:
            raise ValueError("Locked source/code changed since tuning: " + p["path"])
    s = scope(c, pipeline)
    all_paired, all_qc, inputs = [], [], []
    with threadpool_limits(limits=1):
        for h in m["hemispheres"]:
            hemi = h["hemisphere"]
            source = calibration_source(s, hemi, c)
            maps, replay, _ = final_fit(s, source, hemi, h["selected_strength"], c, retain=True)
            if (replay["template_digest"] != h["final_fit"]["template_digest"]
                    or replay["mapping_digests"] != h["final_fit"]["mapping_digests"]):
                raise ValueError("Final-fit replay differed; held-out arrays were not opened. Check software/BLAS provenance")
            candidates, features, minimum = fixed_support(s, source, hemi)
            def transform(x, sid, method, models, condition):
                if sid not in s["refs"] + s["ids"]:
                    raise ValueError("Protected participant")
                if method == "anatomical":
                    return x
                if method != "ProMises" or condition != "denoised":
                    raise ValueError("This optional experiment only changes ProMises")
                return x @ maps[sid]
            e = {**s["e"], "methods": ["ProMises"]}
            # The unchanged evaluator writes its diagnostic CSVs temporarily;
            # none of the feature/prediction tables or fitted maps are retained.
            with tempfile.TemporaryDirectory(prefix="vtclip-promises-evaluation-") as tmp:
                dest = Path(tmp) / "evaluation"
                evaluate_movies(e, source["cache"], source["models"].parent, dest, s["ids"], minimum,
                    transform=transform, fixed_candidates=candidates, fixed_features=features,
                    phases=[("unseen_movie", ["03", "04"])])
                updated = pd.read_csv(dest / "participant_metrics.csv", dtype={"participant_id": str, "scope": str})
                folder = s["folder"] / hemi
                original = pd.read_csv(folder / "participant_metrics.csv", dtype={"participant_id": str, "scope": str})
                paired = paired_results(original, updated, hemi)
                if set(paired.participant_id) != set(s["ids"]) or len(paired) != 3 * len(s["ids"]):
                    raise ValueError("Incomplete validation participant/metric pairing")
                all_paired.append(paired)
                old_qc = pd.read_csv(folder / "evaluation_coverage.csv", dtype={"participant_id": str, "run": str})
                old_qc = old_qc.loc[old_qc.phase.eq("unseen_movie") & old_qc.method.eq("ProMises")]
                new_qc = pd.read_csv(dest / "evaluation_coverage.csv", dtype={"participant_id": str, "run": str})
                keys = ["participant_id", "run", "movie"]
                qc = old_qc.merge(new_qc, on=keys, suffixes=("_original", "_updated"), validate="one_to_one", how="outer", indicator=True)
                if not qc._merge.eq("both").all():
                    raise ValueError("Unmatched movie QC")
                fields = ["eligible_frames", "grid_frames", "minimum_references", "complete_39frame_queries", "valid_BSC_queries", "n_candidates"]
                for field in fields:
                    if not np.array_equal(qc[field + "_original"], qc[field + "_updated"]):
                        raise ValueError("Original/updated eligibility imbalance: " + field)
                compact = new_qc[keys + fields].copy()
                compact["hemisphere"], compact["support_identical"] = hemi, True
                compact["candidate_mask_digest"] = [digest(candidates[tuple(row)]) for row in compact[keys].itertuples(index=False, name=None)]
                all_qc.append(compact)
                inputs.extend(signature(folder / name) for name in ["manifest.json", "participant_metrics.csv", "evaluation_coverage.csv", "shared_candidate_sets.csv", "isc_feature_clips.csv.gz"])
            del maps, source, features
    paired = pd.concat(all_paired, ignore_index=True)
    paired.to_csv(output / "paired_performance.csv", index=False)
    performance_summary(paired, s["e"]).to_csv(output / "performance_summary.csv", index=False)
    pd.concat(all_qc, ignore_index=True).to_csv(output / "evaluation_qc.csv", index=False)
    write_json(output / "evaluation.json", {"status": "complete", "configuration": c,
        "evaluated_at_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "participant_bootstrap_draws": s["e"]["bootstrap_draws"], "participant_bootstrap_seed": s["e"]["seed"],
        "source_inputs": inputs, "tuning_signature": signature(output / "tuning.json"),
        "source_movie_archives": [signature(s["run"] / "cache/fraction-1" / h / "denoised_movies.npz") for h in c["hemispheres"]],
        "selection_uses_heldout": False, "final_test_results_or_responses_read": False,
        "final_fit_replay_digests_match": True, "candidate_and_frame_support_identical": True,
        "original_results_reused": True, "maps_or_imaging_arrays_saved": False,
        "uncertainty": "Paired participant bootstrap with original pipeline seed/draws; conditional on shared reference templates, selected k and fixed movies"})
    from ._report_promises_tuning import render
    render(output)
