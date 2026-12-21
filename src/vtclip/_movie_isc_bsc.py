"""Pure held-out diagnostics. No map estimation, hyperparameter search or I/O.

Matrices are time x feature; all response transformations act on the right.
ISC is centered within each clip; BSC patterns never span clip boundaries.
"""
import json
import numpy as np
import pandas as pd

FISHER_EPS = 1e-12
NORM_EPS = 1e-12


def fisher(r):
    return np.arctanh(np.clip(r, -1 + FISHER_EPS, 1 - FISHER_EPS))


def reference_target(data, reference_ids, query_id):
    """A fixed reference set, excluding query_id even if roles overlap in a test."""
    ids = [sid for sid in reference_ids if sid != query_id]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("No distinct reference participants remain")
    if any((sid not in data for sid in ids)):
        raise ValueError("A required reference response is missing")
    shapes = {np.asarray(data[sid]).shape for sid in ids}
    if len(shapes) != 1:
        raise ValueError("Reference shapes/time correspondence differ")
    return (np.mean(np.stack([data[sid] for sid in ids]), axis=0), ids)


def paired_feature_isc(xa, ma, xf, mf):
    arrays = [np.asarray(a, dtype=np.float64) for a in (xa, ma, xf, mf)]
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 2:
        raise ValueError("ISC needs matching time x feature arrays")
    mask = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    n = mask.sum(axis=0)
    centered = []
    norms = []
    for a in arrays:
        mean = np.where(mask, a, 0).sum(axis=0) / np.maximum(n, 1)
        c = np.where(mask, a - mean, 0)
        centered.append(c)
        norms.append(np.sqrt(np.sum(c * c, axis=0)))
    valid = (n >= 4) & np.logical_and.reduce([v > NORM_EPS for v in norms])
    output = {"n_timepoints": n, "valid": valid}
    for arm, left, right in [("anat", 0, 1), ("functional", 2, 3)]:
        numerator = np.sum(centered[left] * centered[right], axis=0)
        denominator = norms[left] * norms[right]
        r = np.full(len(n), np.nan)
        np.divide(numerator, denominator, out=r, where=valid)
        output["r_" + arm] = np.clip(r, -1, 1)
    output["reason"] = np.where(
        n < 4,
        "fewer_than_four_paired_samples",
        np.where(valid, "", "constant_series_in_at_least_one_arm_or_target"),
    )
    output["valid_bsc_feature"] = valid & (n == arrays[0].shape[0])
    return output


def window_specs(n_timepoints, window_frames):
    if window_frames < 2:
        raise ValueError("A segment must contain at least two samples")
    return [
        (start, start + window_frames)
        for start in range(0, n_timepoints - window_frames + 1, window_frames)
    ]


def _normalized_patterns(data, features, windows):
    if not windows or not np.any(features):
        return (np.empty((len(windows), 0)), np.zeros(len(windows), dtype=bool))
    patterns = np.stack(
        [
            np.asarray(data[start:stop, features], dtype=np.float64).reshape(
                -1, order="C"
            )
            for start, stop in windows
        ]
    )
    finite = np.isfinite(patterns).all(axis=1)
    centered = patterns - patterns.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    valid = finite & (norm > NORM_EPS)
    normalized = np.zeros_like(centered)
    np.divide(centered, norm[:, None], out=normalized, where=valid[:, None])
    return (normalized, valid)


def paired_bsc(xa, ma, xf, mf, window_frames, features=None, window_mask=None):
    """Joint-valid windows and identical candidate IDs for both alignment arms.

    Primary candidates are all complete valid windows from this clip only.
    Sensitivity removes immediate nonmatching neighbors. At least two candidates
    are required; singleton tasks are excluded rather than called perfect BSC.
    """
    arrays = [np.asarray(a) for a in (xa, ma, xf, mf)]
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 2:
        raise ValueError("BSC needs matching time x feature arrays")
    if features is None:
        features = paired_feature_isc(*arrays)["valid_bsc_feature"]
    features = np.asarray(features, dtype=bool)
    windows = window_specs(len(xa), window_frames)
    normalized, valid = ([], [])
    for a in arrays:
        z, ok = _normalized_patterns(a, features, windows)
        normalized.append(z)
        valid.append(ok)
    common = np.logical_and.reduce(valid)
    if window_mask is not None:
        window_mask = np.asarray(window_mask, dtype=bool)
        if window_mask.shape != common.shape:
            raise ValueError("Retrieval window mask shape mismatch")
        common &= window_mask
    ids = np.flatnonzero(common)
    scores = [normalized[0] @ normalized[1].T, normalized[2] @ normalized[3].T]
    rows = []
    for variant in ["primary", "exclude_adjacent"]:
        for query, (start, stop) in enumerate(windows):
            candidates = (
                ids
                if variant == "primary"
                else ids[(ids == query) | (np.abs(ids - query) > 1)]
            )
            row = {
                "variant": variant,
                "query_segment": query,
                "start_index": start,
                "stop_index_exclusive": stop,
                "n_features": int(features.sum()),
                "candidate_ids": json.dumps(candidates.tolist(), separators=(",", ":")),
                "n_candidates": len(candidates),
                "query_valid": bool(common[query]),
                "valid": bool(common[query] and len(candidates) >= 2),
                "chance": 1 / len(candidates) if len(candidates) else np.nan,
                "reason": "",
            }
            if not common[query]:
                row["reason"] = "nonfinite_or_constant_pattern_or_no_paired_features"
            elif len(candidates) < 2:
                row["reason"] = "fewer_than_two_candidates"
            if row["valid"]:
                for arm, score in zip(["anat", "functional"], scores):
                    values = score[query, candidates]
                    best = int(np.argmax(values))
                    predicted = int(candidates[best])
                    row.update(
                        {
                            "predicted_" + arm: predicted,
                            "correct_" + arm: int(predicted == query),
                            "top_correlation_" + arm: float(values[best]),
                            "true_correlation_" + arm: float(score[query, query]),
                            "top_ties_" + arm: int(np.sum(values == values[best])),
                        }
                    )
            rows.append(row)
    window_rows = [
        {
            "segment_index": i,
            "start_index": start,
            "stop_index_exclusive": stop,
            "valid_pattern": bool(common[i]),
            "n_features": int(features.sum()),
            "reason": ""
            if common[i]
            else "nonfinite_or_constant_pattern_or_no_paired_features",
        }
        for i, (start, stop) in enumerate(windows)
    ]
    return (rows, window_rows)


def aggregate_isc(features):
    """Clipwise z -> length-weighted run feature r -> equal-run pooled feature r.

    Participant primary score is mean(feature r). Fisher-across-feature scoring
    is a separate sensitivity. All intermediate features/masks are exported.
    """
    rows = []
    for (sid, run, feature), data in features.groupby(
        ["participant_id", "run", "feature_index"], sort=True
    ):
        good = data.loc[data.valid]
        row = {
            "participant_id": sid,
            "scope": run,
            "feature_index": int(feature),
            "n_clips": len(good),
            "n_timepoints": int(good.n_timepoints.sum()),
            "weight": float((good.n_timepoints - 3).sum()),
            "valid": len(good) > 0,
        }
        for arm in ["anat", "functional"]:
            z = (
                float(
                    np.average(
                        fisher(good["r_" + arm].to_numpy()),
                        weights=good.n_timepoints - 3,
                    )
                )
                if len(good)
                else np.nan
            )
            row["z_" + arm] = z
            row["r_" + arm] = float(np.tanh(z))
        rows.append(row)
    run_features = pd.DataFrame(rows)
    pooled = []
    for (sid, feature), data in run_features.groupby(
        ["participant_id", "feature_index"], sort=True
    ):
        good = data.loc[data.valid]
        valid = set(good.scope) == {"03", "04"}
        row = {
            "participant_id": sid,
            "scope": "pooled",
            "feature_index": int(feature),
            "n_clips": int(good.n_clips.sum()),
            "n_timepoints": int(good.n_timepoints.sum()),
            "weight": 2.0 if valid else 0.0,
            "valid": valid,
        }
        for arm in ["anat", "functional"]:
            z = float(good["z_" + arm].mean()) if valid else np.nan
            row["z_" + arm] = z
            row["r_" + arm] = float(np.tanh(z))
        pooled.append(row)
    feature_summary = pd.concat([run_features, pd.DataFrame(pooled)], ignore_index=True)
    scores = []
    for (sid, scope), data in feature_summary.groupby(
        ["participant_id", "scope"], sort=True
    ):
        good = data.loc[data.valid]
        for metric in ["ISC", "ISC_fisher_features"]:
            row = {
                "participant_id": sid,
                "scope": scope,
                "metric": metric,
                "n_features": len(good),
                "n_timepoints_min": int(good.n_timepoints.min()) if len(good) else 0,
                "n_timepoints_max": int(good.n_timepoints.max()) if len(good) else 0,
            }
            for arm in ["anat", "functional"]:
                value = (
                    good["r_" + arm].mean()
                    if metric == "ISC"
                    else np.tanh(good["z_" + arm].mean())
                )
                row[arm] = float(value)
            row["gain"] = row["functional"] - row["anat"]
            scores.append(row)
    return (feature_summary, pd.DataFrame(scores))


def aggregate_bsc(predictions):
    rows = []
    for (sid, variant), data in predictions.groupby(
        ["participant_id", "variant"], sort=True
    ):
        for scope in ["03", "04", "pooled"]:
            subset = data if scope == "pooled" else data.loc[data.run.eq(scope)]
            good = subset.loc[subset.valid]
            row = {
                "participant_id": sid,
                "scope": scope,
                "metric": "BSC" if variant == "primary" else "BSC_exclude_adjacent",
                "n_queries": len(good),
                "n_excluded_queries": int((~subset.valid).sum()),
                "chance": float(good.chance.mean()),
                "min_candidates": int(good.n_candidates.min()) if len(good) else 0,
                "max_candidates": int(good.n_candidates.max()) if len(good) else 0,
            }
            for arm in ["anat", "functional"]:
                row[arm] = float(good["correct_" + arm].mean()) if len(good) else np.nan
                row["n_correct_" + arm] = (
                    int(good["correct_" + arm].sum()) if len(good) else 0
                )
            row["gain"] = row["functional"] - row["anat"]
            rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(anat, functional, draws=10000, seed=42):
    anat, functional = (
        np.asarray(anat, dtype=float),
        np.asarray(functional, dtype=float),
    )
    if anat.shape != functional.shape or anat.ndim != 1 or (not len(anat)):
        raise ValueError(
            "Paired bootstrap requires matching nonempty participant vectors"
        )
    if not np.isfinite(anat).all() or not np.isfinite(functional).all():
        raise ValueError("Invalid participant metrics must be explicitly reported")
    indices = np.random.default_rng(seed).integers(
        0, len(anat), size=(draws, len(anat))
    )
    values = np.mean((functional - anat)[indices], axis=1)
    return np.quantile(values, [0.025, 0.975], method="linear")


def summarize(scores, original_ids, evaluation_ids, draws=10000, seed=42):
    groups = {
        "all": set(evaluation_ids),
        "original": set(original_ids),
        "new": set(evaluation_ids) - set(original_ids),
    }
    rows = []
    for (metric, scope), data in scores.groupby(["metric", "scope"], sort=True):
        if data.participant_id.duplicated().any():
            raise ValueError("Repeated participant within metric/scope")
        for group, ids in groups.items():
            good = data.loc[data.participant_id.isin(ids)].sort_values("participant_id")
            if set(good.participant_id) != ids:
                raise ValueError(
                    f"Missing participant metrics for {metric}/{scope}/{group}"
                )
            paired_valid = np.isfinite(good.anat) & np.isfinite(good.functional)
            invalid_ids = good.loc[~paired_valid, "participant_id"].tolist()
            valid = good.loc[paired_valid]
            a, f = (valid.anat.to_numpy(), valid.functional.to_numpy())
            ci = paired_bootstrap(a, f, draws, seed) if len(valid) else [np.nan, np.nan]
            d = f - a
            row = {
                "metric": metric,
                "scope": scope,
                "group": group,
                "n_participants": len(good),
                "n_valid_participants": len(valid),
                "n_invalid_participants": len(invalid_ids),
                "invalid_participant_ids": ";".join(invalid_ids),
                "anat_mean": float(np.mean(a)) if len(a) else np.nan,
                "anat_sd": float(np.std(a, ddof=1)) if len(a) > 1 else np.nan,
                "functional_mean": float(np.mean(f)) if len(f) else np.nan,
                "functional_sd": float(np.std(f, ddof=1)) if len(f) > 1 else np.nan,
                "mean_gain": float(np.mean(d)) if len(d) else np.nan,
                "median_gain": float(np.median(d)) if len(d) else np.nan,
                "percent_positive": float(100 * np.mean(d > 0)) if len(d) else np.nan,
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "bootstrap_draws": draws,
                "bootstrap_seed": seed,
                "bootstrap_unit": "participant",
                "conditional_on_fixed_reference": True,
                "participant_ids": ";".join(good.participant_id),
            }
            if "chance" in good:
                row["chance_mean"] = float(good.chance.mean())
            if "n_queries" in good and good.n_queries.notna().any():
                row["queries_min"] = int(good.n_queries.min())
                row["queries_max"] = int(good.n_queries.max())
            rows.append(row)
    return pd.DataFrame(rows)
