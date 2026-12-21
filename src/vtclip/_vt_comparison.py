"""Jointly paired VT evaluation with one minimum-reference rule for all metrics."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from ._aim1_update_utils import write_json
from ._movie_alignment_base import score
from ._movie_isc_bsc import (
    paired_feature_isc,
    paired_bsc,
    aggregate_isc,
    aggregate_bsc,
    paired_bootstrap,
)


def reference_target(arrays, source_present, minimum):
    stack = np.stack(arrays)
    actual = np.isfinite(stack).all(axis=2)
    if not np.array_equal(actual, source_present):
        raise ValueError("A frozen transformation changed source QC availability")
    counts = source_present.sum(axis=0)
    target = np.where(source_present[:, :, None], stack, 0).sum(axis=0) / np.maximum(
        counts[:, None], 1
    )
    target[counts < minimum] = np.nan
    return target


def joint_candidates(values_by_method, features_by_method, window_frames=39):
    masks = []
    for method, values in values_by_method.items():
        _, windows = paired_bsc(
            *values, window_frames, features=features_by_method[method]
        )
        masks.append(np.array([row["valid_pattern"] for row in windows], dtype=bool))
    if not masks:
        raise ValueError("No methods for joint retrieval comparison")
    return np.logical_and.reduce(masks)


def _append(table, path):
    if path.name == "bsc_predictions.csv.gz":
        columns = [
            "participant_id",
            "run",
            "movie",
            "movie_n",
            "variant",
            "query_segment",
            "start_index",
            "stop_index_exclusive",
            "n_features",
            "candidate_ids",
            "n_candidates",
            "query_valid",
            "valid",
            "chance",
            "reason",
        ]
        columns += [
            prefix + "_" + arm
            for arm in ["anat", "functional"]
            for prefix in [
                "predicted",
                "correct",
                "top_correlation",
                "true_correlation",
                "top_ties",
            ]
        ]
        table = table.reindex(columns=[*columns, "condition", "method", "phase"])
    table.to_csv(
        path, index=False, mode="a", header=not path.exists(), compression="gzip"
    )


def _frob_rows(rows, ids, runs):
    results = []
    for sid in ids:
        runmeans = []
        for run in runs:
            good = [
                r
                for r in rows
                if r["participant_id"] == sid
                and r["run"] == run
                and np.isfinite(r["anat"])
                and np.isfinite(r["functional"])
            ]
            means = {
                arm: float(
                    np.average(
                        [r[arm] for r in good],
                        weights=[r["n_timepoints"] for r in good],
                    )
                )
                if good
                else np.nan
                for arm in ["anat", "functional"]
            }
            results.append(
                {
                    "participant_id": sid,
                    "scope": run,
                    "metric": "Frobenius",
                    **means,
                    "n_timepoints": sum((r["n_timepoints"] for r in good)),
                }
            )
            runmeans.append(means)
        results.append(
            {
                "participant_id": sid,
                "scope": "pooled",
                "metric": "Frobenius",
                **{
                    arm: float(np.mean([r[arm] for r in runmeans]))
                    for arm in ["anat", "functional"]
                },
            }
        )
    return results


def _pairwise(scores, e):
    absolute = []
    for row in scores.to_dict("records"):
        absolute.append(
            {
                "participant_id": row["participant_id"],
                "phase": row["phase"],
                "scope": row["scope"],
                "metric": row["metric"],
                "method": row["method"],
                "value": row["functional"],
            }
        )
        if row["method"] == "ProMises":
            absolute.append(
                {
                    "participant_id": row["participant_id"],
                    "phase": row["phase"],
                    "scope": row["scope"],
                    "metric": row["metric"],
                    "method": "anatomical",
                    "value": row["anat"],
                }
            )
        elif row["method"].startswith("SRM"):
            absolute.append(
                {
                    "participant_id": row["participant_id"],
                    "phase": row["phase"],
                    "scope": row["scope"],
                    "metric": row["metric"],
                    "method": row["baseline"],
                    "value": row["anat"],
                }
            )
    absolute = pd.DataFrame(absolute)
    rows = []
    for (phase, scope, metric), g in absolute.groupby(
        ["phase", "scope", "metric"], sort=False
    ):
        pivot = g.pivot(index="participant_id", columns="method", values="value")
        if "ProMises" not in pivot:
            continue
        for other in pivot.columns:
            if other == "ProMises":
                continue
            valid = np.isfinite(pivot.ProMises) & np.isfinite(pivot[other])
            a = pivot.loc[valid, other].to_numpy()
            b = pivot.loc[valid, "ProMises"].to_numpy()
            interval = (
                paired_bootstrap(a, b, e["bootstrap_draws"], e["seed"])
                if len(a)
                else [np.nan, np.nan]
            )
            rows.append(
                {
                    "phase": phase,
                    "scope": scope,
                    "metric": metric,
                    "comparison": "ProMises minus " + other,
                    "n_participants": len(pivot),
                    "n_valid_participants": len(a),
                    "mean_gain": float(np.mean(b - a)) if len(a) else np.nan,
                    "ci_low": float(interval[0]),
                    "ci_high": float(interval[1]),
                    "bootstrap_unit": "participant",
                    "bootstrap_draws": e["bootstrap_draws"],
                    "conditional_on_fixed_reference": True,
                }
            )
    return (absolute, pd.DataFrame(rows))


def evaluate_movies(e, cache, models, output, evaluation_ids, minimum_references,
                    *, transform=None, fixed_candidates=None, fixed_features=None, phases=None, bsc_only=False,
                    bsc_and_frobenius=False):
    """Existing metrics; optional frozen inputs support paired ProMises audits.

    Defaults retain the original full evaluation. External candidate/feature
    masks must remain eligible; mismatches abort rather than change support.
    """
    from ._denoised_experiments import (
        method_transform,
        metric_summary,
        verify_model_inputs,
    )

    verify_model_inputs(e, cache, models)
    if bsc_only and bsc_and_frobenius:
        raise ValueError("Choose one reduced metric mode")
    compute_isc = not (bsc_only or bsc_and_frobenius)
    apply = method_transform if transform is None else transform
    if output.exists():
        import shutil

        shutil.rmtree(output)
    segment = pd.read_csv(cache / "segments.csv", dtype={"run": str})
    with np.load(cache / "denoised_movies.npz", allow_pickle=False) as f:
        refs = f["reference_ids"].tolist()
        available = f["evaluation_ids"].tolist()
    if (
        not evaluation_ids
        or not set(evaluation_ids) <= set(available)
        or set(evaluation_ids) & set(refs)
    ):
        raise ValueError("Distinct explicit validation query IDs are required")
    minimum = len(refs) if minimum_references is None else minimum_references
    if type(minimum) is not int or not 1 <= minimum <= len(refs):
        raise ValueError(
            "Minimum references must be an integer between one and the fixed reference count"
        )
    ids = refs + list(evaluation_ids)
    output.mkdir(parents=True)
    participant_rows = []
    coverage = []
    joint_rows = []
    for phase, runs in (phases if phases is not None else [
        ("training", e["training_runs"]),
        ("unseen_movie", e["evaluation_runs"]),
    ]):
        all_features = {method: [] for method in e["methods"]}
        all_predictions = {method: [] for method in e["methods"]}
        frob = {method: [] for method in e["methods"]}
        for run in runs:
            started = time.perf_counter()
            with np.load(cache / "denoised_movies.npz", allow_pickle=False) as f:
                raw = {sid: f[sid + "_" + run].astype(float) for sid in ids}
                for sid in ids:
                    np.testing.assert_array_equal(
                        np.isfinite(raw[sid]).all(axis=1), f["valid_" + sid + "_" + run]
                    )
            if phase == "training":
                common = np.load(cache / "common_training_valid.npy")
                offset = (
                    0
                    if run == e["training_runs"][0]
                    else int(
                        segment.loc[
                            segment.run.eq(e["training_runs"][0]), "sampled_TRs"
                        ].sum()
                    )
                )
                keep = common[offset : offset + len(raw[refs[0]])]
                for sid in ids:
                    raw[sid][~keep] = np.nan
            run_present = np.stack([np.isfinite(raw[s]).all(axis=1) for s in refs])
            run_spaces = {}
            for method in e["methods"]:
                baseline = (
                    "PCA_K" + method.split("K")[1]
                    if method.startswith("SRM")
                    else "anatomical"
                )
                spaces = []
                for name in [baseline, method]:
                    target = reference_target(
                        [
                            apply(raw[s], s, name, models, "denoised")
                            for s in refs
                        ],
                        run_present,
                        minimum,
                    )
                    queries = {
                        s: apply(raw[s], s, name, models, "denoised")
                        for s in evaluation_ids
                    }
                    spaces.append((target, queries))
                run_spaces[method] = spaces
            offset = 0
            for clip in (
                segment[segment.run.eq(run)].sort_values("video_n").itertuples()
            ):
                length = int(clip.sampled_TRs)
                sl = slice(offset, offset + length)
                source_present = np.stack(
                    [np.isfinite(raw[s][sl]).all(axis=1) for s in refs]
                )
                counts = source_present.sum(axis=0)
                transformed = {}
                for method in e["methods"]:
                    baseline = (
                        "PCA_K" + method.split("K")[1]
                        if method.startswith("SRM")
                        else "anatomical"
                    )
                    (target_a, query_a), (target_f, query_f) = run_spaces[method]
                    queries = {}
                    for sid in evaluation_ids:
                        valid = np.isfinite(raw[sid][sl]).all(axis=1) & (
                            counts >= minimum
                        )
                        values = [
                            query_a[sid][sl].copy(),
                            target_a[sl].copy(),
                            query_f[sid][sl].copy(),
                            target_f[sl].copy(),
                        ]
                        for a in values:
                            a[~valid] = np.nan
                        for a in values:
                            np.testing.assert_array_equal(
                                np.isfinite(a).all(axis=1), valid
                            )
                        isc = paired_feature_isc(*values)
                        if fixed_features is not None:
                            original = fixed_features[(sid, run, clip.video, method)]
                            if not np.array_equal(isc["valid"], original):
                                raise ValueError("Original/updated ISC feature eligibility differs; paired comparison aborted")
                        queries[sid] = (values, isc, valid)
                    transformed[method] = (baseline, queries)
                for sid in evaluation_ids:
                    values = {
                        method: transformed[method][1][sid][0]
                        for method in e["methods"]
                    }
                    feature_masks = {
                        method: transformed[method][1][sid][1]["valid"]
                        for method in e["methods"]
                    }
                    windows = joint_candidates(values, feature_masks, 39)
                    if fixed_candidates is not None:
                        original = np.asarray(fixed_candidates[(sid, run, clip.video)], dtype=bool)
                        if original.shape != windows.shape or np.any(original & ~windows):
                            raise ValueError("Updated maps invalidate original BSC candidates; paired comparison aborted")
                        windows = original.copy()
                    joint_rows.append(
                        {
                            "participant_id": sid,
                            "run": run,
                            "movie": clip.video,
                            "phase": phase,
                            "joint_window_ids": json.dumps(
                                np.flatnonzero(windows).tolist()
                            ),
                            "n_windows": len(windows),
                            "joint_valid_windows": int(windows.sum()),
                            "minimum_references": minimum,
                        }
                    )
                    for method in e["methods"]:
                        baseline, queries = transformed[method]
                        aa, isc, valid = queries[sid]
                        base = {
                            "participant_id": sid,
                            "run": run,
                            "movie": clip.video,
                            "movie_n": int(clip.video_n),
                        }
                        if compute_isc:
                            all_features[method].extend(
                                (
                                    {
                                        **base,
                                        "feature_index": j,
                                        "r_anat": isc["r_anat"][j],
                                        "r_functional": isc["r_functional"][j],
                                        "n_timepoints": int(isc["n_timepoints"][j]),
                                        "valid": bool(isc["valid"][j]),
                                    }
                                    for j in range(aa[0].shape[1])
                                )
                            )
                        predictions, _ = paired_bsc(
                            *aa, 39, features=isc["valid"], window_mask=windows
                        )
                        all_predictions[method].extend(
                            ({**base, **row} for row in predictions)
                        )
                        if not bsc_only:
                            frob[method].append(
                                {
                                    **base,
                                    "n_timepoints": int(valid.sum()),
                                    "anat": score(aa[0][valid], aa[1][valid])
                                    if valid.sum() > 3
                                    else np.nan,
                                    "functional": score(aa[2][valid], aa[3][valid])
                                    if valid.sum() > 3
                                    else np.nan,
                                }
                            )
                        primary = [r for r in predictions if r["variant"] == "primary"]
                        usable = [r for r in primary if r["valid"]]
                        coverage.append(
                            {
                                **base,
                                "phase": phase,
                                "method": method,
                                "baseline": baseline,
                                "eligible_frames": int(valid.sum()),
                                "grid_frames": length,
                                "minimum_references": minimum,
                                "min_references_present": int(counts[valid].min())
                                if valid.any()
                                else 0,
                                "max_references_present": int(counts[valid].max())
                                if valid.any()
                                else 0,
                                "complete_39frame_queries": int(windows.sum()),
                                "valid_BSC_queries": len(usable),
                                "n_candidates": int(windows.sum()),
                                "chance": float(np.mean([r["chance"] for r in usable]))
                                if usable
                                else np.nan,
                                "retrieval_status": "estimable"
                                if usable
                                else "undefined",
                            }
                        )
                offset += length
            del run_spaces, raw
            print(
                f"[paired VT evaluation] {phase}/run-{run}, methods={len(e['methods'])} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
        rename = dict(zip(runs, ["03", "04"]))
        reverse = {v: k for k, v in rename.items()}
        for method in e["methods"]:
            baseline = (
                "PCA_K" + method.split("K")[1]
                if method.startswith("SRM")
                else "anatomical"
            )
            ft = pd.DataFrame(all_features[method])
            bt = pd.DataFrame(all_predictions[method])
            if compute_isc:
                mapped = ft.copy()
                mapped["run"] = mapped.run.map(rename)
                _, isc = aggregate_isc(mapped)
            mapped = bt.copy()
            mapped["run"] = mapped.run.map(rename)
            bsc = aggregate_bsc(mapped)
            scores = pd.concat([isc, bsc], ignore_index=True) if compute_isc else bsc
            scores["scope"] = scores.scope.replace(reverse)
            values = scores.to_dict("records")
            if not bsc_only:
                values += _frob_rows(frob[method], evaluation_ids, runs)
            participant_rows.extend(
                (
                    {
                        **r,
                        "condition": "denoised",
                        "method": method,
                        "baseline": baseline,
                        "phase": phase,
                    }
                    for r in values
                )
            )
            for table in ([ft, bt] if compute_isc else [bt]):
                table["condition"] = "denoised"
                table["method"] = method
                table["phase"] = phase
            if compute_isc:
                _append(ft, output / "isc_feature_clips.csv.gz")
            _append(bt, output / "bsc_predictions.csv.gz")
    scores = pd.DataFrame(participant_rows)
    scores["gain"] = scores.functional - scores.anat
    scores["status"] = np.where(
        np.isfinite(scores.anat) & np.isfinite(scores.functional),
        "estimable",
        "undefined",
    )
    scores.to_csv(output / "participant_metrics.csv", index=False)
    summary = metric_summary(
        participant_rows,
        ["condition", "method", "baseline", "phase", "scope", "metric"],
        e,
    )
    extra = (
        scores.groupby(
            ["condition", "method", "baseline", "phase", "scope", "metric"], sort=False
        )
        .agg(
            chance_mean=("chance", "mean"),
            n_queries_total=("n_queries", "sum"),
            min_candidates=("min_candidates", "min"),
            max_candidates=("max_candidates", "max"),
        )
        .reset_index()
    )
    summary.merge(
        extra,
        on=["condition", "method", "baseline", "phase", "scope", "metric"],
        how="left",
    ).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "evaluation_coverage.csv", index=False)
    pd.DataFrame(joint_rows).to_csv(output / "shared_candidate_sets.csv", index=False)
    absolute, pairwise = _pairwise(scores, e)
    absolute.to_csv(output / "absolute_method_scores.csv", index=False)
    pairwise.to_csv(output / "promises_vs_methods.csv", index=False)
    promises = absolute.loc[
        absolute.method.eq("ProMises"),
        ["participant_id", "phase", "scope", "metric", "value"],
    ].rename(columns={"value": "promises_value"})
    gains = absolute.loc[~absolute.method.eq("ProMises")].merge(
        promises,
        on=["participant_id", "phase", "scope", "metric"],
        validate="many_to_one",
    )
    gains["gain"] = gains.promises_value - gains.value
    gains.to_csv(output / "participant_method_gains.csv", index=False)
    predictions = pd.read_csv(output / "bsc_predictions.csv.gz")
    keys = ["participant_id", "phase", "run", "movie", "variant", "query_segment"]
    for _, g in predictions.groupby(keys, sort=False):
        if (
            g.method.nunique() != len(e["methods"])
            or g.candidate_ids.nunique() != 1
            or g.valid.nunique() != 1
        ):
            raise ValueError("Methods differ in retrieval query/candidate sets")
    write_json(
        output / "manifest.json",
        {
            "status": "complete",
            "configuration": e,
            "fixed_references": refs,
            "evaluation_ids": list(evaluation_ids),
            "minimum_references": minimum,
            "minimum_reference_rule_applies_to": (["BSC"] if bsc_only else ["BSC", "Frobenius"]
                                                 if bsc_and_frobenius else ["Frobenius", "ISC", "BSC"]),
            "reference_averaging": "Same source-QC-available subset of the fixed reference group at each frame, shared across methods and arms.",
            "pairing": "Identical time observations and retrieval candidate/query sets across all configured methods and their matched baselines.",
            "candidate_pairing_asserted": True,
            "maps_frozen_before_evaluation": True,
            "final_test_response_arrays_loaded": False,
            "cache_manifest": str(cache / "manifest.json"),
            "undefined_retrieval": "NaN, never zero; at least two shared complete valid candidate windows required.",
        },
    )
