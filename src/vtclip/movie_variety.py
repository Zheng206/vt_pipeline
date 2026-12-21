"""Fixed elapsed calibration time and matched usable rows, varying clip count.

Planning reads only training exports. Execution reuses stage 05 preparation,
native/SRM/ProMises fitting and stage 06 evaluation. No nuisance fitting here.
"""
import argparse
from copy import deepcopy
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .runtime import ROOT, bundle_directory, path, read_json, write_json, execution_request


def validate_settings(settings):
    if (settings["clip_counts"] != [1, 2, 4]
            or type(settings["selections_per_condition"]) is not int
            or settings["selections_per_condition"] < 1
            or type(settings["seed"]) is not int or settings["seed"] < 0
            or not np.isfinite(settings["total_seconds"]) or settings["total_seconds"] <= 0
            or settings["duration_policy"] != "fixed_windows_matched_usable"
            or settings["temporal_policy"] != "stratified_relative_window_start"
            or settings["promises_cv"] != "temporal_halves_within_clip"
            or type(settings.get("prune_completed_selection", True)) is not bool):
        raise ValueError("Invalid movie-variety settings; see config/movie_variety.json")


def feasible_starts(clip, width, minimum):
    """Starts of fixed elapsed windows with enough synchronized observations."""
    length = clip["grid_frames"]
    if width < 1 or width > length:
        return np.array([], dtype=int)
    mask = np.zeros(length, dtype=int)
    mask[np.asarray(clip["eligible_indices"], dtype=int)] = 1
    cumulative = np.r_[0, mask.cumsum()]
    return np.flatnonzero(cumulative[width:] - cumulative[:-width] >= minimum)


def plan_selections(clips, tr, settings, participants, *, minimum_frames=8):
    """Pure planner: fixed elapsed windows followed by matched usable counts.

    All selected clips within a condition have equal elapsed window widths.
    All selections across conditions have the same total elapsed AND usable
    frame counts. QC matching never lengthens a window or changes its location.
    """
    validate_settings(settings)
    if not np.isfinite(tr) or tr <= 0 or len(set(participants)) != len(participants) or not participants:
        raise ValueError("Invalid sampling interval or participant list")
    if len({c["movie"] for c in clips}) != len(clips):
        raise ValueError("Training movie identities must be distinct across runs")
    for c in clips:
        eligible = np.asarray(c["eligible_indices"])
        if (c["run"] not in {"01", "02"} or eligible.ndim != 1
                or (len(eligible) and (eligible.dtype.kind not in "iu"
                    or eligible.min() < 0 or eligible.max() >= c["grid_frames"]
                    or not (np.diff(eligible) > 0).all()))):
            raise ValueError("Only ordered, unique training-run stimulus indices are allowed")
    counts = settings["clip_counts"]
    quantum = math.lcm(*counts)
    minimum_frames = max(8, math.ceil(minimum_frames / quantum) * quantum)
    total = math.floor(settings["total_seconds"] / (tr * quantum) + 1e-9) * quantum
    def starts_for(budget, count):
        return [(c, feasible_starts(c, budget // count, minimum_frames // count)) for c in clips]
    upper = min(
        (sorted((c["grid_frames"] for c in clips), reverse=True)[k - 1] * k // quantum) * quantum
        if len(clips) >= k else 0 for k in counts
    )
    # Exact ceiling for fixed elapsed windows and the unchanged model/CV minimum.
    max_common = next((budget for budget in range(upper, minimum_frames - 1, -quantum)
                       if all(sum(bool(len(starts)) for _, starts in starts_for(budget, k)) >= k
                              for k in counts)), 0)
    plan = {
        "schema_version": 1, "settings": settings, "TR_seconds": float(tr),
        "requested_seconds": settings["total_seconds"], "total_budget_frames": total,
        "actual_calibration_seconds": float(total * tr),
        "total_usable_frames": 0, "actual_usable_seconds": 0.,
        "minimum_usable_frames": minimum_frames,
        "grid_rounding_seconds": float(settings["total_seconds"] - total * tr),
        "max_feasible_common_seconds": float(max_common * tr),
        "participants": participants, "participant_count": len(participants),
        "clips": clips, "conditions": [], "selections": [], "problems": [],
        "duration_definition": "Equal elapsed stimulus windows, then equal synchronized usable observations across all selections. Censoring never extends a window. Extra usable observations are evenly subsampled to match counts.",
        "variety_definition": "Distinct clip count is a proxy for variety, not a direct measure of semantic content diversity.",
        "temporal_control": "Stratified quantiles of feasible window starts, shared by selection ordinal across clip-count conditions; clip identity and location are not fully crossed.",
    }
    if total < minimum_frames:
        plan["problems"].append(f"Elapsed budget has {total} frames; at least {minimum_frames} usable frames are required for the unchanged methods/CV")
    if not max_common:
        plan["problems"].append("No elapsed budget supports all clip counts with the current masks, clip lengths and unchanged model/CV minimum")
    for count in counts:
        per_clip = total // count
        candidates = starts_for(total, count)
        eligible = [(c, starts) for c, starts in candidates if len(starts)]
        available = list(combinations(eligible, count))
        number = min(settings["selections_per_condition"], len(available))
        plan["conditions"].append({
            "clip_count": count, "window_frames_per_clip": per_clip,
            "frames_per_clip": 0,
            "eligible_movies": [c["movie"] for c, _ in eligible],
            "available_unique_selections": len(available), "selected_unique_selections": number,
            "excluded_movies": [{"movie": c["movie"], "grid_frames": c["grid_frames"],
                                 "usable_frames": len(c["eligible_indices"]),
                                 "required_window_frames": per_clip,
                                 "minimum_usable_frames": minimum_frames // count}
                                for c, starts in candidates if not len(starts)],
        })
        if not available:
            plan["problems"].append(f"{count}-clip condition needs {count} clips with {per_clip}-frame elapsed windows and at least {minimum_frames // count} common usable frames per window; only {len(eligible)} clips qualify")
            continue
        rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], count]))
        chosen = rng.choice(len(available), size=number, replace=False)
        location_rng = np.random.default_rng(settings["seed"])
        target = settings["selections_per_condition"]
        offsets = (np.arange(target) + location_rng.random(target)) / target
        location_rng.shuffle(offsets)
        for repeat, combination_id in enumerate(chosen):
            selected = []
            for c, starts in available[int(combination_id)]:
                start = int(starts[min(int(offsets[repeat] * len(starts)), len(starts) - 1)])
                candidates = np.asarray(c["eligible_indices"], dtype=int)
                local = candidates[(candidates >= start) & (candidates < start + per_clip)]
                selected.append({
                    "run": c["run"], "movie": c["movie"], "global_offset": c["global_offset"],
                    "window_start_index": start, "window_stop_index_exclusive": start + per_clip,
                    "window_start_seconds": float(start * tr), "window_stop_seconds_exclusive": float((start + per_clip) * tr),
                    "window_frames": per_clip, "elapsed_span_seconds": float(per_clip * tr),
                    "available_local_indices": local.tolist(), "available_usable_frames": len(local),
                    "censored_grid_rows_in_window": int(per_clip - len(local)),
                    "window_start_quantile": float(offsets[repeat]),
                    "clip_grid_frames": c["grid_frames"], "clip_duration_seconds": c["duration_seconds"],
                    "lag_seconds": c["lag_seconds"],
                })
            plan["selections"].append({
                "id": f"clips-{count}/selection-{repeat + 1:03d}", "clip_count": count,
                "selection_ordinal": repeat + 1,
                "combination_rng_seed_entropy": [settings["seed"], count],
                "temporal_rng_seed": settings["seed"],
                "experiment_seed": settings["seed"], "model_seed": None, "clips": selected,
                "elapsed_span_seconds": float(total * tr), "participant_count": len(participants),
            })
    if plan["selections"]:
        usable = min(s["clip_count"] * c["available_usable_frames"]
                     for s in plan["selections"] for c in s["clips"]) // quantum * quantum
        plan.update(total_usable_frames=usable, actual_usable_seconds=float(usable * tr))
        for condition in plan["conditions"]:
            condition["frames_per_clip"] = usable // condition["clip_count"]
        for s in plan["selections"]:
            global_indices, cv_blocks = [], []
            per_clip = usable // s["clip_count"]
            for c in s["clips"]:
                candidates = np.asarray(c["available_local_indices"], dtype=int)
                # Cover the full fixed window without favoring its beginning.
                local = candidates[np.linspace(0, len(candidates) - 1, per_clip, dtype=int)]
                glob = local + c["global_offset"]
                global_indices.extend(glob.tolist())
                cv_blocks.extend((np.arange(per_clip) >= per_clip // 2).astype(int).tolist())
                c.update(local_stimulus_indices=local.tolist(), global_stimulus_indices=glob.tolist(),
                         stimulus_relative_seconds=(local * tr).tolist(),
                         response_sample_seconds=(local * tr + c["lag_seconds"]).tolist(),
                         usable_frames=per_clip, usable_seconds=float(per_clip * tr),
                         usable_rows_set_aside_for_matching=len(candidates) - per_clip)
            order = np.argsort(global_indices)
            s.update(calibration_indices=np.asarray(global_indices)[order].tolist(),
                     calibration_cv_blocks=np.asarray(cv_blocks)[order].tolist(),
                     usable_frames=usable, usable_seconds=float(usable * tr))
    plan["status"] = "infeasible" if plan["problems"] else "ready"
    return plan


def source_inventory(e, n):
    """Read lag-aware masks from full-budget residual exports, training runs only."""
    from ._vt_movie import split_table, synchronize, check_resources

    split = split_table(e)
    active = split.loc[~split.split_role.eq("final_test")]
    ids = active.loc[active.alignment_role.eq("reference"), "participant_id"].tolist()
    ids += active.loc[active.alignment_role.eq("evaluation"), "participant_id"].tolist()
    contract = check_resources(e, n)["feature_contract"]
    segments = pd.read_csv(e["movie_segments"], dtype={"run": str})
    training_names = set(segments.loc[segments.run.isin(["01", "02"]), "video"])
    if training_names & set(segments.loc[segments.run.isin(["03", "04"]), "video"]):
        raise ValueError("Training/evaluation movie identities overlap")
    clips, provenance, tr_values, offset = [], [], [], 0
    for run in e["training_runs"]:
        masks = []
        for sid in ids:
            _, mask, _, manifest_path = synchronize(e, n, contract, sid, run, 1.0, segments)
            manifest = read_json(manifest_path)
            if manifest.get("nuisance_fit_scope") != "clip":
                raise ValueError("Movie-variety requires existing per-clip nuisance outputs")
            tr_values.append(float(manifest["TR_seconds"]))
            masks.append(mask)
            provenance.append({"participant_id": sid, "run": run, "manifest": manifest_path,
                               "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()})
        common = np.logical_and.reduce(masks)
        local_offset = 0
        for clip in segments.loc[segments.run.eq(run)].sort_values("video_n").itertuples():
            length = int(clip.sampled_TRs)
            eligible = np.flatnonzero(common[local_offset:local_offset + length])
            clips.append({
                "run": run, "movie": clip.video, "video_n": int(clip.video_n),
                "grid_frames": length, "duration_seconds": float(clip.min_duration_s),
                "global_offset": offset + local_offset, "lag_seconds": e["lag_seconds"],
                "eligible_indices": eligible.tolist(),
                "per_participant_usable_frames": {sid: int(mask[local_offset:local_offset + length].sum()) for sid, mask in zip(ids, masks)},
            })
            local_offset += length
        if local_offset != len(common):
            raise ValueError("Training segment grid and masks disagree")
        offset += local_offset
    if not tr_values or not np.allclose(tr_values, tr_values[0], rtol=0, atol=1e-9):
        raise ValueError("Participant/run sampling intervals differ; no common stimulus clock")
    return clips, tr_values[0], ids, provenance, split


def selection_configs(base, extended, folder, *, persist=True):
    """Clone only paths; preserve every scientific fitting/evaluation parameter."""
    b, e = deepcopy(base), deepcopy(extended)
    folder = Path(folder).resolve()
    b.update(cache_dir=str(folder / "cache"), output_dir=str(folder / "base"))
    e.update(cache_dir=b["cache_dir"], output_dir=str(folder / "promises"))
    e["promises"].update(parent_configuration=str(folder / "config/base.json"), output_dir=e["output_dir"])
    if persist:
        (folder / "config").mkdir(parents=True, exist_ok=True)
        write_json(folder / "config/base.json", b)
        write_json(folder / "config/promises.json", e)
    return b, e


def validate_completed_selection(folder, selection, base, extended, settings):
    """A completion flag alone must never hide missing/stale retained results.

    This performs no fitting, deletion or repair. Explicitly pruned selections
    retain their existing small contract; unpruned selections must keep maps.
    """
    from ._storage import validate_archive
    folder = Path(folder)
    receipt = read_json(folder / "complete.json")
    if receipt.get("status") != "complete" or receipt.get("selection_id") != selection["id"]:
        raise ValueError("Invalid selection completion: " + str(folder))
    if read_json(folder / "selection.json") != selection:
        raise ValueError("Completed selection indices/seed changed: " + str(folder))
    b, e = selection_configs(base, extended, folder, persist=False)
    evaluation_manifest = folder / "evaluation/vt_manifest.json"
    if not evaluation_manifest.is_file():
        raise ValueError("Missing completed evaluation manifest: " + str(folder))
    m = read_json(evaluation_manifest)
    if m.get("status") != "complete" or m.get("configuration") != e or m.get("participant_split") != "validation":
        raise ValueError("Completed selection evaluation configuration changed: " + str(folder))
    if read_json(folder / "config/base.json") != b or read_json(folder / "config/promises.json") != e:
        raise ValueError("Completed selection configuration changed: " + str(folder))
    m = read_json(folder / "evaluation/vt_manifest.json")
    if m.get("status") != "complete" or m.get("configuration") != e:
        raise ValueError("Incomplete/stale selection evaluation: " + str(folder))
    for hemi in ["L", "R"]:
        cache = folder / "cache/fraction-1" / hemi
        required = [cache / n for n in ["denoised_training.npz", "normalization.npz", "common_training_valid.npy", "manifest.json"]]
        evaluation = folder / "evaluation" / hemi
        required += [evaluation / n for n in ["manifest.json", "participant_metrics.csv", "evaluation_coverage.csv", "bsc_predictions.csv.gz", "shared_candidate_sets.csv", "isc_feature_clips.csv.gz"]]
        if not settings.get("prune_completed_selection", False):
            required += [cache / "denoised_movies.npz", cache / "features.csv", cache / "segments.csv", cache / "stimulus_time_masks.csv.gz"]
            model = folder / "promises/models/fraction-1" / hemi / "denoised"
            required += [model / (method + ".npz") for method in ["GPA", "HA", "HA_rigid", "ProMises"]]
            required += [model / "srm" / f"K{k}.npz" for k in base["srm_dimensions"]]
            required += [model / f"PCA_K{k}.npz" for k in base["srm_dimensions"]]
        if any(not p.is_file() or p.stat().st_size == 0 for p in required):
            raise ValueError("Missing/partial completed selection artifacts; no silent reuse: " + str(folder))
        for p in required:
            if p.suffix == ".npz": validate_archive(p)
        m = read_json(cache / "manifest.json")
        if m.get("status") != "complete" or m.get("configuration") != b or m.get("calibration_fraction") != 1:
            raise ValueError("Completed selection cache configuration changed: " + str(cache))
        if read_json(evaluation / "manifest.json").get("status") != "complete":
            raise ValueError("Incomplete hemisphere evaluation: " + str(evaluation))


def prune_selection(folder, settings):
    """Remove recomputable or already-consumed fitting artifacts after a selection completes."""
    folder = Path(folder)
    if not settings.get("prune_completed_selection", False):
        return
    import shutil

    for name in ("base", "promises"):
        shutil.rmtree(folder / name, ignore_errors=True)

    keep = {
        "denoised_training.npz",
        "normalization.npz",
        "common_training_valid.npy",
        "manifest.json",
    }
    cache_root = folder / "cache/fraction-1"
    if cache_root.is_dir():
        for hemi in cache_root.iterdir():
            if not hemi.is_dir():
                continue
            for item in hemi.iterdir():
                if item.name not in keep:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink()


def execute_selection(base, extended, nuisance, request, folder, selection, minimum, settings):
    from ._vt_movie import prepare, evaluate
    from ._promises import fit_models
    from .cli import fit_stage
    from threadpoolctl import threadpool_limits

    b, e = selection_configs(base, extended, folder)
    selection = {**selection, "model_seed": base["seed"]}
    write_json(folder / "selection.json", selection)
    with threadpool_limits(limits=1):
        prepare(b, nuisance, Path(b["cache_dir"]), calibration_indices=selection["calibration_indices"])
    # Use the stage-05 orchestration for native fitting and the official SRM worker.
    for action in ["native", "srm"]:
        fit_stage(argparse.Namespace(action=action, fraction="1"), folder, request)
    with threadpool_limits(limits=1):
        fit_models(e, Path(e["cache_dir"]), 1.0, calibration_blocks=selection["calibration_cv_blocks"])
        evaluate(e, Path(e["cache_dir"]), Path(e["output_dir"]) / "models",
                 folder / "evaluation", 1.0, "validation", minimum)
    write_json(folder / "complete.json", {"status": "complete", "selection_id": selection["id"]})
    prune_selection(folder, settings)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="Existing run with completed stages 01-03")
    p.add_argument("--config", default="config/movie_variety.json")
    p.add_argument("--seconds", type=float, help="Explicit replacement time budget; never auto-reduced for feasibility")
    p.add_argument("--action", choices=["plan", "run", "report", "rerender"], default="plan",
                   help="rerender: rebuild the report HTML/figures from its saved CSV tables only")
    args = p.parse_args(argv)
    args.participant = args.runs = None
    with bundle_directory():
        root, request = execution_request(args)
        destination = root / "movie_variety"
        report_destination = root / "report/movie_variety"
        if args.action == "report":
            from ._report_variety import render
            render(destination, report_destination)
            return
        if args.action == "rerender":
            from ._report_variety import rerender
            rerender(destination, report_destination)
            return
        from .runtime import require_complete, require_verification
        from ._vt_movie import configuration
        require_complete(root)
        require_verification(root)
        if request["partial_smoke"] or request["runs"] != ["01", "02", "03", "04"]:
            raise ValueError("Movie-variety needs the full fixed reference/validation cohort and all four runs")
        settings = read_json(path(args.config))
        if args.seconds is not None:
            settings["total_seconds"] = args.seconds
        # Artifact retention is operational and must not change the scientific plan.
        planning_settings = deepcopy(settings)
        planning_settings.pop("prune_completed_selection", None)
        validate_settings(settings)
        base, nuisance = configuration(root / "config/base.json")
        extended, _ = configuration(root / "config/promises.json")
        if base["participant_scope"] != "reference_validation_only" or 1.0 not in base["calibration_fractions"]:
            raise ValueError("Requires reference/validation scope and full-budget residual exports")
        if set(request["participants"]) != set(pd.read_csv(base["preprocessing_cohort"]).participant_id):
            raise ValueError("Run request and configured participant cohort differ")
        clips, tr, ids, provenance, split = source_inventory(base, nuisance)
        plan = plan_selections(clips, tr, planning_settings, ids, minimum_frames=max(base["srm_dimensions"]))
        plan["source_run_manifests"] = provenance
        plan["source_request"] = request
        plan["source_receipts_sha256"] = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ["verification.json", "nuisance/completion.json"]
        }
        plan["reference_ids"] = split.loc[split.split_role.eq("reference"), "participant_id"].tolist()
        plan["validation_ids"] = split.loc[split.split_role.eq("validation"), "participant_id"].tolist()
        plan["model_seed"] = base["seed"]
        plan["base_configuration"] = base
        plan["extended_configuration"] = extended
        # No silent dimension changes when a smaller budget is chosen.
        if plan["total_usable_frames"] < max(base["srm_dimensions"]):
            plan["problems"].append("Budget cannot support the configured SRM dimensions; hyperparameters will not be changed")
        for s in plan["selections"]:
            s["model_seed"] = base["seed"]
            if min(s["calibration_cv_blocks"].count(0), s["calibration_cv_blocks"].count(1)) < 4:
                plan["problems"].append("Budget cannot support the existing two-fold ProMises CV minimum")
                break
        if plan["problems"]:
            plan["status"] = "infeasible"
        signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        plan["plan_sha256"] = signature
        # A second configuration must never overwrite results of an earlier design.
        if (destination / "plan.json").exists() and read_json(destination / "plan.json").get("plan_sha256") != signature:
            if any(destination.glob("clips-*/selection-*")):
                raise ValueError("Existing selections belong to another plan. Use another source --run or archive its movie_variety folder and report/movie_variety first")
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / "plan.json", plan)
        print(f"Movie-variety plan: {plan['status']}; requested {settings['total_seconds']:g}s, elapsed budget {plan['actual_calibration_seconds']:g}s; matched usable {plan['actual_usable_seconds']:g}s ({plan['total_usable_frames']} frames); feasibility ceiling {plan['max_feasible_common_seconds']:g}s")
        for c in plan["conditions"]:
            print(f"  {c['clip_count']} clips: {c['selected_unique_selections']} selected / {c['available_unique_selections']} feasible unique combinations")
        if plan["problems"]:
            raise ValueError("; ".join(plan["problems"]) + f". See {destination / 'plan.json'}; use --seconds to explicitly choose a feasible budget using the reported ceiling and minimum usable frames. SRM dimensions remain fixed.")
        if args.action == "plan":
            return
        for selection in plan["selections"]:
            folder = destination / selection["id"]
            if (folder / "complete.json").is_file():
                validate_completed_selection(folder, selection, base, extended, settings)
                print(f"Already complete: {selection['id']}", flush=True)
                continue
            print(f"Movie-variety: {selection['id']}", flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            execute_selection(base, extended, nuisance, request, folder, selection,
                               base["bsc_min_references"], settings)
        from ._report_variety import render
        render(destination, report_destination)
