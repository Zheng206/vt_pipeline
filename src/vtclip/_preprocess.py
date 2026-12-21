"""Fit nuisance per configured run or complete movie clip, then select role/budget exports; no downloads."""
import argparse
import json
from pathlib import Path
import re
import shutil
import pandas as pd
from ._movie_nuisance import (
    load_config,
    source_paths,
    inspect_sources,
    frame_table,
    partitions_for_run,
    process_run,
    write_json,
    preflight_run,
    feature_contract,
    EXPORT_SCHEMA_VERSION,
    DENOISING_SCOPE,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--participant")
    who.add_argument("--cohort-csv", type=Path)
    p.add_argument("--session", default="ses-01")
    p.add_argument("--runs", nargs="+", default=["01", "02", "03", "04"])
    partition = p.add_mutually_exclusive_group(required=True)
    partition.add_argument(
        "--role", choices=["calibration", "checking", "validation", "test"]
    )
    partition.add_argument("--segments", type=Path)
    p.add_argument("--derivatives", type=Path, required=True)
    p.add_argument("--events-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    c = load_config(a.config)
    scope = c.get("fit_scope", DENOISING_SCOPE)
    representation = feature_contract(c)
    if a.output_dir.exists():
        print("Replacing previous output: " + str(a.output_dir), flush=True)
        shutil.rmtree(a.output_dir)
    cohort = (
        pd.read_csv(a.cohort_csv, dtype=str)
        if a.cohort_csv
        else pd.DataFrame([{"participant_id": a.participant}])
    )
    if cohort.participant_id.duplicated().any():
        raise ValueError("Duplicate cohort participants")
    if "session_id" in cohort and (not cohort.session_id.eq(a.session).all()):
        raise ValueError("Cohort/session mismatch")
    if not all(
        (re.fullmatch("sub-[A-Za-z0-9]+", sid) for sid in cohort.participant_id)
    ):
        raise ValueError("Invalid participant identifiers")
    runs = [r.zfill(2) for r in a.runs]
    if len(set(runs)) != len(runs) or any((not r.isdigit() for r in runs)):
        raise ValueError("Invalid/duplicate runs")
    segments = (
        pd.read_csv(
            a.segments, dtype={"participant_id": str, "session": str, "run": str}
        )
        if a.segments
        else None
    )
    jobs, inventory, interval_inventory = ([], [], [])
    for sid in cohort.participant_id:
        for run in runs:
            matches = sorted(
                (a.derivatives / sid / a.session / "func").glob(
                    f"{sid}_{a.session}_task-alignvideo_*run-{run}_space-fsLR_den-91k_bold.dtseries.nii"
                )
            )
            rec = {
                "participant_id": sid,
                "session": a.session,
                "run": run,
                "ready": False,
            }
            try:
                if len(matches) != 1:
                    raise ValueError(f"Expected one CIFTI path, found {len(matches)}")
                paths, ids = source_paths(matches[0], a.events_dir, a.derivatives)
                rec.update({k: str(v) for k, v in paths.items()})
                image, confounds, meta, sidecar, _ = inspect_sources(paths)
                if c["schema_version"] == 2:
                    from ._vt_features import feature_table

                    features = feature_table(image, c["feature_extraction"])
                    rec["n_features"] = len(features)
                    rec["feature_identity_sha256"] = representation["identity_sha256"]
                frames = frame_table(
                    image, paths["events"], c["event_time_offset_seconds"]
                )
                parts = partitions_for_run(
                    segments, sid, a.session, run, len(frames), a.role
                )
                fit_qc, selections = preflight_run(
                    confounds, meta, image.header.get_axis(0).step, c, parts, frames
                )
                if scope == "clip":
                    rec["clip_diagnostics"] = fit_qc["clip_diagnostics"]
                interval_inventory.extend(
                    (
                        {
                            "participant_id": sid,
                            "session": a.session,
                            "run": run,
                            **item,
                        }
                        for item in selections
                    )
                )
                rec.update(
                    {
                        "ready": True,
                        "volumes": len(frames),
                        "grayordinates": image.shape[1],
                        "nuisance_fit_scope": scope,
                        "planned_nuisance_fits": fit_qc.get("planned_nuisance_fits", 1),
                        "unusable_clips": sum(
                            (
                                not x["usable"]
                                for x in fit_qc.get("clip_diagnostics", [])
                            )
                        ),
                        "run_usable_frames": fit_qc["usable_frames"],
                        "run_design_rank": fit_qc["design_rank"],
                        "run_residual_df": fit_qc["residual_df"],
                        "run_condition_number": fit_qc["condition_number"],
                        "interval_exports": len(selections),
                        "TR_seconds": float(image.header.get_axis(0).step),
                        "start_seconds": float(image.header.get_axis(0).start),
                        "confound_rows": len(confounds),
                        "confound_json_local": meta is not None,
                        "scanner_discarded_volumes_metadata": sidecar.get(
                            "NumberOfVolumesDiscardedByScanner", "not reported"
                        ),
                        "user_discarded_volumes_metadata": sidecar.get(
                            "NumberOfVolumesDiscardedByUser", "not reported"
                        ),
                        "slice_timing_corrected": sidecar.get(
                            "SliceTimingCorrected", "not reported"
                        ),
                        "non_steady_state_frames": int(
                            confounds.filter(regex="^non_steady_state")
                            .sum(axis=1)
                            .gt(0)
                            .sum()
                        ),
                        "movie_frames": int(frames.movie_id.ne("").sum()),
                    }
                )
                jobs.append((paths, ids, parts))
            except (ValueError, OSError, KeyError) as e:
                rec["error"] = str(e)
            inventory.append(rec)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    if scope == "clip":
        pd.DataFrame(
            [
                {"participant_id": r["participant_id"], "run": r["run"], **q}
                for r in inventory
                for q in r.pop("clip_diagnostics", [])
            ]
        ).to_csv(a.output_dir / "clip_preflight.csv", index=False)
    pd.DataFrame(inventory).to_csv(a.output_dir / "inventory.csv", index=False)
    pd.DataFrame(interval_inventory).to_csv(
        a.output_dir / "interval_inventory.csv", index=False
    )
    request_inputs = {
        k: {"path": str(v)}
        for k, v in [
            ("configuration", a.config),
            ("cohort", a.cohort_csv),
            ("segments", a.segments),
        ]
        if v is not None
    }
    write_json(
        a.output_dir / "request.json",
        {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "feature_representation": representation,
            "nuisance_fit_scope": scope,
            "calibration_fraction_scope": "alignment input only; nuisance estimation uses complete "
            + scope,
            "arguments": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
            },
            "inputs": request_inputs,
            "configuration": c,
        },
    )
    print(
        json.dumps(
            {
                "requested_runs": len(inventory),
                "ready_runs": len(jobs),
                "failed_runs": sum((not r["ready"] for r in inventory)),
                "unusable_clips": sum((r.get("unusable_clips", 0) for r in inventory)),
                "execute": a.execute,
                "nuisance_fit_scope": scope,
                "response_fits_in_preflight": 0,
                "planned_nuisance_fits": sum(
                    (r.get("planned_nuisance_fits", 0) for r in inventory)
                ),
                "interval_exports": len(interval_inventory),
                "inventory": str(a.output_dir / "inventory.csv"),
            },
            indent=2,
        ),
        flush=True,
    )
    if not all((r["ready"] for r in inventory)):
        raise ValueError(
            "Input/design preflight failed; inspect inventory. No responses processed, no download."
        )
    if not a.execute:
        return
    allrecords, runrecords = ([], [])
    for paths, ids, parts in jobs:
        records = process_run(
            paths,
            c,
            a.config,
            a.output_dir / ids[0] / ids[1] / ("run-" + ids[2]),
            parts,
            ids,
            request_inputs,
        )
        allrecords.extend(records)
        runqc = json.loads(
            (
                a.output_dir / ids[0] / ids[1] / ("run-" + ids[2]) / "run_qc.json"
            ).read_text()
        )
        runrecords.append(
            {k: v for k, v in runqc.items() if not isinstance(v, (list, dict))}
        )
        print("Cleaned " + "/".join(ids), flush=True)
    pd.DataFrame(allrecords).to_csv(a.output_dir / "qc_summary.csv", index=False)
    pd.DataFrame(runrecords).to_csv(a.output_dir / "run_qc_summary.csv", index=False)
    write_json(
        a.output_dir / "completion.json",
        {
            "status": "complete",
            "schema_version": EXPORT_SCHEMA_VERSION,
            "nuisance_fit_scope": scope,
            "nuisance_fits": sum((r["nuisance_fit_count"] for r in runrecords)),
            "runs": len(jobs),
            "partitions_and_budgets": len(allrecords),
        },
    )
