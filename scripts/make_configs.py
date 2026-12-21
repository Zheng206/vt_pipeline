#!/usr/bin/env python3
"""Generate the pipeline's configuration files from config/study.toml and
config/participants.csv.

Writes (overwriting):
  config/nuisance.json, config/base.json, config/promises.json
  config/inputs/analysis_split.csv
  config/inputs/alignment_participants.csv
  config/inputs/reference_validation.csv
  config/inputs/selection_metadata.json
  config/inputs/acquisition_partitions.csv

Run it after editing study.toml or participants.csv, then rerun from stage 01.
Uses only the Python standard library (Python 3.11+ for tomllib).
"""
import argparse
import csv
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = ["reference", "validation", "final_test"]


def fail(message):
    sys.exit("make_configs.py: " + message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_participants(path):
    if not path.is_file():
        fail(f"{path} not found. Create it (participant_id,split_role) or use scripts/make_split.py")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or {"participant_id", "split_role"} - set(rows[0]):
        fail(f"{path} needs columns participant_id,split_role")
    groups = {role: [] for role in ROLES}
    seen = set()
    for row in rows:
        sid, role = row["participant_id"].strip(), row["split_role"].strip()
        if not re.fullmatch(r"sub-[A-Za-z0-9]+", sid):
            fail(f"invalid participant id {sid!r}")
        if sid in seen:
            fail(f"{sid} is listed twice")
        if role not in groups:
            fail(f"{sid}: split_role must be one of {ROLES}, not {role!r}")
        seen.add(sid)
        groups[role].append(sid)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", default="config/study.toml", help="settings file (relative to vt_clip_pipeline/)")
    args = p.parse_args()
    study_path = (ROOT / args.study) if not Path(args.study).is_absolute() else Path(args.study)
    s = tomllib.loads(study_path.read_text())
    cohort, runs, nu, al, ev, pm = (
        s["cohort"], s["runs"], s["nuisance"], s["alignment"], s["evaluation"], s["promises"]
    )
    session = cohort["session"]
    groups = read_participants(ROOT / cohort["participants"])
    refs, vals, finals = groups["reference"], groups["validation"], groups["final_test"]

    # ---- sanity checks that would otherwise fail much later in the pipeline ----
    if len(refs) < 2 or not vals:
        fail("need at least 2 reference and 1 validation participant")
    if not 1 <= ev["bsc_min_references"] <= len(refs):
        fail(f"bsc_min_references ({ev['bsc_min_references']}) must be between 1 and the number of references ({len(refs)})")
    if len(refs) <= pm["cv_query_references"] + 1:
        fail(f"ProMises CV needs more than cv_query_references + 1 = {pm['cv_query_references'] + 1} references")
    if pm["geometry_subject"] in refs + vals + finals:
        fail(f"geometry_subject {pm['geometry_subject']} is in participants.csv; choose an outside participant")
    if nu["reference_participant"] not in refs + vals:
        fail("reference_participant must be a reference or validation participant")
    srm_methods = sorted(int(m[5:]) for m in al["methods"] if m.startswith("SRM_K"))
    if srm_methods != sorted(al["srm_dimensions"]):
        fail("srm_dimensions must match the SRM_K* entries in methods")
    if runs["training"] != ["01", "02"] or runs["evaluation"] != ["03", "04"]:
        fail("the fitting code expects training runs 01,02 and evaluation runs 03,04")
    for key in ["mask", "surface_L", "surface_R"]:
        source = nu if key == "mask" else pm
        if not (ROOT / source[key]).is_file():
            fail(f"{key} file not found: {source[key]}")

    inputs = ROOT / "config/inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    # ---- participant tables (all derived from participants.csv) ----
    ordered = [(sid, role) for role in ROLES for sid in groups[role]]
    alignment_role = lambda role: "reference" if role == "reference" else "evaluation"
    write_csv(
        inputs / "analysis_split.csv",
        ["participant_id", "session_id", "alignment_role", "split_role"],
        [[sid, session, alignment_role(role), role] for sid, role in ordered],
    )
    write_csv(
        inputs / "alignment_participants.csv",
        ["participant_id", "session_id", "role"],
        [[sid, session, alignment_role(role)] for sid, role in ordered],
    )
    write_csv(
        inputs / "reference_validation.csv",
        ["participant_id", "session_id", "role"],
        [[sid, session, alignment_role(role)] for sid, role in ordered if role != "final_test"],
    )
    write_json(
        inputs / "selection_metadata.json",
        {
            "created_at": cohort["created_at"],
            "candidate_source": cohort["candidate_source"],
            "candidate_count": len(ordered),
            "seed": cohort["seed"],
            "selection_policy": cohort["selection_policy"],
            "n_reference": len(refs),
            "n_validation": len(vals),
            "n_final_test": len(finals),
            "movie_session": session,
            "alignment_training_runs": runs["training"],
            "movie_testing_runs": runs["evaluation"],
            "reference_ids": refs,
            "validation_ids": vals,
            "final_test_ids": finals,
        },
    )
    write_csv(
        inputs / "acquisition_partitions.csv",
        ["participant_id", "session", "run", "partition", "role", "start_index", "stop_index"],
        [["*", session, r, f"movie{r}", "calibration", 0, ""] for r in runs["training"]]
        + [["*", session, r, f"movie{r}", "checking", 0, ""] for r in runs["evaluation"]],
    )

    # ---- nuisance.json (stage 02) ----
    ref = nu["reference_participant"]
    reference_cifti = (
        f"${{derivatives_root}}/{ref}/{session}/func/{ref}_{session}_task-alignvideo_"
        f"acq-{nu['reference_acq']}_run-{nu['reference_run']}_space-fsLR_den-91k_bold.dtseries.nii"
    )
    feature_extraction = {"kind": "vt_vertices", "mask": nu["mask"], "reference_cifti": reference_cifti}
    if nu.get("mask_provenance"):
        feature_extraction["provenance"] = nu["mask_provenance"]
    nuisance = {
        "schema_version": 2,
        "motion": {"derivatives": nu["motion_derivatives"], "squares": nu["motion_squares"]},
        "tissue": {
            "strategy": "means",
            "columns": ["csf", "white_matter"],
            "acompcor_count": 5,
            "acompcor_mask": "combined",
        },
        "drift": {"strategy": "partition_dct", "high_pass_hz": nu["high_pass_hz"]},
        "censor": {
            "fd_mm": nu["fd_mm"],
            "std_dvars": None,
            "use_motion_outlier_columns": False,
            "non_steady_state": nu["non_steady_state"],
            "before": nu["censor_before"],
            "after": nu["censor_after"],
        },
        "global_signal": False,
        "calibration_fractions": al["calibration_fractions"],
        "minimum_residual_df": nu["minimum_residual_df"],
        "maximum_condition_number": float(nu["maximum_condition_number"]),
        "event_time_offset_seconds": float(nu["event_time_offset_seconds"]),
        "event_time_origin_assumption": "BIDS event onsets relative to first stored acquisition; CIFTI SeriesAxis is used without an HRF shift. Raw scanner/stimulus logs have not independently verified this origin.",
        "input_history": {
            "nuisance_regression": False,
            "temporal_filter": False,
            "standardization": False,
            "evidence": "Direct fMRIPrep fsLR bold.dtseries input, not previously denoised, filtered or standardized.",
        },
        "chunk_frames": nu["chunk_frames"],
        "feature_extraction": feature_extraction,
        "fit_scope": "clip",
    }
    write_json(ROOT / "config/nuisance.json", nuisance)

    # ---- base.json (stage 05 native/SRM, stage 06) ----
    counts = f"reference{len(refs)}/validation{len(vals)}/final-test{len(finals)}"
    base = {
        "nuisance_config": "${run_root}/config/nuisance.json",
        "cohort": "config/inputs/alignment_participants.csv",
        "movie_segments": "config/inputs/movie_segments.csv",
        "movie_derivatives": "${derivatives_root}",
        "movie_events": "${events_root}",
        "movie_session": session,
        "training_runs": runs["training"],
        "evaluation_runs": runs["evaluation"],
        "lag_seconds": al["lag_seconds"],
        "conditions": ["denoised"],
        "methods": al["methods"],
        "srm_dimensions": al["srm_dimensions"],
        "gpa_iterations": al["gpa_iterations"],
        "srm_iterations": al["srm_iterations"],
        "bootstrap_draws": al["bootstrap_draws"],
        "seed": al["seed"],
        "feature_eligibility": "Retain every represented DK-defined anatomical VT adaptation vertex. Constant/invalid training features abort; no vertex dropping.",
        "training_mask": f"Intersection of calibration QC flags across reference{len(refs)} + validation{len(vals)} only. Final-test responses and QC arrays are excluded. No checking responses enter normalization/reference fitting.",
        "evaluation_mask": "All fixed reference participants plus query valid at a time; identical paired masks within each hemisphere/method.",
        "feature_scaling": "Per-participant mean/SD from common valid calibration observations for that fraction only; apply unchanged to held-out movies and beta contrast scaling.",
        "inference": f"Roles {counts}. Only reference/validation participants processed; no final-test response read, normalization, mapping or scoring.",
        "schema_version": 1,
        "analysis_split": "config/inputs/analysis_split.csv",
        "selection_metadata": "config/inputs/selection_metadata.json",
        "preprocessed_root": "${run_root}/nuisance",
        "cache_dir": "${run_root}/cache",
        "output_dir": "${run_root}/base",
        "calibration_fractions": al["calibration_fractions"],
        "hemisphere_alignment": "separate",
        "evaluation_role": "checking",
        "participant_scope": "reference_validation_only",
        "preprocessing_cohort": "config/inputs/reference_validation.csv",
        "bsc_min_references": ev["bsc_min_references"],
    }
    write_json(ROOT / "config/base.json", base)

    # ---- promises.json = base.json + ProMises method and settings ----
    surface = lambda path: {
        "path": path,
        "topology_reference": "resources/vt_dk_fsLR32k_v1/source/hcp/fs_LR-deformed_to-fsaverage."
        + ("L" if path == pm["surface_L"] else "R")
        + ".sphere.32k_fs_LR.surf.gii",
        "source_dataset": pm["surface_source"],
    }
    promises = {
        **base,
        "methods": base["methods"] + ["ProMises"],
        "output_dir": "${run_root}/promises",
        "promises": {
            "parent_configuration": "${run_root}/config/base.json",
            "output_dir": "${run_root}/promises",
            "upstream_receipt": "resources/promises_reference_v1/receipt.json",
            "upstream_commit": "1ffbb8ce2c09338f5f1ca26ea59f6f9b2523441f",
            "distance_scale_mm": pm["distance_scale_mm"],
            "geometry_subject": pm["geometry_subject"],
            "strength_grid": pm["strength_grid"],
            "cv_query_references": pm["cv_query_references"],
            "max_iterations": pm["max_iterations"],
            "tolerance": pm["tolerance"],
            "scaling": False,
            "reflection": True,
            "surfaces": {"L": surface(pm["surface_L"]), "R": surface(pm["surface_R"])},
        },
    }
    write_json(ROOT / "config/promises.json", promises)

    print(
        f"Wrote configs for {len(refs)} reference, {len(vals)} validation, "
        f"{len(finals)} final-test participants ({len(refs) + len(vals)} processed).\n"
        "Next: rerun the pipeline from stage 01 (use a new --run name or rerun the old one)."
    )


if __name__ == "__main__":
    main()
