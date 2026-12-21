#!/usr/bin/env python3
"""Scan your data folders and list which participants have everything the
pipeline needs for runs 01-04 (fsLR CIFTI, sidecar, confounds, events).

Writes (in --output-dir, default outputs/participant_scan/):
  participant_runs.csv     one row per participant/run: ready or the problem
  ready_participants.txt   participants with all four runs ready
                           (input for scripts/make_split.py --candidates)

--deep also opens each CIFTI header, confounds and events file with the same
checks stage 01 uses (slower, but catches TR/row-count/event problems).
--mriqc adds MRIQC fd_mean and tsnr per run from group_bold.tsv (reported only,
unless you also set --max-fd-mean).

Example on the cluster:
  vt_clip_pipeline/.venv/bin/python vt_clip_pipeline/scripts/find_participants.py \\
      --derivatives-root /dcs07/smart/data/SpatialTopology/ds005256-fmriprep \\
      --events-root /path/to/raw/ds005256 \\
      --mriqc /dcs07/smart/data/SpatialTopology/ds005256-mriqc/group_bold.tsv --deep
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["01", "02", "03", "04"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--derivatives-root", required=True)
    p.add_argument("--events-root", required=True)
    p.add_argument("--session", default="ses-01")
    p.add_argument("--deep", action="store_true", help="open files with the stage-01 checks")
    p.add_argument("--mriqc", help="MRIQC group_bold.tsv")
    p.add_argument("--max-fd-mean", type=float, help="exclude participants with any run fd_mean above this")
    p.add_argument("--output-dir", default="outputs/participant_scan")
    args = p.parse_args()
    derivatives, events = Path(args.derivatives_root), Path(args.events_root)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    mriqc = {}
    if args.mriqc:
        with open(args.mriqc) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                mriqc[row["bids_name"]] = row

    if args.deep:
        import json
        from vtclip._movie_nuisance import source_paths, inspect_sources, frame_table

        nuisance = json.loads((ROOT / "config/nuisance.json").read_text())
        offset = nuisance["event_time_offset_seconds"]

    rows, ready = [], []
    subjects = sorted(d.name for d in derivatives.glob("sub-*") if d.is_dir())
    print(f"Scanning {len(subjects)} participants in {derivatives}", flush=True)
    for sid in subjects:
        func = derivatives / sid / args.session / "func"
        ok_runs = 0
        fds = []
        for run in RUNS:
            row = {"participant_id": sid, "run": run, "ready": False, "problem": ""}
            matches = sorted(
                func.glob(f"{sid}_{args.session}_task-alignvideo_*run-{run}_space-fsLR_den-91k_bold.dtseries.nii")
            )
            try:
                if len(matches) != 1:
                    raise ValueError(f"expected 1 fsLR CIFTI, found {len(matches)}")
                cifti = matches[0]
                prefix = cifti.name.split("_space-")[0]
                needed = {
                    "sidecar": cifti.with_name(cifti.name.replace(".dtseries.nii", ".json")),
                    "confounds": func / f"{prefix}_desc-confounds_timeseries.tsv",
                    "events": events / sid / args.session / "func" / f"{prefix}_events.tsv",
                }
                missing = [k for k, v in needed.items() if not v.is_file()]
                if missing:
                    raise ValueError("missing " + ", ".join(missing))
                if args.deep:
                    paths, _ = source_paths(cifti, events, derivatives)
                    image, *_ = inspect_sources(paths)
                    frame_table(image, paths["events"], offset)
                qc = mriqc.get(prefix + "_bold") or mriqc.get(prefix + "_space-fsLR_den-91k_bold") or {}
                row["fd_mean"] = qc.get("fd_mean", "")
                row["tsnr"] = qc.get("tsnr", "")
                if row["fd_mean"]:
                    fds.append(float(row["fd_mean"]))
                row["ready"] = True
                ok_runs += 1
            except Exception as error:  # report every problem, keep scanning
                row["problem"] = str(error)
            rows.append(row)
        too_much_motion = args.max_fd_mean is not None and any(f > args.max_fd_mean for f in fds)
        if ok_runs == len(RUNS) and not too_much_motion:
            ready.append(sid)
        elif too_much_motion:
            for row in rows[-len(RUNS):]:
                row["problem"] = (row["problem"] + "; " if row["problem"] else "") + "fd_mean above limit"

    with (output / "participant_runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["participant_id", "run", "ready", "problem", "fd_mean", "tsnr"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (output / "ready_participants.txt").write_text("".join(s + "\n" for s in ready))
    print(f"{len(ready)} of {len(subjects)} participants ready. See {output}/participant_runs.csv")


if __name__ == "__main__":
    main()
