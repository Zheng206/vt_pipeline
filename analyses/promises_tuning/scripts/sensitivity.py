#!/usr/bin/env python3
"""Separate convergence, scaling sensitivity and optional validation κ selection."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PIPELINE / "src"))
sys.dont_write_bytecode = True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["convergence", "scaling", "tune", "report"])
    p.add_argument("--config", type=Path, default=ROOT / "config/sensitivity_cohort80_qc_v1.json")
    p.add_argument("--output-dir", type=Path, default=PIPELINE / "outputs/cohort80_promises_sensitivity_v3")
    p.add_argument("--resume-from", type=Path, help="Read matching template checkpoints from a previous sensitivity output directory")
    args = p.parse_args(argv)
    from vtclip import promises_sensitivity as workflow
    output = args.output_dir.expanduser().resolve()
    if args.stage == "report":
        if (output / "validation_tuning/selections.json").is_file():
            from vtclip._report_validation_gains import render
            print("Gain report:", render(output, "promises"))
        else:
            workflow.render(output)
            print("Report:", output / "report.html")
        return 0
    c = json.loads(args.config.read_text())
    if args.resume_from: c["resume_directory"] = str(args.resume_from.expanduser().resolve())
    try:
        result = {"convergence": workflow.convergence, "scaling": workflow.scaling_sensitivity,
                  "tune": workflow.tuning}[args.stage](c, output)
    except ValueError as error:
        p.error(str(error))
    print("Report:", output / "report.html")
    print("Stage status:", result["status"])
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
