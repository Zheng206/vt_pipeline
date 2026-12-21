#!/usr/bin/env python3
"""Optional validation-only SRM dimensionality selection; never final-test scoring."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PIPELINE / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/cohort80_50iter.json")
    parser.add_argument("--output-dir", type=Path, default=PIPELINE / "outputs/cohort80_srm_tuning_50iter_v2")
    parser.add_argument("--srm-python", type=Path, default=PIPELINE / ".venv-srm/bin/python")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    from vtclip import srm_tuning
    try:
        if args.report_only:
            from vtclip._report_validation_gains import render
            print("Gain report:", render(args.output_dir.resolve(), "srm"))
            return 0
        result = srm_tuning.run(json.loads(args.config.read_text()), args.output_dir, args.srm_python)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print("Report:", args.output_dir.resolve() / "report.html")
    print("Selection:", result["status"], "; K =", result["selected_K"])
    return 0 if result["selected_K"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
