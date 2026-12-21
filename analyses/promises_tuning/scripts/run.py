#!/usr/bin/env python3
"""Fixed-k convergence diagnosis and optional validation-BSC tuning."""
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
    p.add_argument("stage", choices=["diagnose", "validation-tune", "report", "reference-cv", "evaluate"],
                   help="reference-cv explicitly requests the previous eight-fold procedure")
    p.add_argument("--config", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--overwrite", action="store_true", help="Replace only this optional experiment's compact results")
    args = p.parse_args(argv)
    legacy = args.stage in {"reference-cv", "evaluate"}
    config = args.config or ROOT / ("config/cohort80_qc_v1.json" if legacy else "config/efficient_cohort80_qc_v1.json")
    output = (args.output_dir or PIPELINE / ("outputs/cohort80_promises_tuning_v1" if legacy else "outputs/cohort80_promises_convergence_v2")).expanduser().resolve()
    if args.stage in {"diagnose", "validation-tune"}:
        from vtclip.promises_validation_tuning import diagnose, validation_tune
        c = json.loads(config.read_text())
        try:
            m = (diagnose if args.stage == "diagnose" else validation_tune)(c, output, overwrite=args.overwrite)
        except ValueError as error:
            p.error(str(error))
        if args.stage == "diagnose":
            print("Convergence report:", output / "diagnosis/report.html")
            print("Diagnosis:", m["status"], "— validation tuning requires verified convergence")
        else:
            print("Validation-BSC tuning summary:", output / "validation_tuning/summary.csv")
            print("Selected strengths:", m["selections"])
        return 0 if m["status"] in {"verified", "complete"} else 1
    if args.stage == "report" and not (output / "tuning.json").is_file():
        from vtclip.promises_validation_tuning import render_diagnosis
        render_diagnosis(output)
        print("Convergence report:", output / "diagnosis/report.html")
        return 0
    from vtclip.promises_tuning import scope, tune, evaluate, FILES, EVALUATION_FILES
    if args.stage == "report":
        from vtclip._report_promises_tuning import render
        render(output)
    else:
        c = json.loads(config.read_text())
        s = scope(c)
        if output.is_relative_to(s["run"]) or s["run"].is_relative_to(output):
            p.error("Use a separate experiment directory, outside the historical source run")
        if output.exists() and any(output.iterdir()):
            marker = output / "tuning.json"
            if not marker.is_file() or json.loads(marker.read_text()).get("analysis") != "promises_tuning_v1":
                p.error("Destination is not owned by this experiment; choose an empty --output-dir")
        if args.stage == "evaluate" and not (output / "tuning.json").is_file():
            p.error("Run the explicit reference-cv command first; no tuning.json exists here")
        protected = FILES + EVALUATION_FILES if args.stage == "reference-cv" else EVALUATION_FILES
        if not args.overwrite and any((output / name).exists() for name in protected):
            p.error("Results already exist; choose a new --output-dir or explicitly use --overwrite")
        if args.stage == "reference-cv":
            tune(c, output)
        else:
            evaluate(c, output)
    print("ProMises experiment report:", output / "report.html")


if __name__ == "__main__":
    raise SystemExit(main())
