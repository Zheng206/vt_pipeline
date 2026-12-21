#!/usr/bin/env python3
"""Write config/inputs.local.json: where your fMRIPrep and events folders are.

Relative paths are taken relative to the vt_clip_pipeline/ folder. Running it
again overwrites the file. It never downloads or processes data."""
import argparse
from vtclip.runtime import path, interpreter_path, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--derivatives-root", required=True, help="fMRIPrep output folder (has dataset_description.json and sub-*/)")
    p.add_argument("--events-root", required=True, help="Raw BIDS folder with sub-*/ses-01/func/*_events.tsv")
    p.add_argument("--srm-python", default=".venv-srm/bin/python")
    p.add_argument("--output", default="config/inputs.local.json")
    args = p.parse_args()
    output = path(args.output)
    if output.exists():
        print("Overwriting", output)
    for value in [args.derivatives_root, args.events_root]:
        if not path(value).is_dir():
            raise FileNotFoundError(path(value))
    write_json(
        output,
        {
            "derivatives_root": str(path(args.derivatives_root)),
            "events_root": str(path(args.events_root)),
            "srm_python": str(interpreter_path(args.srm_python)),
        },
    )
    print("Wrote input roots:", output)


if __name__ == "__main__":
    main()
