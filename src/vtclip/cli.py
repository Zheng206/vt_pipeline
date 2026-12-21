"""Seven stages. Each can be run on its own, in order, and each overwrites its own
previous output. --help imports only the standard library."""
import argparse
from pathlib import Path
from .runtime import (
    ROOT,
    read_json,
    write_json,
    reset,
    bundle_directory,
    arguments,
    execution_request,
    require_complete,
    require_verification,
)

STAGES = {
    "01": "Input check and run setup",
    "02": "VT extraction and clip nuisance regression",
    "03": "Verify nuisance outputs (no refitting)",
    "04": "Nuisance QC figures for one participant/run",
    "05": "Calibration caches and alignment fitting",
    "06": "Validation evaluation",
    "07": "Comparison figures and summary report",
}


def parser(default_stage=None):
    p = argparse.ArgumentParser(description=STAGES.get(default_stage, __doc__))
    if default_stage is None:
        p.add_argument("stage", choices=[*STAGES, "run-all"])
    p.add_argument("--run", default="cohort", help="Run name; outputs go to outputs/<run>/")
    p.add_argument("--storage-config", help="Operational storage policy only (default config/storage.json)")
    p.add_argument(
        "--inputs",
        help="Stage 01: input-path JSON (default config/inputs.local.json)",
    )
    p.add_argument(
        "--participant",
        help="Stage 01: process one reference/validation participant only (smoke test)",
    )
    p.add_argument("--runs", nargs="+", help="Stage 01: acquisition runs (default 01 02 03 04)")
    p.add_argument(
        "--qc-participant", help="Stage 04 participant (default: first participant of the run)"
    )
    p.add_argument("--qc-run", default="01", help="Stage 04 acquisition run")
    p.add_argument(
        "--fraction",
        default="1",
        help="Stages 05-07: calibration fraction (0.25, 0.5, 1) or 'all' (default 1)",
    )
    p.add_argument("--split", choices=["validation"], default="validation")
    p.add_argument(
        "--bsc-min-references",
        type=int,
        help="Stages 06/07: minimum references present per frame "
        "(default: bsc_min_references in config/base.json)",
    )
    p.add_argument(
        "--output-tag",
        help="Stages 06/07: name of the validation output folder (default bsc<min refs>)",
    )
    p.add_argument(
        "--action",
        choices=["prepare", "native", "srm", "promises", "all"],
        default="all",
        help="Stage 05 sub-step (default: all four in order)",
    )
    p.add_argument("--start", default="01", choices=list(STAGES), help="run-all: first stage")
    p.add_argument("--stop", default="07", choices=list(STAGES), help="run-all: last stage")
    return p


def preprocess(root, request, execute):
    from . import _preprocess

    args = [
        "--session", "ses-01",
        "--runs", *request["runs"],
        "--segments", str(ROOT / "config/inputs/acquisition_partitions.csv"),
        "--derivatives", request["inputs"]["derivatives_root"],
        "--events-dir", request["inputs"]["events_root"],
        "--config", str(root / "config/nuisance.json"),
        "--output-dir", str(root / ("nuisance" if execute else "preflight")),
    ]
    if len(request["participants"]) == 1:
        args += ["--participant", request["participants"][0]]
    else:
        args += ["--cohort-csv", str(ROOT / "config/inputs/reference_validation.csv")]
    if execute:
        args += ["--execute"]
    with arguments(args):
        _preprocess.main()


def exclusion_tables(root):
    """Descriptive accounting only; does not change masks or fit models."""
    import pandas as pd

    rows = []
    for file in sorted((root / "nuisance").glob("sub-*/ses-*/run-*/run_frames.csv")):
        f = pd.read_csv(file).fillna({"exclusion_reason": "", "movie_id": ""})
        reason = f.exclusion_reason.astype(str)
        outside = reason.eq("outside_movie_clip")
        unsupported = reason.str.startswith("unusable_clip:")
        boundary = reason.str.contains("partition_initial_derivative", regex=False)
        qc = (
            ~outside
            & ~unsupported
            & reason.str.split(";").apply(
                lambda parts: any(x and x != "partition_initial_derivative" for x in parts)
            )
        )
        rows.append(
            {
                "participant_id": file.parents[2].name,
                "run": file.parent.name,
                "acquisition_rows": len(f),
                "eligible_rows": int(f.valid.sum()),
                "outside_movie_rows": int(outside.sum()),
                "qc_censored_rows": int(qc.sum()),
                "clip_boundary_rows": int(boundary.sum()),
                "unsupported_clip_rows": int(unsupported.sum()),
                "counting_note": "Boundary and QC flags may overlap; original exclusion_reason remains authoritative.",
            }
        )
    pd.DataFrame(rows).to_csv(root / "frame_exclusion_breakdown.csv", index=False)


def chosen_fractions(args, root):
    """The calibration fractions to run: one number, or 'all' from the settings."""
    available = [float(f) for f in read_json(root / "config/base.json")["calibration_fractions"]]
    if str(args.fraction).lower() == "all":
        return available
    try:
        fraction = float(args.fraction)
    except ValueError:
        raise ValueError("--fraction must be a number such as 0.25, 0.5, 1, or 'all'")
    if fraction not in available:
        raise ValueError(f"--fraction {args.fraction} is not one of the configured fractions {available}")
    return [fraction]


def evaluation_defaults(args, root):
    base = read_json(root / "config/base.json")
    minimum = args.bsc_min_references or base.get("bsc_min_references", 32)
    tag = args.output_tag or f"bsc{minimum}"
    return minimum, tag


def fit_stage(args, root, request):
    if request["partial_smoke"]:
        raise ValueError(
            "Stage 05 needs the whole reference/validation cohort and all four runs. "
            "This run was set up for one participant (a smoke test); use another --run."
        )
    from ._vt_movie import configuration, prepare, fit
    from threadpoolctl import threadpool_limits

    base, n = configuration(root / "config/base.json")
    cache, models = Path(base["cache_dir"]), Path(base["output_dir"]) / "models"
    actions = ["prepare", "native", "srm", "promises"] if args.action == "all" else [args.action]
    fractions = chosen_fractions(args, root)
    steps = [("prepare", None)] if "prepare" in actions else []
    steps += [(a, f) for f in fractions for a in actions if a != "prepare"]
    for action, fraction in steps:
        print(f"[stage 05] {action}" + (f" (fraction {fraction:g})" if fraction else ""), flush=True)
        if action == "prepare":
            require_complete(root)
            require_verification(root)
            prepare(base, n, cache)
        elif action == "native":
            with threadpool_limits(limits=1):
                fit(base, cache, models, fraction)
        elif action == "srm":
            import subprocess

            python = Path(request["inputs"]["srm_python"])
            if not python.is_file():
                raise FileNotFoundError("SRM Python interpreter not found: " + str(python))
            for code in ["L", "R"]:
                subprocess.run(
                    [
                        str(python), "-I", "-B", str(ROOT / "scripts/srm_worker.py"),
                        "--training-cache",
                        str(cache / f"fraction-{fraction:g}" / code / "denoised_training.npz"),
                        "--output-dir",
                        str(models / f"fraction-{fraction:g}" / code / "denoised/srm"),
                        "--dimensions", *map(str, base["srm_dimensions"]),
                        "--iterations", str(base["srm_iterations"]),
                        "--seed", str(base["seed"]),
                    ],
                    check=True,
                )
        else:
            from ._promises import fit_models

            e, _ = configuration(root / "config/promises.json")
            file = Path(e["output_dir"]) / "fit_requests" / f"fraction-{fraction:g}.json"
            file.parent.mkdir(parents=True, exist_ok=True)
            write_json(
                file,
                {
                    "configuration": e,
                    "fraction": fraction,
                    "validation_responses_used_in_selection": False,
                },
            )
            with threadpool_limits(limits=1):
                fit_models(e, cache, fraction)


def stage(args):
    root, request = execution_request(args, create=args.stage == "01")
    print(f"=== Stage {args.stage}: {STAGES[args.stage]} (run '{args.run}') ===", flush=True)
    if args.stage == "01":
        from .runtime import environment_preflight

        write_json(root / "environment.json", environment_preflight(request))
        from ._vt_movie import configuration, check_resources

        e, n = configuration(root / "config/promises.json")
        print(check_resources(e, n), flush=True)
        preprocess(root, request, False)
    elif args.stage == "02":
        import csv

        inventory = root / "preflight/inventory.csv"
        if not inventory.is_file():
            raise FileNotFoundError("Run stage 01 first (no preflight/inventory.csv)")
        with inventory.open() as f:
            rows = list(csv.DictReader(f))
        if not rows or any(row["ready"] != "True" for row in rows):
            raise ValueError("Stage 01 found input problems; see preflight/inventory.csv")
        preprocess(root, request, True)
        exclusion_tables(root)
    elif args.stage == "03":
        require_complete(root)
        from ._verify import verify

        write_json(root / "verification.json", verify(root / "nuisance"))
        print("verification.json: status=passed", flush=True)
    elif args.stage == "04":
        require_complete(root)
        args.qc_participant = args.qc_participant or request["participants"][0]
        if args.qc_participant not in request["participants"]:
            raise ValueError("QC participant is not part of this run")
        run = args.qc_run.zfill(2)
        if run not in request["runs"]:
            raise ValueError("QC acquisition run was not processed in this run")
        from ._movie_nuisance_visuals import main

        main(
            [
                "--run-dir", str(root / "nuisance" / args.qc_participant / "ses-01" / ("run-" + run)),
                "--config", str(root / "config/nuisance.json"),
                "--output-dir", str(root / "qc"),
            ]
        )
    elif args.stage == "05":
        fit_stage(args, root, request)
    elif args.stage == "06":
        if request["partial_smoke"]:
            raise ValueError("Validation needs the whole cohort; this run is a one-participant smoke test")
        from ._vt_movie import configuration, evaluate
        from threadpoolctl import threadpool_limits

        minimum, tag = evaluation_defaults(args, root)
        e, _ = configuration(root / "config/promises.json")
        for fraction in chosen_fractions(args, root):
            print(f"[stage 06] fraction {fraction:g}", flush=True)
            output = Path(e["output_dir"]) / "movie" / f"fraction-{fraction:g}" / ("validation_" + tag)
            with threadpool_limits(limits=1):
                evaluate(
                    e,
                    Path(e["cache_dir"]),
                    Path(e["output_dir"]) / "models",
                    output,
                    fraction,
                    args.split,
                    minimum,
                )
    else:
        report(args, root)


def report(args, root):
    """Stage 07: one report per fraction, plus a comparison when several exist."""
    import shutil
    from ._report import render
    from ._report_pdf import main as pdf

    minimum, tag = evaluation_defaults(args, root)
    sources = {}
    for fraction in chosen_fractions(args, root):
        source = root / "promises/movie" / f"fraction-{fraction:g}" / ("validation_" + tag)
        if source.is_dir():
            sources[fraction] = source
        else:
            print(f"Note: no stage 06 output for fraction {fraction:g} ({source}); skipped", flush=True)
    if not sources:
        raise FileNotFoundError("No stage 06 output found; run stage 06 first")
    (root / "report").mkdir(exist_ok=True)
    shutil.copyfile(root / "frame_exclusion_breakdown.csv", root / "report/frame_exclusion_breakdown.csv")
    for fraction, source in sources.items():
        print(f"[stage 07] fraction {fraction:g}", flush=True)
        folder = root / "report" / f"fraction-{fraction:g}"
        reset(folder)
        render(source, folder / "summary")
        with arguments(
            [
                "--input", source,
                "--output", folder / "figures",
                "--label", f"Clip nuisance; fraction {fraction:g}; BSC >={minimum} references",
            ]
        ):
            pdf()
        write_json(
            folder / "provenance.json",
            {
                "status": "complete",
                "fraction": fraction,
                "request": read_json(root / "request.json"),
                "source": str(source),
                "report_files": sorted(
                    str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()
                ),
                "pairing_scope": "Identical method/arm observations and retrieval candidates within each separately fitted hemisphere.",
            },
        )
    # Comparison across every fraction that has stage 06 output (not only this call's).
    every = {}
    for f in read_json(root / "config/base.json")["calibration_fractions"]:
        source = root / "promises/movie" / f"fraction-{float(f):g}" / ("validation_" + tag)
        if source.is_dir():
            every[float(f)] = source
    if len(every) > 1:
        from ._report_fractions import compare

        print(f"[stage 07] comparing fractions {sorted(every)}", flush=True)
        compare(every, root / "report/fractions")
    links = [f'<li><a href="fraction-{f:g}/summary/index.html">Fraction {f:g}</a> '
             f'(<a href="fraction-{f:g}/figures/VT_validation_figures.pdf">PDF</a>)</li>'
             for f in sorted(p for p in every if (root / "report" / f"fraction-{p:g}").is_dir())]
    if (root / "report/fractions/index.html").is_file():
        links.append('<li><a href="fractions/index.html">Comparison across fractions</a></li>')
    (root / "report/index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>VT clip pipeline report</title>'
        '<body style="font:16px system-ui;max-width:800px;margin:40px auto">'
        f"<h1>Report for run '{html_escape(args.run)}'</h1><ul>" + "".join(links) + "</ul>"
        '<p><a href="frame_exclusion_breakdown.csv">Frame exclusion table</a></p></body>'
    )


def html_escape(text):
    import html

    return html.escape(str(text))


def main(default_stage=None, argv=None):
    p = parser(default_stage)
    args = p.parse_args(argv)
    if default_stage:
        args.stage = default_stage
    import re

    if args.output_tag and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.output_tag):
        p.error("--output-tag must be a simple name")
    from ._storage import using_policy
    from .runtime import path
    with bundle_directory(), using_policy(path(args.storage_config) if args.storage_config else None):
        if args.stage == "run-all":
            if args.participant or args.runs:
                p.error("run-all is for the whole cohort; run smoke tests stage by stage")
            numbers = [s for s in STAGES if args.start <= s <= args.stop]
            if not numbers:
                p.error("--start must not come after --stop")
            for number in numbers:
                args.stage = number
                stage(args)
        else:
            stage(args)
