"""Bundle-relative paths, run setup (request.json) and small helpers.

Nothing here runs an analysis at import time. There are no code, config or
environment hash locks: stage 01 (re)writes a run's settings every time it runs,
and every stage overwrites its own previous output.
"""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sys

# The bundle folder (vt_clip_pipeline/): src/vtclip/runtime.py -> parents[2].
ROOT = Path(__file__).resolve().parents[2]


def path(value):
    """Absolute path; relative paths are taken relative to the bundle folder."""
    value = Path(value).expanduser()  # turns ~/data into /home/you/data
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def interpreter_path(value):
    """Absolute path WITHOUT following symlinks: a venv's bin/python is a symlink
    to the base interpreter, and resolving it would leave the environment."""
    value = Path(value).expanduser()
    return Path(os.path.abspath(value if value.is_absolute() else ROOT / value))


def read_json(value):
    return json.loads(Path(value).read_text())


def write_json(value, obj):
    Path(value).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def reset(target):
    """Delete a previous output (file or folder) so a stage can write it again."""
    target = Path(target)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)


@contextmanager
def bundle_directory():
    """Run with the bundle folder as working directory, then restore the old one."""
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def arguments(values):
    """Temporarily replace sys.argv so script-style main() functions can be called."""
    previous = sys.argv
    sys.argv = ["vt-clip", *map(str, values)]
    try:
        yield
    finally:
        sys.argv = previous


def active_table():
    """Participants that are processed: references + validation (no final-test)."""
    with (ROOT / "config/inputs/reference_validation.csv").open() as f:
        return list(csv.DictReader(f))


def git_commit():
    """Current commit of the bundle (+ '-dirty' if there are uncommitted edits), or None."""
    import subprocess

    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run_folder(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("--run must be a simple name (letters, digits, _ and -)")
    return ROOT / "outputs" / name


def execution_request(args, create=False):
    """Stage 01 (create=True): write the run's settings. Later stages: read them."""
    root = run_folder(args.run)
    lock_path = root / "request.json"
    if create:
        return root, _create_request(args, root, lock_path)
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"Run '{args.run}' has no request.json yet. Run stage 01 first:\n"
            f"  scripts/01_preflight.py --run {args.run}"
        )
    request = read_json(lock_path)
    if request.get("run_root") != str(root):
        raise ValueError(
            "This run folder was moved or copied, so the paths saved in its settings "
            f"are out of date. Rerun stage 01 with --run {args.run} to refresh them."
        )
    if args.participant and request["participants"] != [args.participant]:
        print(
            f"Note: using participants from stage 01 ({request['participants'][:3]}...); "
            "rerun stage 01 to change them.",
            flush=True,
        )
    if args.runs and request["runs"] != [r.zfill(2) for r in args.runs]:
        print(
            f"Note: using runs from stage 01 ({request['runs']}); rerun stage 01 to change them.",
            flush=True,
        )
    return root, request


def _create_request(args, root, lock_path):
    config_path = path(args.inputs or "config/inputs.local.json")
    if not config_path.is_file():
        raise FileNotFoundError(
            "No input paths configured yet. Run:\n"
            "  scripts/configure_inputs.py --derivatives-root ... --events-root ..."
        )
    inputs = read_json(config_path)
    for key in ["derivatives_root", "events_root"]:
        if not inputs.get(key):
            raise ValueError("Missing input path in " + str(config_path) + ": " + key)
        inputs[key] = str(path(inputs[key]))
        if not Path(inputs[key]).is_dir():
            raise FileNotFoundError("Input folder does not exist: " + inputs[key])
    inputs["srm_python"] = str(interpreter_path(inputs.get("srm_python") or ".venv-srm/bin/python"))
    active = [r["participant_id"] for r in active_table()]
    if args.participant and args.participant not in active:
        raise ValueError(
            f"{args.participant} is not a reference/validation participant in "
            "config/inputs/reference_validation.csv (final-test participants are never processed)"
        )
    runs = [r.zfill(2) for r in (args.runs or ["01", "02", "03", "04"])]
    if len(runs) != len(set(runs)) or not set(runs) <= {"01", "02", "03", "04"}:
        raise ValueError("Use unique acquisition runs 01 through 04")

    # Fill ${...} placeholders in the three setting files and save run copies.
    (root / "config").mkdir(parents=True, exist_ok=True)
    replacements = {**inputs, "run_root": str(root)}

    def expand(obj):
        if isinstance(obj, dict):
            return {k: expand(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [expand(v) for v in obj]
        if isinstance(obj, str):
            for key, value in replacements.items():
                obj = obj.replace("${" + key + "}", value)
        return obj

    for name in ["nuisance.json", "base.json", "promises.json"]:
        write_json(root / "config" / name, expand(read_json(ROOT / "config" / name)))

    request = {
        "status": "request",
        "git_commit": git_commit(),
        "bundle_root": str(ROOT),
        "run_root": str(root),
        "inputs": inputs,
        "inputs_configuration": str(config_path),
        "participants": [args.participant] if args.participant else active,
        "runs": runs,
        "partial_smoke": bool(args.participant) or runs != ["01", "02", "03", "04"],
        "final_test_response_access": False,
    }
    write_json(lock_path, request)
    return request


def require_complete(root):
    completion = root / "nuisance/completion.json"
    if not completion.is_file() or read_json(completion).get("status") != "complete":
        raise ValueError("Stage 02 (nuisance) has not finished for this run; run it first")


def require_verification(root):
    receipt = root / "verification.json"
    if not receipt.is_file() or read_json(receipt).get("status") != "passed":
        raise ValueError("Stage 03 (verify) has not passed for this run; run it first")


def environment_preflight(request):
    """Report installed package versions vs requirements files. Never stops the run."""
    import importlib.metadata
    import subprocess

    def pins(file):
        out = {}
        for line in (ROOT / file).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "==" in line:
                name, version = line.split("==", 1)
                out[name.strip()] = version.strip()
        return out

    def installed(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    report = {"main": {}, "srm": {}, "warnings": []}
    for name, wanted in pins("requirements-main.txt").items():
        have = installed(name)
        report["main"][name] = have
        if have is None:
            report["warnings"].append(f"main environment: {name} is not installed")
        elif have != wanted:
            report["warnings"].append(f"main environment: {name} {have} (pinned {wanted})")

    python = Path(request["inputs"]["srm_python"])
    expected_srm = pins("requirements-srm.txt")
    if not python.is_file():
        report["warnings"].append(
            f"SRM interpreter not found: {python} (needed only for stage 05 --action srm)"
        )
    else:
        code = (
            "import importlib.metadata as m,json\n"
            "def v(n):\n"
            "    try: return m.version(n)\n"
            "    except m.PackageNotFoundError: return None\n"
            "print(json.dumps({n: v(n) for n in " + repr(list(expected_srm)) + "}))"
        )
        try:
            done = subprocess.run(
                [str(python), "-I", "-B", "-c", code],
                capture_output=True, text=True, check=True,
            )
            report["srm"] = json.loads(done.stdout)
            for name, wanted in expected_srm.items():
                have = report["srm"].get(name)
                if have is None:
                    report["warnings"].append(f"SRM environment: {name} is not installed")
                elif have != wanted:
                    report["warnings"].append(f"SRM environment: {name} {have} (pinned {wanted})")
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            report["warnings"].append(f"Could not query SRM environment: {error}")
    for warning in report["warnings"]:
        print("[environment] " + warning, flush=True)
    return report
