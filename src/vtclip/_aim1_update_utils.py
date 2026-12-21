"""Small provenance helpers for versioned GPA/HRF analyses."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import sys


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fresh_directory(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing analysis directory: {path}"
        )
    path.mkdir(parents=True)
    return path


def environment():
    packages = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "nibabel",
        "scikit-learn",
        "matplotlib",
        "threadpoolctl",
    ):
        packages[name] = importlib.metadata.version(name)
    return {
        "python": platform.python_version(),
        "packages": packages,
        "command": [sys.executable, *sys.argv],
    }


def file_record(path):
    path = Path(path)
    record = {"path": str(path), "bytes": path.stat().st_size}
    if path.is_symlink():
        record["annex_link"] = str(path.readlink())
    else:
        record["sha256"] = sha256(path)
    return record


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
