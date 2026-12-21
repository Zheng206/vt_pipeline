"""Storage-only policy, atomic standard NPZ archives and portable HTML assets.

No dtype conversion, rounding, scientific caching or numerical fitting occurs
here. NPZ paths/keys remain compatible with ordinary numpy.load. Existing
historical files are never migrated by importing this module.
"""
from contextlib import contextmanager
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {"compress_npz": True, "html_images": "linked", "extra_figure_formats": []}


def policy():
    configured = os.environ.get("VTCLIP_STORAGE_CONFIG")
    path = Path(configured).expanduser() if configured else ROOT / "config/storage.json"
    settings = {**DEFAULTS, **json.loads(path.read_text())}
    if (set(settings) != set(DEFAULTS) or type(settings["compress_npz"]) is not bool
            or settings["html_images"] not in {"linked", "embedded"}
            or not isinstance(settings["extra_figure_formats"], list)
            or not set(settings["extra_figure_formats"]) <= {"png", "pdf", "svg"}):
        raise ValueError("Invalid storage-only policy: " + str(path))
    return settings


@contextmanager
def using_policy(path=None):
    previous = os.environ.get("VTCLIP_STORAGE_CONFIG")
    if path is not None: os.environ["VTCLIP_STORAGE_CONFIG"] = str(Path(path).resolve())
    try:
        policy()  # fail on invalid/missing operational settings before writing
        yield
    finally:
        if previous is None: os.environ.pop("VTCLIP_STORAGE_CONFIG", None)
        else: os.environ["VTCLIP_STORAGE_CONFIG"] = previous


def validate_archive(path, required_keys=()):
    """Check a closed ZIP directory without materializing large response arrays.

    NumPy checks member CRCs when consumers load data. This lightweight gate
    rejects missing/truncated containers and missing members, not all possible
    corruption of otherwise complete payloads.
    """
    import zipfile
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not names or len(set(names)) != len(names) or not all(name.endswith(".npy") for name in names):
            raise ValueError("Invalid/empty NumPy archive: " + str(path))
        if not {key + ".npy" for key in required_keys} <= set(names):
            raise ValueError("Missing required archive members: " + str(path))


@contextmanager
def atomic_file(path, mode="wb"):
    """Publish a complete sibling file; failure leaves an old inode untouched.

    Atomic replace also avoids changing other paths hard-linked to an old model.
    This is not a transaction over an entire multi-file scientific stage.
    """
    path = Path(path)
    temporary = path.parent / (".vtclip-tmp-" + secrets.token_hex(16))
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        if path.is_file() and not path.is_symlink():
            os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        with os.fdopen(descriptor, mode) as stream:
            descriptor = None
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if descriptor is not None: os.close(descriptor)
        temporary.unlink(missing_ok=True)


def save_npz(file, *args, **arrays):
    """NumPy's standard lossless ZIP container; preserve all member payloads."""
    import numpy as np
    path = Path(file)
    if path.suffix != ".npz": path = Path(str(path) + ".npz")
    writer = np.savez_compressed if policy()["compress_npz"] else np.savez
    with atomic_file(path) as stream:
        writer(stream, *args, **arrays)


def figure_formats(primary, extras=()):
    """Always retain a report's referenced primary format and PDF bundles."""
    allowed = policy()["extra_figure_formats"]
    return [primary] + [ext for ext in extras if ext != primary and ext in allowed]


def write_html(path, document):
    """Keep embedded compatibility or write identical PNG bytes as local assets.

    Content-addressed assets are shared only for byte-identical images. Changed
    data/config/render settings produce a different key. Old assets are not
    deleted; storage cleanup only suggests unreferenced managed images.
    """
    path = Path(path)
    if policy()["html_images"] == "linked":
        def replace(match):
            png = base64.b64decode(match.group(1), validate=True)
            key = hashlib.sha256(png).hexdigest()
            directory = path.parent / "report_assets"
            directory.mkdir(exist_ok=True)
            asset = directory / (key + ".png")
            if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != key:
                with atomic_file(asset) as stream: stream.write(png)
            return "report_assets/" + asset.name
        document = re.sub(r"data:image/png;base64,([A-Za-z0-9+/=]+)", replace, document)
    with atomic_file(path, "w") as stream:
        stream.write(document)
