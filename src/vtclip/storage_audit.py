"""Read-only storage inventory and conservative cleanup suggestions.

No cleanup action deletes files. Archive inspection reads ZIP directories only,
not fMRI observations. Hard links are counted once by device/inode; filesystem
clones/snapshots may share further extents that stat cannot identify.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import time
import zipfile


def purpose(relative):
    parts, name = relative.parts, relative.name
    if "models" in parts or name in {"nuisance_fit.npz", "feature_membership.npz", "spatial_prior.npy"}:
        return "A essential"
    if "cache" in parts or name in {"cleaned.npz", "run_cleaned.npz"}:
        return "B reusable (downstream required)"
    if name == ".DS_Store" or "__pycache__" in parts or relative.suffix in {".png", ".pdf", ".svg", ".html"}:
        return "C diagnostic/regenerable; retain until validated"
    return "A essential/unknown; retain"


def stage(relative):
    parts = relative.parts
    if parts[0] == "outputs" and len(parts) > 2:
        return "/".join(parts[:3]) if len(parts) > 3 else "outputs/metadata"
    if parts[0] == "analyses" and len(parts) > 1:
        return "/".join(parts[:2])
    return parts[0]


def inventory(root):
    root = Path(root).absolute()
    files, skipped = [], []
    seen, totals = set(), defaultdict(int)
    by_stage, by_type, links, archives = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int)), defaultdict(list), defaultdict(lambda: defaultdict(int))
    for base, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        dirs[:] = [d for d in dirs if d != ".git" and not Path(base, d).is_symlink()]
        for name in sorted(names):
            p = Path(base, name)
            if p.is_symlink():
                skipped.append(str(p.relative_to(root)))
                continue
            try:
                s = p.stat()
            except FileNotFoundError:
                skipped.append(str(p.relative_to(root)) + " (changed during scan)")
                continue
            rel = p.relative_to(root)
            key = (s.st_dev, s.st_ino)
            record = {"path": str(rel), "bytes": s.st_size, "allocated_bytes": getattr(s, "st_blocks", 0) * 512,
                      "device": s.st_dev, "inode": s.st_ino, "links": s.st_nlink, "mtime_ns": s.st_mtime_ns, "category": purpose(rel)}
            files.append(record)
            links[key].append(str(rel))
            group = stage(rel)
            ext = "".join(rel.suffixes[-2:]) if rel.suffix == ".gz" else rel.suffix or "<none>"
            for values in [totals, by_stage[group], by_type[ext]]:
                values["logical_bytes"] += s.st_size
                values["files"] += 1
                if key not in seen:
                    values["unique_inode_bytes"] += s.st_size
                    values["allocated_unique_inode_bytes"] += record["allocated_bytes"]
            if key not in seen and rel.suffix == ".npz" and not any(x.startswith(".venv") for x in rel.parts):
                try:
                    with zipfile.ZipFile(p) as z:
                        entries = z.infolist()
                        archives[group]["payload_bytes"] += sum(i.file_size for i in entries)
                        archives[group]["compressed_payload_bytes"] += sum(i.compress_size for i in entries)
                        archives[group]["uncompressed_members"] += sum(i.compress_type == zipfile.ZIP_STORED for i in entries)
                        archives[group]["archives"] += 1
                except (zipfile.BadZipFile, OSError) as error:
                    record["archive_error"] = str(error)
            seen.add(key)
    return {"root": str(root), "totals": dict(totals), "by_stage": {k: dict(v) for k, v in by_stage.items()},
            "by_type": {k: dict(v) for k, v in by_type.items()}, "archive_headers": {k: dict(v) for k, v in archives.items()},
            "hard_link_groups": [p for p in links.values() if len(p) > 1], "skipped_symlinks_or_changed_files": skipped,
            "largest_files": sorted(files, key=lambda x: x["bytes"], reverse=True)[:25], "files": files,
            "allocation_note": "stat blocks, deduplicated by inode; excludes directory blocks and cannot resolve clone/snapshot extent sharing"}


def cleanup_candidates(report, minimum_age_hours=24):
    root, now = Path(report["root"]), time.time_ns()
    candidates = []
    html = [root / f["path"] for f in report["files"] if f["path"].endswith(".html")]
    html_text = {}
    for item in report["files"]:
        rel = Path(item["path"])
        if any(p.startswith(".venv") for p in rel.parts):
            continue
        reason = None
        if rel.name == ".DS_Store": reason = "OS directory metadata"
        elif "__pycache__" in rel.parts and rel.suffix == ".pyc": reason = "regenerable Python bytecode outside environments"
        elif rel.name.startswith(".vtclip-tmp-") and (now - item["mtime_ns"]) / 3.6e12 >= minimum_age_hours:
            reason = "old managed staging file; verify no process still owns it"
        elif rel.parent.name == "report_assets" and re.fullmatch(r"[a-f0-9]{64}\.png", rel.name):
            # Shared images are protected if ANY local HTML mentions their
            # content key. A stale figure/PDF is never inferred from a name.
            referenced = False
            for path in html:
                if path not in html_text: html_text[path] = path.read_text(errors="replace")
                if rel.name in html_text[path]: referenced = True; break
            if not referenced: reason = "managed content-addressed image unreferenced by local HTML"
        if reason:
            candidates.append({**item, "reason": reason})
    grouped = defaultdict(list)
    for f in candidates: grouped[f["device"], f["inode"]].append(f)
    upper = sum(v[0]["allocated_bytes"] for v in grouped.values() if len(v) >= v[0]["links"])
    return {"mode": "dry-run only; no deletion implemented", "candidates": candidates,
            "logical_bytes_listed": sum(f["bytes"] for f in candidates), "allocated_release_upper_bound": upper,
            "protected": "models, caches, nuisance fits/frames/QC, configurations, evaluation tables and historical reports are never cleanup candidates"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "cleanup"], nargs="?", default="audit")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--json", action="store_true", help="Print machine-readable inventory/candidates")
    p.add_argument("--minimum-age-hours", type=float, default=24, help="Minimum age of managed staging candidates")
    a = p.parse_args(argv)
    if not a.root.is_dir() or a.minimum_age_hours < 0:
        p.error("Existing directory and nonnegative staging age required")
    report = inventory(a.root)
    if a.action == "cleanup":
        result = cleanup_candidates(report, a.minimum_age_hours)
        if a.json: print(json.dumps(result, indent=2)); return
        print(result["mode"])
        for f in result["candidates"]: print(f"{f['bytes']:>12,}  {f['path']}  [{f['reason']}]")
        print("Potential allocated release (upper bound):", result["allocated_release_upper_bound"], "bytes")
        print(result["protected"])
    elif a.json:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(report["totals"], indent=2))
        print("Stage logical / unique-inode bytes (shared bytes attributed to first sorted path):")
        for name, values in sorted(report["by_stage"].items(), key=lambda x: -x[1]["logical_bytes"]):
            print(f"{values['logical_bytes']:>15,} / {values.get('unique_inode_bytes', 0):>15,}  {name}")
        print("Hard-link groups:", len(report["hard_link_groups"]), "·", report["allocation_note"])
