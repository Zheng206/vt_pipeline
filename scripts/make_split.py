#!/usr/bin/env python3
"""Assign participants to reference / validation / final_test groups and write
config/participants.csv.

Two modes:
  * Fresh random split (default): shuffle all candidates with --seed.
  * Keep existing roles (--keep config/participants.csv): participants already
    in that file keep their role; only new candidates are shuffled into the
    remaining slots.

Candidates come from a text file (one participant ID per line) or a CSV with a
participant_id column, e.g. the ready_participants.txt written by
scripts/find_participants.py.

Example (expand to 100 while keeping the current 50 roles):
  python scripts/make_split.py --candidates ready_participants.txt \\
      --n-reference 40 --n-validation 30 --keep config/participants.csv --seed 2027

Afterwards update [cohort] created_at / candidate_source / seed /
selection_policy in config/study.toml, then run scripts/make_configs.py.
Uses only the Python standard library.
"""
import argparse
import csv
import random
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = ["reference", "validation", "final_test"]


def resolve(value):
    value = Path(value).expanduser()
    return value if value.is_absolute() else ROOT / value


def read_ids(path):
    text = path.read_text().splitlines()
    if text and "participant_id" in text[0]:
        return [r["participant_id"].strip() for r in csv.DictReader(text)]
    return [line.strip() for line in text if line.strip() and not line.startswith("#")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", required=True, help="text file of IDs or CSV with participant_id")
    p.add_argument("--n-reference", type=int, required=True)
    p.add_argument("--n-validation", type=int, required=True)
    p.add_argument("--n-final-test", type=int, help="default: all remaining candidates")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--keep", help="existing participants.csv whose roles are kept")
    p.add_argument("--output", default="config/participants.csv")
    args = p.parse_args()

    candidates = sorted(set(read_ids(resolve(args.candidates))))
    bad = [c for c in candidates if not re.fullmatch(r"sub-[A-Za-z0-9]+", c)]
    if bad:
        sys.exit(f"Invalid participant IDs: {bad[:5]}")
    study = tomllib.loads((ROOT / "config/study.toml").read_text())
    geometry = study["promises"]["geometry_subject"]
    if geometry in candidates:
        print(f"Removing {geometry}: it supplies the ProMises prior anatomy (see study.toml)")
        candidates.remove(geometry)

    n_final = len(candidates) - args.n_reference - args.n_validation if args.n_final_test is None else args.n_final_test
    target = {"reference": args.n_reference, "validation": args.n_validation, "final_test": n_final}
    if min(target.values()) < 0 or sum(target.values()) > len(candidates):
        sys.exit(f"Requested {target} but only {len(candidates)} candidates")

    assigned = {role: [] for role in ROLES}
    if args.keep:
        with resolve(args.keep).open() as f:
            for row in csv.DictReader(f):
                sid, role = row["participant_id"].strip(), row["split_role"].strip()
                if sid not in candidates:
                    print(f"Note: {sid} ({role}) is not among the candidates and is dropped")
                    continue
                assigned[role].append(sid)
        for role in ROLES:
            if len(assigned[role]) > target[role]:
                sys.exit(f"{len(assigned[role])} kept {role} participants exceed the target {target[role]}")

    taken = {sid for ids in assigned.values() for sid in ids}
    pool = [c for c in candidates if c not in taken]
    random.Random(args.seed).shuffle(pool)
    for role in ROLES:
        need = target[role] - len(assigned[role])
        assigned[role] += pool[:need]
        pool = pool[need:]
    if pool:
        print(f"{len(pool)} candidates left unassigned (not in any group): {pool[:5]}...")

    output = resolve(args.output)
    if output.exists():
        shutil.copyfile(output, output.with_suffix(".csv.bak"))
        print(f"Previous file saved as {output.with_suffix('.csv.bak').name}")
    with output.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["participant_id", "split_role"])
        for role in ROLES:
            for sid in sorted(assigned[role]):
                w.writerow([sid, role])
    print(
        f"Wrote {output}: "
        + ", ".join(f"{len(assigned[r])} {r}" for r in ROLES)
        + "\nNext: update [cohort] in config/study.toml, then run scripts/make_configs.py"
    )


if __name__ == "__main__":
    main()
