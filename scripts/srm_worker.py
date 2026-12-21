#!/usr/bin/env python3
"""Official BrainIAK worker; MPI is imported only after parsing explicit inputs."""
import argparse
from pathlib import Path
from vtclip.runtime import path, bundle_directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-cache", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dimensions", type=int, nargs="+", default=[10, 20, 40, 80, 120])
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    from vtclip._srm import fit_models
    from threadpoolctl import threadpool_limits

    with bundle_directory(), threadpool_limits(limits=1):
        fit_models(
            path(args.training_cache),
            path(args.output_dir),
            args.dimensions,
            args.iterations,
            args.seed,
        )


if __name__ == "__main__":
    main()
