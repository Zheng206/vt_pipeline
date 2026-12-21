# VT Clip Movie-Alignment Pipeline

This project reproduces a ventral temporal (VT) cortex workflow that processes fMRI movie responses, removes nuisance signal, aligns participants with multiple functional-alignment methods, and evaluates performance on unseen movies.

The pipeline supports hyperalignment, SRM, and ProMises, and reports validation results through figures, tables, and an HTML report. Scientific settings and participant roles are preserved in `config/`.

Reproduction requires externally supplied fMRIPrep derivatives and movie-event files, plus the resource files described in [resources/README.md](resources/README.md). Their redistribution and data-use terms must be confirmed before use or publication.

## Setup

The main pipeline uses Python 3.11+ (tested with 3.13); official BrainIAK SRM fitting uses Python 3.10 plus MPI. From this directory:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-main.txt
.venv/bin/python -m pip install --no-deps -e .

python3.10 -m venv .venv-srm
.venv-srm/bin/python -m pip install -r requirements-srm.txt
.venv-srm/bin/python -m pip install --no-deps -e .
.venv-srm/bin/python -m pip install mpich
```

Once authorized resources and input data are in place, configure local data paths and run the seven-stage workflow:

```bash
.venv/bin/python scripts/configure_inputs.py \
  --derivatives-root /path/to/fmriprep --events-root /path/to/raw/bids \
  --srm-python .venv-srm/bin/python

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python scripts/pipeline.py run-all --run cohort
```

See [docs/RUNNING.md](docs/RUNNING.md), [docs/INPUTS.md](docs/INPUTS.md), and [docs/METHODS.md](docs/METHODS.md) for workflow, data layout, and scientific methods. Tests that exercise resource-dependent methods require the authorized resource files. See [docs/GITHUB_RELEASE_NOTES.md](docs/GITHUB_RELEASE_NOTES.md) for the pre-publication checklist.

## Contents

- `src/`, `scripts/`, `analyses/`, `tests/`: pipeline package, core and tuning entry points, and synthetic/unit tests.
- `config/`: frozen scientific settings and participant-role metadata; local input paths are excluded.
- `docs/`: methods, input requirements, environment, attribution, and run instructions.
- No analysis outputs, exploratory notebooks, virtual environments, raw data, or resource payloads.
