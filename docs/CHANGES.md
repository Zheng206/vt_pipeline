# Changes from the original frozen package

The numerical methods, default settings and participant split are unchanged.
What changed is how the pipeline is run and configured.

## Removed: freezing and hash locks

- No code/config/resource fingerprint (`bundle_manifest.json`, `frozen_files`)
  and no development-mode switch. Editing code or settings never blocks a run.
- No check that input files, outputs, prior surfaces, the VT mask, the ProMises
  source or the participant tables match stored SHA-256 hashes. Large input
  files are no longer hashed (stage 02 is faster).
- Package versions are reported (and warned about) in `environment.json`, not enforced.
- No "fresh namespace" rule: every stage replaces its own previous output.
  Stage 06 replaces the folder for its `--output-tag`.
- No ProMises `--resume`; rerunning `--action promises` refits it.
- Stage 01 can be rerun for an existing run to refresh its settings.
- `run-all` no longer needs `--execute-all`, and accepts `--start` / `--stop`.

Kept on purpose:
- Vertex-order fingerprints (`identity_sha256`): they are a fingerprint of the
  vertex list, used so hemispheres and participants are never misaligned.
- Final-test participants are never read; stages 05/06 need the full cohort.
- Lightweight stale-output checks that name the stage to rerun (nuisance
  settings vs stage 02 output, cache settings, cache build time vs models,
  native/SRM refits vs ProMises copies).

## Added: configuration generators

- `config/study.toml`: all settings in one commented file.
- `config/participants.csv`: participant_id, split_role.
- `scripts/make_configs.py`: writes `nuisance.json`, `base.json`, `promises.json`
  and the participant tables (`analysis_split.csv`, `alignment_participants.csv`,
  `reference_validation.csv`, `selection_metadata.json`) plus
  `acquisition_partitions.csv`. With the shipped settings it reproduces the
  original files (verified), apart from removed hash fields, two generic text
  descriptions and the new `bsc_min_references` key.
- `scripts/make_split.py`: random reference/validation/final-test split, or keep
  existing roles and add new participants.
- `scripts/find_participants.py`: scans data folders (optionally with MRIQC
  measures) and lists participants with all four runs ready.

## Other changes

- `--bsc-min-references` accepts any number (default from `study.toml`); the
  default output tag is `bsc<N>`.
- SRM dimensions, iterations and seed come from the settings (previously
  hard-coded in the SRM worker).
- Reports show the actual numbers of references and validation participants
  and the configured methods.
- A final-test group is optional (at least 2 references and 1 validation needed).
- Stage 04 defaults to the run's first participant.
- Fixed: the SRM interpreter path was resolved through symlinks, which pointed a
  virtual environment's `bin/python` at the base Python outside the environment.
- Clearer error messages that say which stage to rerun.

## Calibration fractions

- `--fraction all` (or 0.25 / 0.5 / 1) on stages 05 (native, srm, promises), 06 and 07.
- Stage 07 writes one report per fraction (`report/fraction-F/`) plus a comparison
  across fractions (`report/fractions/`) and an index page (`report/index.html`).
  Previously the report existed only for fraction 1 (`report/summary/`, `report/figures/`).

## Testing

All seven stages were run end to end on a synthetic fMRIPrep-like dataset
(8 processed participants, the real VT mask and movie timings, real BrainIAK
SRM), including reruns over existing outputs, stale-model detection, `run-all`
with `--start/--stop`, and the one-participant refusal for stages 05/06. The
synthetic unit tests in `tests/` pass. It has not been run on the real data.
