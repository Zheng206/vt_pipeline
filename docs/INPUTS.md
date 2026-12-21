# External inputs and bundled prerequisites

> **GitHub staging notice:** The clean staging copy does not include the resource payloads referred to below. It describes the original full bundle; restore only files whose redistribution and data-use terms have been confirmed. See [../resources/README.md](../resources/README.md).

> **Note (this version):** settings are now generated from `config/study.toml` and are not hash-locked; see [CHANGES.md](CHANGES.md). The scientific settings below are unchanged. Where this text says *frozen*, read *the default setting*.

Only original inputs are external. Use `scripts/configure_inputs.py` (rerunnable) to write
`config/inputs.local.json` with explicit `derivatives_root`, `events_root` and
`srm_python`. Relative paths supplied to any standalone command are resolved
against this folder, regardless of the shell working directory. No default
points at the parent repository. Absolute roots are recorded only in the user's
local configuration and immutable runtime request, never in shipped defaults.

Required original fMRIPrep ds007070 layout, for each of the 35 active subjects
and four runs in ses-01:

```text
<derivatives_root>/dataset_description.json
<derivatives_root>/sub-NNNN/ses-01/func/
  sub-NNNN_ses-01_task-alignvideo_acq-*_run-01_space-fsLR_den-91k_bold.dtseries.nii
  sub-NNNN_ses-01_task-alignvideo_acq-*_run-01_space-fsLR_den-91k_bold.json
  sub-NNNN_ses-01_task-alignvideo_acq-*_run-01_desc-confounds_timeseries.tsv
  sub-NNNN_ses-01_task-alignvideo_acq-*_run-01_desc-confounds_timeseries.json
```

Repeat runs 01–04. Exactly one matching direct CIFTI is required per run. No
previous denoising, interpolation, response standardization or temporal filtering
is accepted. No truncation to match mismatched confounds is allowed.

- CIFTI axes must identify seconds and fsLR32k cortical vertex identities;
  sidecar TR must match SeriesAxis step. Every retained VT vertex is joined
  independently to that participant's BrainModelAxis.
- The nuisance model uses six motion columns, their recomputed first differences,
  motion/difference squares, `csf` and `white_matter`, plus intercept and clip DCT.
  `framewise_displacement` is required for the configured 0.5-mm censor. Supplied
  non-steady-state indicators are used. Undefined initial FD is excluded.
  Existing fMRIPrep FD values and acquisition-neighbor censoring are retained.
  CompCor, DVARS thresholding, motion-outlier columns and global signal are
  disabled by the frozen current settings; optional QC measures may be exported.
- Confounds JSON is recorded when available; the configured means-based model
  does not require CompCor metadata. Missing imaging sidecars, events or dataset
  processing history are fatal.

Required original movie events from ds005256:

```text
<events_root>/sub-NNNN/ses-01/func/
  sub-NNNN_ses-01_task-alignvideo_acq-*_run-01_events.tsv
```

Event prefix must exactly match the acquisition prefix selected from the CIFTI.
The required event columns are `onset`, `duration`, `trial_type`, `stim_file`.
Video events use `trial_type=video`; `stim_file` must match the frozen segment
specification. Rating rows remain outside the fitted movie windows. Preserve
original onsets and durations; do not pre-shift them by the 4.6-second BOLD lag.

The frozen reference CIFTI is sub-0002/ses-01/run-01, under the configured
`derivatives_root`. Its header defines represented ROI identities; raw responses
are read only when the user explicitly launches processing. It is not a bundled
cache or previously processed derivative. The one-participant smoke command
therefore uses this reference participant.

The following prerequisites are **included**, with no network fetch:

- Reviewed 3,553-vertex anatomical VT mask: L=1,761, R=1,792; complete review,
  build/mapping artifacts, annotations, registration spheres and provenance.
- Frozen 50-person role/split metadata and 35-person active processing table.
  Metadata may list final-test IDs; no final-test paths/responses are opened.
- The current 14-movie common segment grid and separate run-role export table.
- ProMises original source and commit/blob/hash receipt.
- Sub-0015 external-cohort prior anatomy: two fsLR32k midthickness surfaces and
  exact topology references. These are ordinary copied files, not links.
- Available licenses and attributions; see `ATTRIBUTION.md` for local licensing
  records that were unavailable rather than invented.

Main and SRM Python environments are external dependencies. MPI shared libraries
must be provided for official BrainIAK fitting; missing/incompatible MPI fails at
that stage. No installer, data access command or stage runs on import. The
pipeline never downloads missing data or substitutes a new ROI/prior.
