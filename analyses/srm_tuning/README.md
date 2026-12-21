# Validation-only SRM dimensionality selection

## Gain-focused report from existing results

The report-only command now writes **`report_gains.html`**, leaving the previous
`report.html` and all result/configuration files unchanged:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/srm_tuning/scripts/run.py --report-only \
  --output-dir vt_clip_pipeline/outputs/cohort80_srm_tuning_50iter_v2
```

The main view contains only two figures (BSC and secondary Frobenius gains over
anatomy and PCA-K, each with left/right/pooled panels) and one saved-configuration
summary. Zero lines, saved-selection stars, hollow ineligible points and separate
missing-score strips distinguish the cases. BSC differences are percentage points;
Frobenius differences remain raw. The complete previous report, including full
tables and convergence/technical diagnostics, is inside a collapsed appendix.
Pooling requires matched participant records in both hemispheres and averages
hemispheres within participant before averaging participants. It does not select
a new K. Only compact saved outcomes, metadata and the existing HTML are read;
no image/model arrays, fitting or evaluation are accessed.

## Current workflow: 50 iterations and checkpoint stability

The default command now runs **50 fixed BrainIAK probabilistic SRM EM iterations**
for each K in **10, 20, 40, 80, 120**, independently in left/right VT. Seed 42,
official initialization and updates, reference40, validation20, nuisance outputs,
calibration-only preprocessing, feature selection, PCA-K baselines and metric
definitions are unchanged. The original ten-iteration config/results are preserved.

From the directory containing `vt_clip_pipeline/`:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/srm_tuning/scripts/run.py \
  --config vt_clip_pipeline/analyses/srm_tuning/config/cohort80_50iter.json \
  --output-dir vt_clip_pipeline/outputs/cohort80_srm_tuning_50iter_v2
```

These are also the defaults, so the command without either option is equivalent.
The main Python handles evaluation/reporting; `.venv-srm/bin/python` handles
BrainIAK, as before. Nothing was fitted on real imaging data during implementation.

**Diagnostic convergence is not early stopping.** All fits run 50 iterations.
Keep the existing relative likelihood tolerance **1e-4** for **three consecutive
changes**, and the existing safeguard against relative likelihood decreases
greater than 1e-7. Evaluate this diagnostic separately at iterations **10, 20, 30,
50**, using only the likelihood prefix available at that point. Save likelihood,
relative change, reference reconstruction SSE, orthogonality/noise checks,
convergence flags and timing. The likelihood hook uses BrainIAK's iteration-start
E-step parameters; maps are the outputs after that iteration's M-step. Lightweight
tests verify exact equality with independent official fits of each prefix length.

**Score all numerically valid checkpoints**, including unconverged fits, on the
existing 20 validation participants (Session 1 calibration 01–02; unseen movies
03–04). Unconverged fits are labeled `scored_unconverged`, with red crosses in the
final K-versus-BSC figure. Numerical and evaluation failures stay explicit. Changed
feature/candidate/query support aborts the affected evaluation instead of silently
changing the comparison. Original support is loaded once per K/hemisphere and
reused across checkpoints. Frobenius and dimension-matched PCA-K are secondary.

**Primary selection uses iteration 50 only.** Average left/right pooled BSC equally
within each validation participant, then average the 20 participant means equally.
Require both hemisphere fits to pass the unchanged convergence diagnostic and all
validation BSC records to be estimable. Choose the smaller K on an exact tie.
Earlier checkpoints never select the iteration count or K. Descriptive scores for
ineligible K remain visible. If none qualifies, the report states `no_eligible_K`
and does not publish a frozen configuration.

The report compares BSC and mappings between adjacent checkpoints and against
iteration 10. Raw mapping changes can reflect rotation of the common latent
coordinate system. Therefore it also reports one **reference-only global gauge
alignment** and a subspace distance for reference and validation participants.
The gauge adjustment is used only for diagnostics, never for fitting or scoring.
Repeated checkpoint/hemisphere observations are not independent participants.

One uninterrupted fit supplies all four checkpoints; there are no prefix refits
in the analysis. BrainIAK has no supported continuation API for these historical
saved fits, so the new run replays from the same seed/initialization rather than
pretending to resume from iteration 10. If the ten-step checkpoint matches all
historical parameters/maps exactly, its existing validation scores are reused.
Otherwise the same original evaluator computes its scores. The worker pauses
while each checkpoint is evaluated and its single temporary **maps-only** archive
is deleted. No response arrays, shared responses, covariance grids or permanent
model grids are copied. Fit timing excludes those evaluation pauses; total wall
time includes them.

Rerunning the identical command reuses completed cases. An interrupted in-flight
case replays its deterministic fit and reuses completed checkpoint evaluations
after verifying the likelihood prefix. Historical outputs and final-test response,
QC and result files remain untouched.

Outputs under `outputs/cohort80_srm_tuning_50iter_v2/`:

- `report.html`: final K-versus-BSC, likelihood/relative-change trajectories,
  checkpoint BSC changes, mapping stability, comparison/QC tables and expandable
  participant-level paired gains.
- `checkpoint_qc.csv`, `checkpoint_metrics.csv`, `checkpoint_comparison.csv`:
  diagnostics and BSC/Frobenius scores for every captured checkpoint.
- `bsc_stability.csv`, `mapping_stability.csv`: paired participant changes,
  including raw/gauge-aligned/subspace mapping differences. Missing/unmatched
  scores remain missing, with explicit flags rather than zero changes.
- `participant_metrics.csv`, `comparison.csv`, `fit_qc.csv`, `convergence.csv`:
  final-iteration scores/gains, fit QC and the full 50-row likelihood traces.
- `selection.csv`, `selection.json`: final-iteration aggregation and eligibility.
- `frozen_srm_configuration.json`: created only when an eligible K is selected;
  includes **50 iterations**, seed, convergence settings, roles, feature/cache/
  source/software identities, and original evaluation definitions. It clearly
  separates the historical source settings from the updated frozen settings.
- `workflow.json`, `progress.json`: reproducibility and compact restart records.

Rebuild the report from compact files only:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/srm_tuning/scripts/run.py --report-only \
  --output-dir vt_clip_pipeline/outputs/cohort80_srm_tuning_50iter_v2
```

Final-test evaluation remains a separate future action. Keep reference40 fixed,
map final-test participants with calibration only, and never choose K or stopping
settings using final-test movies. Selected validation scores are optimistic and
must not be described as independent test performance.

The synthetic test commands at the end of this README cover the new checkpoints,
exact official prefix equivalence, streaming storage, gauge diagnostics, descriptive
unconverged scoring, final-only selection and no-qualifying-model handling.

## Earlier ten-iteration protocol (retained config)

The following description documents the original
`config/cohort80_qc_v1.json` protocol. Its default settings below refer to that
earlier configuration, not the new command defaults. Use an explicit config and
a new output directory if reproducing it; do not overwrite historical results.

This optional workflow selects one SRM dimension from **10, 20, 40, 80, 120**
using the existing **40 reference / 20 validation / 20 final-test** split.
It reads only fraction-1 calibration caches and validation results/responses.
Final-test participant metadata are counted to verify the split; their response,
QC and result files are never opened. Historical outputs are read-only.

From the directory containing `vt_clip_pipeline/`:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/srm_tuning/scripts/run.py \
  --config vt_clip_pipeline/analyses/srm_tuning/config/cohort80_qc_v1.json \
  --output-dir vt_clip_pipeline/outputs/cohort80_srm_tuning_10iter_replay
```

The command uses the main Python environment for evaluation/reporting and the
existing `vt_clip_pipeline/.venv-srm/bin/python` for official BrainIAK fitting.
Use `--srm-python /path/to/your/SRM/environment/bin/python` if needed.
The worker uses `MPI.COMM_SELF` and limits numerical libraries to one thread.
Nothing runs at import time, and implementation tests use synthetic arrays only.

## Fixed design and selection rule

- Fit the probabilistic `brainiak.funcalign.srm.SRM` model using all 40 reference
  participants on Session 1 runs 01–02; fit validation query maps with the official
  `transform_subject` API on those participants' calibration only. Reference
  parameters remain frozen. Evaluate unseen validation movies in runs 03–04.
- Default fitting settings remain **10 iterations, seed 42**, with the original
  random initialization, reference ordering, normalization, hemisphere-specific
  features, nuisance regression, sample clock and movie map application `X @ W`.
  No additional centering, z-scoring or subtraction of BrainIAK `mu` is introduced
  at movie application. There is no nuisance refit or reference cross-validation.
- **Choose a single K:** use the existing participant-level *pooled* BSC for
  runs 03–04, average left/right BSC equally within each validation participant,
  then average the 20 participant means equally. Exact ties choose the smaller K.
  Every validation participant and both hemispheres must be estimable, and both
  reference fits must pass convergence/numerical checks. A missing hemisphere or
  participant excludes that K instead of changing the aggregation weights.
- Frobenius agreement is secondary and never selects K or breaks a tie.
  Hemisphere-specific paired SRM-minus-anatomy and SRM-minus-PCA-K gains are
  reported. PCA-K is the existing shared reference-only anatomical PCA baseline,
  applying `(X - PCA_mean) @ projection`; it is not the full vertex baseline.
  Full-vertex anatomy comes from the configured original anatomical control
  (`ProMises`' anatomical arm), on the same frozen retrieval queries.
- The original 39-frame BSC windows, per-clip candidate sets, minimum reference
  coverage (32 for this source), paired feature eligibility, and metric
  aggregation are held fixed. New maps that invalidate original support cause
  an explicit failure. Original PCA baseline values and query counts are checked.

## Convergence and reuse

BrainIAK's probabilistic SRM always runs its configured number of iterations;
it does **not** provide a native stopping tolerance or convergence flag. This
workflow observes its full-precision likelihood hook without changing any update.
The hook describes iteration-start/E-step parameters, not a separately evaluated
post-update objective. A prespecified operational diagnostic requires:

```text
relative change = (likelihood[t] - likelihood[t-1]) / max(abs(likelihood[t-1]), 1)
abs(relative change) <= 1e-4 for the last 3 changes
no relative decrease greater than 1e-7 anywhere in the trace
```

These thresholds are explicit analysis settings, not claimed BrainIAK defaults
or proof of a global optimum. Fits also require finite parameters, positive
noise variances and column orthogonality within `1e-8`. Reconstruction error is
the mean reference calibration `||X-mu-W S||² / ||X-mu||²`, using BrainIAK's
reference means. Timing, iteration count and failures are saved per K/hemisphere.

Historical models lack convergence traces. One diagnostic replay per K/hemisphere
is therefore necessary; existing maps cannot honestly be labeled converged from
their manifest alone. If replay matches **all saved maps and fitted parameters
exactly**, historical validation scores are reused, without movie reevaluation.
Otherwise the existing paired evaluator scores the new maps on frozen original
support. Failed/unconverged models are not evaluated or silently selected.

If the ten-step fits do not converge, the report records that result; **no K is
frozen unless an eligible candidate exists**. Inspect the calibration trajectories
before choosing a larger iteration count. Use a new config and output directory,
apply the same count to every K/hemisphere, and do not relax tolerance based on
validation performance. For example, after choosing a larger common cap, copy
the provided JSON, change `iterations`, and run:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/srm_tuning/scripts/run.py \
  --config /path/to/new_srm_config.json \
  --output-dir vt_clip_pipeline/outputs/cohort80_srm_tuning_v2
```

Completed compact results are reused when rerunning the same command. Source,
code or configuration changes require a new output directory. At most one
temporary candidate model is saved at a time and is removed after scoring;
there are no permanent imaging arrays or model-grid copies.

## Results and frozen configuration

Historical output: `vt_clip_pipeline/outputs/cohort80_srm_tuning_v1/`.
The explicit reproduction command above uses a fresh `cohort80_srm_tuning_10iter_replay/`.

- `report.html`: standalone inline-SVG K-versus-BSC and convergence figures,
  hemisphere/metric comparison table, fit QC and interpretation.
- `participant_metrics.csv`, `comparison.csv`: paired SRM/PCA/anatomical BSC and
  Frobenius results, participant counts and gains. Participant SD describes
  variation; it is not a confidence interval.
- `fit_qc.csv`, `convergence.csv`: numerical checks, reconstruction error,
  runtime, convergence decisions and likelihood trajectories.
- `selection.csv`, `selection.json`: global aggregation, eligibility and choice.
- `frozen_srm_configuration.json`: written only after all candidates finish and
  an eligible K is selected. Includes K, fitting settings, random seed, operational
  convergence requirements, reference/validation IDs, sealed final-test role and
  split-table identity, feature/cache identities, source code/library provenance,
  and the original preprocessing/evaluation definitions.
- `workflow.json`, `progress.json`: compact provenance and completed work for restart.

Rebuild just the HTML from compact files:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/srm_tuning/scripts/run.py --report-only \
  --output-dir vt_clip_pipeline/outputs/cohort80_srm_tuning_10iter_replay
```

The configuration is ready to be consumed by a future **separate, independent
final-test evaluation**; this workflow does not implement or invoke final-test
access. Keep the reference40 fixed, never add validation participants to it, and
never reselect K on final-test data. Preserve reference calibration normalization,
feature identities and the synchronized reference fitting clock. Final-test query
maps must use only their runs 01–02 before scoring runs 03–04.

The two hemispheres and five K values are repeated measurements of the same
participants. Validation performance after selecting K is optimistic and does not
estimate independent test performance. A favorable BSC gain over full-vertex
anatomy may also reflect dimension reduction; the paired PCA-K comparison helps
separate that contribution from incremental functional alignment benefit.

## Lightweight synthetic tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
vt_clip_pipeline/.venv/bin/python -B -m unittest discover \
  -s vt_clip_pipeline/analyses/srm_tuning/tests -p test_tuning.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
vt_clip_pipeline/.venv-srm/bin/python -B -m unittest discover \
  -s vt_clip_pipeline/analyses/srm_tuning/tests -p test_worker.py
```

Tests cover exact agreement with official BrainIAK, seed reproducibility,
orthogonality, likelihood diagnostics, protected final-test archive members,
paired PCA/anatomical support, global selection/tie-breaking, rejection of
unconverged/incomplete cases, output ownership and source preservation, restart,
and omission of permanent model arrays.
