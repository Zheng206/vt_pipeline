# Fixed-duration movie-variety experiment

This separate experiment asks **how many distinct calibration clips help at a
fixed elapsed calibration time and matched usable observations**. It compares
1, 2 and 4 training clips
from runs 01–02, then uses the existing stage 05–06 fitting and evaluation on the
same unseen movies from runs 03–04. The seven stages, their defaults, and the
calibration-fraction experiment are unchanged. Stages 01–03 must already be
complete for the source run; stages 04–07 are not prerequisites.

From the folder containing `vt_clip_pipeline/`, replace `cohort` with your
existing source run name:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# Inspect feasibility only; reads existing training residuals and writes a plan.
vt_clip_pipeline/.venv/bin/python vt_clip_pipeline/scripts/movie_variety.py \
  --run cohort --action plan

# Fit/evaluate the separate experiment, then create its standalone HTML report.
vt_clip_pipeline/.venv/bin/python vt_clip_pipeline/scripts/movie_variety.py \
  --run cohort --action run

# Regenerate only the report from a completely finished experiment.
vt_clip_pipeline/.venv/bin/python vt_clip_pipeline/scripts/movie_variety.py \
  --run cohort --action report
```

Settings are in [config/movie_variety.json](../config/movie_variety.json): initially
120 seconds, up to 20 unique clip combinations per condition, and a fixed
selection seed. Use `--config /path/to/custom.json` for another settings file.
The target is rounded **down to a common frame count divisible by 1, 2 and 4**;
at TR=0.46 s, 120 s becomes 260 stimulus-grid observations, or **119.6 elapsed
seconds in every condition**. The command prints this rounding explicitly. Eligibility uses the
existing lag-aware sampler and the intersection of QC support across the same
included reference/validation participants. Final-test participants are excluded.
The plan records each clip’s actual length, individual and synchronized usable
frame counts, exclusions, and all feasible combination counts. It also reports
the matched usable time after censoring; this can be less than elapsed time. Duplicate clip
combinations are never used to fill the repeat target. With eight training clips,
there are at most eight one-clip combinations, even before duration/QC exclusions.

If any condition has no feasible combinations, planning stops with reasons and
the largest common elapsed budget supported by at least one combination per
condition, including the unchanged SRM/CV minimum usable-frame requirements.
It never automatically lowers the budget or drops a condition. You can explicitly
choose a smaller budget, for example:

```bash
vt_clip_pipeline/.venv/bin/python vt_clip_pipeline/scripts/movie_variety.py \
  --run cohort --seconds 60 --action plan
vt_clip_pipeline/.venv/bin/python vt_clip_pipeline/scripts/movie_variety.py \
  --run cohort --seconds 60 --action run
```

Use the same settings/`--seconds` for planning and running. The configured SRM
dimensions stay fixed, so a budget below 120 observations cannot support K120;
some cohorts may have **no feasible budget for the complete method set**. The
feasibility ceiling accounts for both masks/clip lengths and model/CV minimum counts.

Each selected clip supplies a fixed elapsed window of 119.6/k seconds for k
clips at the default target and TR. Reproducible stratified quantiles of feasible
window starts prevent always sampling the beginning. Windows must have enough
common usable observations for the unchanged model dimensions. The smallest
usable count across the prespecified windows determines a common total (rounded
down to a multiple of four). Within each window, an equal per-clip share of that
count is sampled evenly over its eligible observations. This matches **both total
elapsed window time and usable frame count** across all selections and conditions.
Censoring never extends the windows; extra valid observations set aside for
matching are recorded separately from censored observations. If matching leaves
too few usable rows for any configured model, the plan is infeasible.

The same start-quantile schedule is shared by selection ordinal across conditions;
it does not fully cross location with clip identity. Saved local/global indices
refer to the stimulus sampling grid, and saved response-sampling times include
the lag; the existing sampler interpolates acquisitions exactly as before.
Existing complete per-clip nuisance residuals are reused, with no nuisance
refitting. The budget controls FA calibration; the nuisance fits retain their
original complete-clip context. Only the selected rows determine normalization, all represented VT
vertices remain included, and each participant calibrates their own map.

GPA, HA, HA_rigid, every configured SRM K, and ProMises retain their existing
implementations and hyperparameters, model seed, hemisphere-specific fitting,
metrics, minimum-reference rule, and matched baselines. One explicit CV extension
is necessary: ProMises normally holds out each acquisition run, which is
impossible for a one-clip calibration. **In this experiment only, all conditions
use early/late temporal halves within every selected clip as the two folds**.
The existing reference-only strength grid, query-reference count, fold
normalization and Frobenius selection objective are unchanged. These temporal
folds share per-clip nuisance fits and can remain autocorrelated. The existing
fraction experiment retains acquisition-run folds.

Outputs are separate:

```text
outputs/<run>/movie_variety/plan.json
outputs/<run>/movie_variety/clips-{1,2,4}/selection-*/
  selection.json               clip identities, exact indices/times, seeds, CV labels
  config/                      inherited scientific settings with isolated output paths
  cache/fraction-1/{L,R}/       selected training, calibration normalization, QC masks
  base/models/                 native and official SRM models
  promises/models/             frozen baselines and ProMises models/CV audits
  evaluation/{L,R}/            unchanged stage-06 metrics, baselines, coverage, predictions
  complete.json
outputs/<run>/report/movie_variety/index.html
```

The internal `fraction-1` path means rows were selected from the full residual
exports; the selected movie-variety budget is defined in `selection.json`.
The report includes performance curves, selection distributions, gains over
anatomical alignment, all pairwise condition contrasts, a duration/coverage audit,
tables, interpretation, and SVG/PNG figures. Existing SRM-versus-PCA-K summaries
are preserved alongside the anatomical comparisons. Method-specific scores and
dimensions need their corresponding baseline context.

**Interpretation:** clip count is a proxy for variety, not a direct measure of
semantic content diversity. Duration/QC constraints may produce different
eligible clip pools across conditions; the report flags this as a possible
identity-composition confound. Elapsed time and usable frames are matched separately.
It also checks included participants, selected frames, held-out frame coverage and BSC
candidate sets. A conclusion about variety should be qualified when these checks
fail. Selection SD/ranges describe sensitivity to clip selection. The selections
overlap and share evaluation participants; they are **not independent biological
replicates**. Report intervals bootstrap validation participants after averaging
within each participant over the fixed selections, with paired participant
contrasts across conditions. They are conditional on the fixed reference group,
models and realized selections, and do not represent uncertainty over new clips
or references. Missing scores require a complete participant panel across every
selection and condition for each method/metric/hemisphere, with exclusions shown.
Comparisons are exploratory and are not adjusted for multiple testing.

Rerunning `--action run` resumes completed selections from an identical plan;
an incomplete selection is rebuilt. A changed design or source receipt cannot
be mixed with existing selection outputs. Archive both movie-variety output
folders before changing a completed experiment’s settings. This experiment can
require substantial time and storage because every selection keeps its caches,
models and full stage-06 outputs. It never overwrites the existing stage 05–07
or fraction results.

Lightweight synthetic tests (no real inputs or experiments):

```bash
vt_clip_pipeline/.venv/bin/python -B -m unittest discover -s vt_clip_pipeline/tests -v
```

## Storage-only controls

New archives use lossless compressed NPZ with every existing member retained.
SVG remains the report's primary format; PNG copies can be requested through
`config/storage.json` (`extra_figure_formats`). Completed-selection reuse checks
saved selection/configuration, retained files, model/cache ZIP directories and
hemisphere evaluation completion; partial or incompatible results raise instead
of silently skipping. No fitting or cleanup is triggered by those checks.

The existing `prune_completed_selection` setting remains unchanged. It deletes
selection maps under that explicitly configured policy; set it to false before
running if frozen maps must remain available for future evaluation. The storage
audit/cleanup utility never invokes pruning or deletes existing results.
