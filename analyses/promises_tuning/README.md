# ProMises convergence and sensitivity

## Gain-focused validation report

Rebuild a read-only view of the saved validation results:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/sensitivity.py report \
  --output-dir vt_clip_pipeline/outputs/cohort80_promises_sensitivity_v3
```

This writes **`report_gains.html`**, preserving `report.html`, selections, model
settings and every other existing result. The main view has two figures (BSC and
Frobenius gains over anatomy against κ; both scaling conventions with left/right/
pooled panels) and a compact saved-settings summary. BSC gains are percentage
points and Frobenius gains are raw differences. Saved choices get stars;
ineligible candidates use hollow points and missing scores appear in separate
strips, never at zero gain. Full tables, convergence and technical diagnostics
from the original report are in a collapsed appendix.

κ remains selected **separately by hemisphere and scaling convention**. Pooled
curves compare the same κ across hemispheres, using matched participants. There
is no newly selected pooled κ: a pooled star appears only when both hemispheres
already selected that same κ. The summary additionally pools the saved left/right
parameter pair when those settings differ. Nothing is fitted, evaluated or retuned,
and no response/model arrays or final-test data are opened. With no saved tuning
results yet, the report command retains the original convergence-only behavior.

The current standalone workflow is `scripts/sensitivity.py`. It preserves all
historical outputs and keeps the main pipeline, nuisance fits, vertices,
separate left/right VT, 5-mm prior and evaluation definitions unchanged.
Only lightweight synthetic tests were run during implementation.

## Three separate commands

From the directory containing `vt_clip_pipeline/`, first extend fixed-κ fitting:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/sensitivity.py convergence
```

This uses **κ=0.001, scaling=False, a total cap of 60**, and the original
**absolute template-change tolerance 0.001**, with early stopping. Relative
changes remain diagnostics, not additional stopping requirements. The objective,
input centering/unit-Frobenius normalization, original mean initialization and
spatial-prior convention are unchanged. It never opens validation movie
responses or performance tables.

Then compare the scaling convention at the same fixed κ:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/sensitivity.py scaling
```

This reuses the False-mode result and fits `scaling=True` on identical reference
calibration data. It reports convergence, raw/unit-norm template differences,
rotation differences `||Rtrue-Rfalse||F/sqrt(vertices)` and calibration-action
differences `||X(Rtrue-Rfalse)||F/||X||F` for each reference participant. It does
not run validation evaluation or hyperparameter selection. Capped fits remain
clearly marked and may still be compared diagnostically; numerical failures
block downstream analysis.

Finally, **optionally** tune κ independently within each scaling convention:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/sensitivity.py tune
```

The exact grid is **[0, 0.0001, 0.0003, 0.001, 0.003, 0.01]**. Each new
candidate/scaling/hemisphere fits all **40 references once** and maps all
**20 validation participants** using their calibration runs 01–02. Primary
pooled BSC on validation runs 03–04 selects κ separately per hemisphere and
scaling convention; exact ties select the smallest κ. **Frobenius agreement is
secondary only** and never selects κ or breaks a BSC tie. The 60-step cap and
absolute tolerance are identical across every candidate. Unconverged or failed
candidates are explicitly recorded and excluded, with missing scores rather
than zeros. If a convention has no eligible candidate, its selection stays
unavailable rather than relaxing the stopping rule.

This is validation-based model selection: these validation scores are not
unbiased test estimates. All 20 final-test participants’ response/result files
remain untouched. No final-test command is added.

## Author-equivalent scaling and controlled comparisons

Both modes use `R=polar(X.T@M + κF)` on centered, unit-Frobenius fitting inputs.
For True mode, the authors' scalar is `s=sum(singular_values(X.T@M+κF))`, the
aligned training response is `s*X@R`, and the updated template is the arithmetic
mean of those aligned responses. For False mode, aligned training is `X@R`.
The implementation matches the bundled authors' numerical bodies in both modes.

The objectives recorded for the two update conventions are:

```text
False: J0 = 0.5 sum ||X_i R_i - M||F² - κ sum tr(F.T R_i)
True:  Js = 0.5 sum ||s_i X_i R_i - M||F² - κ sum s_i tr(F.T R_i)
```

`Js` is the objective consistent with the authors' scalar/rotation/template
updates for unit-norm inputs; it is not presented as a covariance-profiled
Bayesian log-posterior. Material increases/nonfinite values fail explicitly.
Do not apply a False-mode objective test to True mode or compare objective
magnitudes across modes. `objective_convention` records which diagnostic applies.

The authors return rotation-only mappers even when training uses scaled
`Xest`. Accordingly, the original rotation-only application to cached movie
responses is held fixed in both modes; learned training scalars are not applied
to reference/query movie projections. Query maps still use calibration only.
Original 39-frame candidates, anatomical baseline, per-clip feature eligibility
and 32-reference minimum remain frozen. BSC/Frobenius reuse the original paired
evaluator; ISC aggregation is skipped in this optional search.

The comparison table distinguishes (1) historical six-step False-mode κ=.001,
(2) extended False-mode κ=.001, (3) True-mode κ=.001, and (4) selected κ within
each fixed scaling convention. It labels convergence-only, scaling-only and
κ-within-convention comparisons; a selected True/False best pair is not described
as a single-factor contrast. Raw template differences include amplitude; the
unit-norm difference separates shape. At κ=0, True-mode contraction can also
produce a small absolute change, so inspect norms, scales and maps alongside
convergence. No new numerical or predictive threshold is silently introduced.

## Checkpoints, reuse and storage

Default results go to **`outputs/cohort80_promises_sensitivity_v3/`**. The previous
v1/v2 outputs remain unchanged. The existing 30-step v2 diagnosis saved scalar
traces but **no M30 template**, so it cannot resume at iteration 31. When the
source identities and trace match, the new workflow starts from the available
historical **M6**, with its recorded objective, and checks the repeated trajectory
against the 30-step trace. It does not invent a state from scalar changes.
Otherwise, with no historical diagnosis configured, it uses the original mean
initialization. A mismatched existing seed fails explicitly.

New runs save only the latest **current and preceding reference templates** at
each checkpoint (every five steps, at convergence, or at the cap). Resume keeps
normalization, state and objective unchanged; 60 is the total cap, not 60 extra
iterations. A first resumed map-change entry can be missing because old rotations
were not retained. Completed fixed-κ fits are reused without another template
fit. When maps are needed, one polar solve per reference reconstructs the final
maps from the preceding template, verifies the saved final template, and does
not advance the optimization loop.

Only four fixed-κ state files are retained: one per hemisphere/scaling pair.
Two float64 templates each require about **126 MB total before compression** for
this cohort, versus several GB for another set of dense participant maps. No
movie arrays, per-participant maps or grid-fit templates are saved. New grid
cases are scored immediately and discarded; compact completed-case progress
supports restart without repeating completed fits/evaluations. The selected
model is not refitted again. κ=.001 reuses the fixed-κ stages.

All commands accept `--config` and `--output-dir`. Configuration is
[config/sensitivity_cohort80_qc_v1.json](config/sensitivity_cohort80_qc_v1.json).
Rerunning the same command automatically resumes/reuses matching owned results.
Checkpoints bind source/cache/prior identities, mode, κ, tolerance, algorithm
and numerical-library versions. The preceding template and scalar trajectory
must agree with the state. A changed protocol requires a new output directory.
To explicitly extend the cap further while retaining compatible template state,
use a new output directory and `--resume-from /path/to/previous/v3/output` on all
three commands, with the same new configuration. Tolerances never relax
automatically. Supported BLAS libraries are limited to one thread; backend
support varies. Per-iteration and session timing is retained.

## Compact outputs

- `report.html`: one standalone HTML with inline SVG convergence/objective,
  mapping-difference and κ-versus-validation-BSC plots.
- `convergence/{summary.json,iterations.csv}`: False-mode κ=.001 continuation.
- `scaling/{summary.json,iterations.csv,mapping_differences.csv}`: calibration-only
  sensitivity and reference-map differences, with separate convergence flags.
- `validation_tuning/{summary.csv,participant_metrics.csv,comparison.csv,selections.json}`:
  candidate failures/counts, paired BSC/Frobenius, historical/anatomical controls,
  and explicit validation-for-selection flags. `iterations.csv` and compact
  `progress.json` retain scalar trajectories and completed work.
- `checkpoints/*.npz`: latest two-template continuation state only.

Rebuild only the HTML without arrays or fitting:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/sensitivity.py report
```

A `needs_attention` calibration status returns a nonzero exit code but saves the
report; the separate scaling command can still diagnose the other convention.
Numerical failures must be resolved before tuning; iteration-cap failures stay
explicit and are ineligible for selection. A comparison to a capped κ=.001 anchor
can therefore be missing. Source results, final-test data and all other alignment
methods are unchanged.

Synthetic tests additionally cover exact interrupted/uninterrupted continuation,
True-mode objective/author equivalence, historical seed use, checkpoint identity,
no calibration-stage evaluation access, per-convention BSC selection, secondary
metric agreement, source preservation and completed-case reuse. Run the test
command at the end of this document; it uses no real imaging inputs.

---

## Earlier 30-iteration workflow (run.py; retained unchanged)

The default workflow diagnoses **only κ=0.001**, then optionally selects
regularization using the **40 references and 20 validation participants**.
It never accesses the 20 final-test participants’ response/result files, changes
historical outputs, or reruns nuisance regression/GPA/HA/SRM. No eight-fold
reference cross-validation runs unless you explicitly request `reference-cv`.

## A. Diagnose convergence

From the directory containing `vt_clip_pipeline/`:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/run.py diagnose
```

Defaults come from [config/efficient_cohort80_qc_v1.json](config/efficient_cohort80_qc_v1.json):
κ=0.001, **30 maximum iterations**, early stopping at the original **absolute
Frobenius template change ≤0.001**. Relative changes are recorded only; no extra
relative/map stopping requirement is enabled. The main pipeline’s settings and
historical six-iteration results remain unchanged.

Each hemisphere fits once using all 40 reference calibration matrices from
runs 01–02. Initialization, centered/unit-Frobenius input normalization,
objective, scaling=False, reflection=True, and saved anatomical prior are
unchanged. The original data cross-product remains `X.T @ M + κ F`, with the
existing unnormalized `exp(-distance_mm/5 mm)` prior. There is no warm start,
damping, tolerance relaxation, prior rescaling, validation query mapping, or
held-out evaluation during diagnosis. Initial changes are checked against the
saved historical trace.

The default output root is `outputs/cohort80_promises_convergence_v2/`:

- `diagnosis/report.html`: one lightweight standalone report with inline plots.
- `diagnosis/iterations.csv`: separate left/right per-iteration absolute/relative
  template changes, objective, cumulative/per-iteration seconds, convergence
  flags, map-change and numerical diagnostics.
- `diagnosis/summary.json`: stopping reasons, behavior classifications, timing,
  original-trace check, configuration and source/code fingerprints.
- `workflow.json`: ownership marker protecting other output directories.

An iteration-limit stop differs from a numerical failure. If unconverged, the
report describes **progressing**, **plateauing**, or **oscillating** behavior.
The explicit tail heuristics are descriptive, never stopping-rule replacements:
a plateau has normalized objective improvement ≤1e-6 and <5% reduction in
absolute changes over five recent steps; an oscillation flag needs at least
two recent two-step changes below 25% of one-step relative changes.
Too few iterations are labeled insufficient to establish a plateau/cycle.

The command saves diagnostics and returns a nonzero exit code if attention is
needed. Inspect the report before deciding the next step. If you explicitly
increase the cap, retain the original tolerance and rerun diagnosis with
`--overwrite`; there is no automatic retry or relaxation. Optional tuning
requires verified convergence in both hemispheres and matching settings/data.

## B. Optional validation-based regularization tuning

Only after diagnosis is verified:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/run.py validation-tune
```

The modest default grid is `[0, 0.0003, 0.001, 0.003, 0.01]`, configurable before
tuning. For **each candidate and hemisphere**, the workflow:

1. Fits the reference template **once**, using all 40 references and calibration
   runs 01–02. Every candidate uses the same cap and original tolerance.
2. If converged, estimates all 20 validation maps using only each participant’s
   calibration runs 01–02 against that frozen reference template.
3. Evaluates primary pooled BSC on **validation runs 03–04**, using the original
   39-frame windows, anatomical baseline, 32-reference minimum, feature
   eligibility and frozen original all-method candidate sets.
4. Selects the largest mean validation BSC separately per hemisphere; exact ties
   choose the smallest κ. Failed or unconverged candidates are explicitly
   ineligible; their missing BSC is never replaced with zero.

All 20 validation participants are mapped/evaluated. Existing undefined BSC
stays missing; participant records and the valid count make this visible.
The paired baseline/outcome eligibility checks enforce the same included
records across eligible candidates. A changed feature/candidate/baseline support
causes an explicit failure rather than a misleading performance comparison.

This is **validation-based hyperparameter selection**. Runs 03–04 validation
scores are now tuning scores, **not unbiased generalization/test estimates**.
No final-test evaluation is provided or started. Settings must not be presented
as independently validated using the same selection scores.

Compact outputs under `validation_tuning/`:

- `summary.csv`: candidate strengths, convergence/failure reasons, numerical
  criteria, timing, valid participant counts, mean validation/anatomical/original
  BSC, gains and the selected candidate.
- `selection.json`: selected strengths, identical optimizer settings, input
  provenance, and explicit validation-for-selection/final-test-exclusion flags.
- `participant_bsc.csv`: paired participant BSC and gains, including missingness.
- `iterations.csv`: per-candidate reference convergence traces and elapsed times.

The BSC-only evaluator reuses the existing BSC implementation and skips ISC
aggregation/Frobenius computation. Temporary prediction diagnostics are removed;
no imaging arrays, templates or dense fitted maps are saved. Diagnosis discards
its maps, so optional tuning refits κ=0.001 once per hemisphere along with the
other candidates; there is no additional selected-model refit or eight-fold CV.
With the default grid, diagnosis needs **2 reference fits**, optional tuning
**10**, rather than the previous 144 candidate/fold/hemisphere fits.

## Configuration, preservation and report rebuilding

Both commands accept `--config /path/to/settings.json` and
`--output-dir /path/to/new/experiment`. Config `source_run` is relative to
`vt_clip_pipeline/`; command-line paths are relative to your shell. Existing
results are protected unless you explicitly use `--overwrite`. A new diagnosis
invalidates only its own previous validation-tuning summaries. Historical source
runs, previous `cohort80_promises_tuning_v1` results, other workflows and final-test
data remain untouched. The grid may change without redoing diagnosis; changing
the optimizer, source, participants or hemispheres requires a matching diagnosis.

Rebuild the convergence HTML from compact files only:

```bash
vt_clip_pipeline/.venv/bin/python -B \
  vt_clip_pipeline/analyses/promises_tuning/scripts/run.py report
```

Fits/candidates run serially. Native BLAS threading depends on the installed
backend; `threadpoolctl` limits supported libraries. Measured per-iteration and
per-candidate times support a machine-specific runtime estimate.

## Previous reference-only CV: explicit opt-in only

The older modules/config/results remain available. The old ambiguous `tune`
command has been removed so it cannot accidentally start eight-fold CV.
`run.py reference-cv` explicitly invokes the previous reference-only eight-clip
procedure, using `config/cohort80_qc_v1.json` and the v1 output location. The
legacy `evaluate` command replays that previously locked fit; it does not start
CV. Use explicit new output directories when exploring either legacy command.
Neither is part of the two-step default workflow above.

## Lightweight synthetic tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/vtclip-matplotlib-cache \
vt_clip_pipeline/.venv/bin/python -B -m unittest discover \
  -s vt_clip_pipeline/analyses/promises_tuning/tests -v
```

Tests cover original numerical behavior/orthogonality/objective, timing fields,
classification heuristics, original stopping requirements, reference-only
diagnosis, all-reference/all-validation candidate selection, one reference fit
per candidate, BSC-only/full-evaluation agreement, explicit failures, no final-test
member access, no default reference CV, compact outputs and source preservation.
All test data and fitting/evaluation operations are small and synthetic.
