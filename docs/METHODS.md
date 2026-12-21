# Frozen scientific settings and isolation

> **Note (this version):** settings are now generated from `config/study.toml` and are not hash-locked; see [CHANGES.md](CHANGES.md). The scientific settings below are unchanged. Where this text says *frozen*, read *the default setting*.

This package preserves the inspected **v2 clip** workflow. The historical
17-person pilot is not the present cohort. `resources/numerical_fingerprints.json`
records 46 transferred function/class bodies checked by normalized AST equality
against their project sources. No response fitting was performed to make that
comparison. Source/resource origins and hashes are in `source_inventory.json`.

The reviewed DK-defined anatomical VT adaptation retains every represented
bilateral fusiform/inferior-temporal vertex: 1,761 left and 1,792 right. It is not
a functional mask or an exact published Haxby ROI. Hemispheres are processed and
aligned separately, without parcel means, subsampling or cross-hemisphere maps.

Each complete clip uses a separate joint nuisance model. Motion and tissue
coefficients, eligible-row covariate means/scales and intercepts are estimated
separately for that clip. The 24 motion regressors, CSF/WM means and clip DCT are
fitted jointly on eligible original acquisition rows. Motion differences are
recomputed on the clip's original contiguous acquisition grid; the first row's
undefined within-clip derivative is set to zero and that row is excluded.
FD>0.5 mm and non-steady-state flags are censored; current before/after neighbor
counts are zero, with acquisition-level censor expansion preserved if read by
the unchanged helper. Invalid, outside-movie and unsupported-clip rows remain
NaN at their original indices. They are not zero-filled or time-compressed.

`fit_scope=clip`; drift is explicitly `partition_dct` with cutoff 0.008 Hz.
Nonconstant terms are `k=1..floor(2*N*TR*0.008)` on the complete original clip
grid before censoring, plus an intercept. A short clip may have **zero** DCT
terms; that means only the intercept supplies drift removal, not effective
0.008-Hz filtering. No extra trend, larger cutoff, whole-run basis or model
simplification is introduced. Each requested model needs full column rank,
scaled condition <=1e8 and residual df >=30. Constant/dependent columns or
insufficient observations make the clip unusable with a saved reason; no
whole-run fallback occurs. Upstream run-level CompCor/cosines are rejected.

Clip membership follows the existing half-open window:
`onset <= acquisition_time + event_offset < onset + duration`.
Event offset stays zero. Movie-relative time is `acquisition_time + offset -
onset`. The FA synchronizer alone requests `relative_time + 4.6 s`. Neither
preprocessing nor events apply that lag again; requests beyond the existing
unshifted window remain unavailable. Original scanner/stimulus clock origin and
fixed lag are upstream approximations, not newly validated timing claims.

Nuisance is fitted once per **complete clip**, before calibration fractions
0.25/0.5/1 are selected from the same stored float32 residuals. Fractions retain
the acquisition-interval prefix definition, not a new fraction within each clip.
All overlapping exports have bit-identical residuals. Complete-clip nuisance
estimation is offline denoising: later rows in a clip may influence its earlier
calibration prefix. This is not within-clip temporal prediction independence.

Runs 01–02 calibrate; runs 03–04 evaluate unseen movies. Frozen roles remain
20 references, 15 validation and 15 final-test. Only reference20+validation15
responses enter new exports, common calibration masks, normalization, maps and
scoring. Reference templates use reference calibration responses only. New
validation participants supply only their own permitted calibration data for
maps, without altering frozen reference templates. This is calibrated-subject
transfer, not zero-shot generalization.

Normalization is the current per-participant mean/SD across common valid
calibration observations for each fraction, shared across the active 35-person
QC intersection. It is applied unchanged to held-out movie responses. No
held-out response enters normalization, template fitting, prior selection or
hyperparameter selection. Invalid/constant training vertices abort; none are
dropped to make models fit.

Configured methods: GPA (6 iterations), scaled HA, rigid HA, official BrainIAK
SRM K=10/20/40/80/120 (10 iterations, seed 42), plus ProMises. SRM is compared
with reference-only anatomical PCA of matched K; full-vertex methods use the
anatomical baseline. No K is reduced for short calibration support. ProMises
uses the same new clip caches and newly fitted native/SRM baselines; its internal
links never point to prior project outputs. Its exp(-3D Euclidean distance/5 mm)
prior uses the pinned independent sub-0015 midthickness geometry, not geodesic
distance. Strengths [0,.001,.01,.1], reference-only two-run blocked CV with four
simulated reference queries, six iterations and tolerance .001 are unchanged.
Convergence/orthogonality and upstream numerical-equivalence checks remain in
fit receipts; those checks are not executed at package creation or import.

Validation defaults and required current invocation:
`--fraction 1 --split validation --bsc-min-references 16 --output-tag bsc16`.
The same available subset of the fixed references is shared across methods/arms,
requiring >=16 at each time. All compared methods use identical paired original
time observations and the joint intersection of valid 39-frame retrieval
windows within each clip/hemisphere. Singleton candidate sets are undefined.
Chance is query-specific 1/candidate count; undefined metrics remain NaN.
Tables retain candidate identities/counts, chance, coverage and exclusion reasons.

ISC retains clip Fisher/n-3 weighting and equal-run pooling. Matrix agreement
retains its frame-weighted clip then equal-run convention. BSC averages valid
queries within participant. Cohort summaries give equal weight to participants,
with 10,000 paired participant bootstrap draws (seed 42), conditional on fixed
references and fitted models. Participant-level gains and all eligibility
counts remain available. Dimension-dependent ISC/agreement should be assessed
against matched PCA for SRM. These movie diagnostics do not estimate the primary
Aim 1 participant-specific downstream task log-loss benefit. No pain stage or
social-task input is part of this package, and validation remains exploratory.

The reported exclusion categories preserve the original reason strings:
**outside movie**, **QC censor**, **clip boundary**, **unsupported clip**.
Boundary and QC flags may overlap in the accounting CSV; display colors prioritize
outside/unsupported/QC/boundary. No category changes eligibility. Resource and
packaging changes only remove repository discovery/dynamic script loading,
resolve local paths, enforce fresh namespaces and update reporting descriptions.

Reporting audits enforce pairing within each hemisphere, matching the frozen
evaluator. They do not impose an extra equality requirement across hemispheres.
Coverage/chance are reported by hemisphere; the PDF retrieval-detail panel labels
its left-hemisphere example explicitly. This is a reporting correction only; no
mask, candidate set, scoring formula or bootstrap outcome is changed.
