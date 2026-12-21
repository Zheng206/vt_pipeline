# Storage optimization summary

## Scope and preservation

Storage/serialization/report packaging only. No nuisance calculation, feature
selection, participant split, clip/fold definition, FA hyperparameter, seed,
metric, baseline, OOD formula or uncertainty estimator was changed. No imaging
pipeline or real-data experiment was run; no data was downloaded, migrated,
recompressed, deleted or moved. The existing scientific configuration JSONs and
historical results remain intact.

The read-only audit measured 79.2 GB logical versus 51.6 GB unique-inode file
sizes, including environments. Existing native/ProMises hard links already
avoid about 27.6 GB of apparent duplicate allocations. The largest unique files
are HA/HA_rigid archives (about 1.7–1.8 GB each); cache and nuisance output groups
are about 6.2 GB and 5.6 GB logically. Full measurements, dependencies, file
classes and risks are in [storage_audit.md](storage_audit.md).

## Implemented by stage

| Stage | Change | Preserved |
|---|---|---|
| 01 inventory | New read-only storage audit, categorized files and inode-aware totals | Input selection, inventory/preflight and frozen scientific configs |
| 02 nuisance | Atomic, lossless standard NPZ writes; archives already compressed remain compressed by default | All residuals, coefficients, members, masks, clocks, features, CSV/QC and warning content |
| 03 verification | Existing verifier and ordinary NumPy readers retained | Full run/interval/clip reconstruction and required exports; no checks removed |
| 04 motion/QC | Primary PNG retained; extra per-figure PDFs configurable; HTML links only existing optional files | Figures, data/QC tables, captions and warnings |
| 05 caches/native/PCA/SRM/ProMises | DEFLATE NPZ at the same names, every existing member retained; atomic replacement protects old hard-link aliases | Exact member bytes/dtypes/order/shapes, map application, metadata arrays, shared baseline links and provenance gates |
| 06 validation/test gate | No storage-interface or scoring changes | Required gzip predictions/ISC, candidate sets, participant metrics and coverage |
| 07 reports/fractions | Primary referenced figures and the combined PDF bundle retained; optional duplicate PDF/SVG exports | All plots, fraction metrics, paired intervals and report contents |
| Movie variety | Same archive writer; primary SVG retained, extra PNG optional; completed-selection reuse now checks retained artifacts/configuration instead of only a flag | Scientific plan/selection seeds, CV/evaluation and existing explicitly configured prune policy |
| Mapping stability / legacy clip, personal and OOF OOD | Same HTML content/PNG bytes, linked local content-addressed assets by default | All scientific code, numerical tables, statuses and metadata; embedded mode remains supported |
| Consolidated OOD | Already uses linked SVGs and compact tables; unchanged | Five-figure report, report-only mode, optional audit, all numeric results |
| Exploratory notebook | Audited only | Existing code, displayed results and input paths left intact |

`config/storage.json` controls operations separately from scientific settings:
lossless NPZ compression, linked/embedded legacy report images, and additional
figure export formats. `config/storage_compatibility.json` requests embedded
reports, former extra export formats and uncompressed standard NPZ. The old
pipeline used a mixture of stored/compressed NPZ, so compatibility means reader
and numerical compatibility, not identical ZIP-container bytes. No new readers
or data-format migration are required.

The new `src/vtclip/_storage.py` handles atomic writes and report packaging.
`src/vtclip/storage_audit.py` and `scripts/storage.py` provide the read-only audit
and cleanup dry run. Writer calls were changed at existing write sites; no
numerical algorithms were rewritten. Earlier AST fingerprints remain historical
packaging records: writer-containing function ASTs change because serialization
calls changed, whereas scientific implementation and settings are preserved.

## Measurements (not cohort savings forecasts)

| Small synthetic fixture | Before | After | Difference | Exact NPY members |
|---|---:|---:|---:|---|
| Dense float64 maps | 526,814 B | 504,925 B | 21,889 B (4.2%) | yes |
| NaN-heavy response versus uncompressed container | 134,654 B | 51,408 B | 83,246 B (61.8%) | yes |
| HTML with two identical PNGs, including linked asset bytes | 154,710 B | 58,200 B | 96,510 B | same PNG bytes |

These ratios are fixture measurements only. Dense maps compress much less than
sparse/NaN-heavy arrays. Existing denoised movies/nuisance NPZs were already
compressed, so that fixture is not evidence of additional cohort savings there.
No cohort archive was reserialized to benchmark compression.

A scan of existing legacy HTML found 5,721,054 base64 URI bytes versus 4,290,452
unique decoded PNG bytes per report folder. Linking them has a calculated upper
saving of 1,430,602 bytes before short-link overhead; historical HTML was not
changed. Optional extra figure files currently occupy 8,553,075 bytes across
31 files; this measures future avoided exports at comparable report sizes,
not reclaimed storage. Actual space reclaimed from existing results: **zero**.

## Regression validation

- Standard NPZ member bytes compared exactly, including NaN payloads, signed
  zero, infinity, endian, Fortran order, feature/participant/clip indexing.
- Small GPA/HA/HA_rigid/PCA fits and existing map application compared bitwise
  across original and optimized writers; SRM/ProMises map loading verified.
- Existing nuisance, retrieval/candidate, movie-variety, mapping-stability and
  OOD/OOF/consolidated synthetic suites exercised unchanged calculations.
- Failed/partial writes, missing members, existing hard-link aliases, creation
  and replacement permissions, changed operational settings, report-asset reuse
  and invalidation, orphan dry runs and completed-selection provenance checked.
- Existing historical artifacts checked by path, size, device/inode, link count
  and nanosecond mtime: **5,967 files, zero changes**. No response arrays were
  read to perform this preservation check.

Final lightweight regression results: **75 tests passed** — 32 pipeline/storage,
29 OOD/OOF/consolidation, 14 mapping-stability. The storage subset has 9 tests.
CLI help and the read-only cleanup dry run were also exercised. No full imaging
pipeline or real-data experiment was executed.

## Remaining risks and deferred opportunities

Compression adds CPU/decompression time and sibling staging requires transient
space. It can provide small savings or even overhead on high-entropy data; use
the storage compatibility/custom policy when speed is more important. Atomic
writes protect individual artifacts, not an entire multi-file stage transaction.
ZIP-directory checks reject missing/truncated containers and members, while
normal NumPy reads still enforce payload CRCs; header checks are not an exhaustive
cryptographic verification of multi-GB files.

Do not deduplicate fraction-specific normalized evaluation caches blindly:
different calibration means/SDs produce different values. Lazy normalization,
HA P/Q member aliases, automatic selection-cache pruning, rounded/downcast data,
CSV-path migration, or in-place historical recompression require a separate
compatibility/provenance plan and were not implemented.

The existing `config/movie_variety.json` has
`prune_completed_selection=true`. It can remove newly completed selection maps
under that explicitly chosen historical retention policy. This task neither
runs it nor enables additional pruning. Set it to false before executing an
experiment if you require frozen selection models for future evaluation.
Already-pruned maps are not restored or presumed disposable.

## Commands

From the project directory, audit or inspect cleanup suggestions (both read-only):

```bash
vt_clip_pipeline/.venv/bin/python -B vt_clip_pipeline/scripts/storage.py audit
vt_clip_pipeline/.venv/bin/python -B vt_clip_pipeline/scripts/storage.py cleanup
```

Add `--json` for a machine-readable inventory/candidate list. Cleanup has no
delete/apply mode. It suggests only OS metadata, non-environment bytecode, old
managed staging files, and managed images unreferenced by local HTML; scientific
artifacts and historical reports remain protected. Verify staging files are not
owned by a running process before any manual removal. Clone/snapshot sharing
means the displayed allocation-release upper bound is not guaranteed free space.

Run the optimized pipeline yourself using a new run name and the existing input
configuration (the same scientific defaults):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
vt_clip_pipeline/.venv/bin/python -B vt_clip_pipeline/scripts/pipeline.py \
  run-all --run storage_optimized --fraction all
```

An individual stage remains independently runnable. To request former extra
report formats/embedded images and standard uncompressed NPZ:

```bash
vt_clip_pipeline/.venv/bin/python -B vt_clip_pipeline/scripts/07_report.py \
  --run storage_optimized --fraction all \
  --storage-config config/storage_compatibility.json
```

The storage-config flag is bundle-relative; absolute paths work. For independent
movie-variety or analysis entry points, `VTCLIP_STORAGE_CONFIG` can point to an
absolute policy path; SRM subprocesses inherit it. Report folders with linked
assets must be copied together with their `report_assets/` or `figures/` folder.
Old embedded reports and stored NPZs continue to load unchanged.
