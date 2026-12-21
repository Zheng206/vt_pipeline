# Storage audit — phase 1, before storage changes

Inventory: 2026-11-21. Read-only stat scan of `vt_clip_pipeline/`; ZIP central directories inspected without loading imaging responses. External input data and symlink targets are excluded. Environments are included in totals but are not cleanup targets. No historical results were rewritten.

- Logical file sizes: 79,217,933,745 bytes (73.777 GiB).
- Unique-inode file sizes: 51,615,625,749 bytes (48.071 GiB).
- Allocated file blocks, unique inodes: 51,701,583,872 bytes (48.151 GiB).
- 78 hard-link groups already save 27,602,307,996 bytes (25.707 GiB) compared with independent copies.
Allocation excludes directory blocks; APFS clone/snapshot sharing is not measurable from inode/stat information. These are not claims about immediately reclaimable free space.

## Stage sizes

| Stage | Logical bytes | Unique-inode bytes | Files |
|---|---:|---:|---:|
| `outputs/run_01/promises` | 33,311,714,998 | 5,709,407,002 | 217 |
| `outputs/run_01/base` | 27,602,568,471 | 27,602,568,471 | 90 |
| `outputs/run_01/cache` | 6,169,563,305 | 6,169,563,305 | 52 |
| `outputs/run_01/nuisance` | 5,594,719,503 | 5,594,719,503 | 4522 |
| `outputs/run_01/movie_variety` | 5,559,400,480 | 5,559,400,480 | 937 |
| `.venv-srm` | 498,012,320 | 498,012,320 | 17606 |
| `.venv` | 362,828,211 | 362,828,211 | 13602 |
| `resources` | 52,581,506 | 52,581,506 | 55 |
| `outputs/run_01/report` | 33,166,950 | 33,166,950 | 149 |
| `analyses/ood_detection` | 15,746,565 | 15,746,565 | 57 |
| `outputs/run_01/qc` | 8,894,481 | 8,894,481 | 15 |
| `exploratory_qc_gain` | 4,671,484 | 4,671,484 | 1 |
| `analyses/aim2_mapping_stability` | 1,148,283 | 1,148,283 | 13 |
| `outputs/run_01/preflight` | 624,456 | 624,456 | 4 |
| `outputs/run_01/config` | 8,243 | 8,243 | 3 |

Shared inode bytes are attributed to the first sorted path (base before ProMises). The ProMises directory logically includes baseline links; its apparent 33 GB is not 33 GB of additional allocations.

## File types

| Type | Logical bytes | Unique-inode bytes |
|---|---:|---:|
| `.npz` | 75,256,992,059 | 47,654,684,063 |
| `.csv.gz` | 1,410,214,565 | 1,410,214,565 |
| `.csv` | 1,291,803,460 | 1,291,803,460 |
| `.pyc` | 220,306,869 | 220,306,869 |
| `.py` | 208,889,546 | 208,889,546 |
| `.so` | 201,086,608 | 201,086,608 |
| `.png` | 175,723,683 | 175,723,683 |
| `.npy` | 161,862,226 | 161,862,226 |
| `.dylib` | 101,437,792 | 101,437,792 |
| `.gii` | 15,772,938 | 15,772,938 |
| `.ttf` | 14,678,412 | 14,678,412 |
| `.json` | 13,819,873 | 13,819,873 |

## Largest files

| File | Logical bytes |
|---|---:|
| `outputs/run_01/base/models/fraction-1/R/denoised/HA.npz` | 1,818,497,132 |
| `outputs/run_01/base/models/fraction-1/R/denoised/HA_rigid.npz` | 1,818,497,132 |
| `outputs/run_01/base/models/fraction-0.5/R/denoised/HA.npz` | 1,810,282,604 |
| `outputs/run_01/base/models/fraction-0.5/R/denoised/HA_rigid.npz` | 1,810,282,604 |
| `outputs/run_01/base/models/fraction-0.25/R/denoised/HA.npz` | 1,804,992,620 |
| `outputs/run_01/base/models/fraction-0.25/R/denoised/HA_rigid.npz` | 1,804,992,620 |
| `outputs/run_01/base/models/fraction-1/L/denoised/HA.npz` | 1,756,468,612 |
| `outputs/run_01/base/models/fraction-1/L/denoised/HA_rigid.npz` | 1,756,468,612 |
| `outputs/run_01/base/models/fraction-0.5/L/denoised/HA.npz` | 1,748,396,188 |
| `outputs/run_01/base/models/fraction-0.5/L/denoised/HA_rigid.npz` | 1,748,396,188 |

## Dependency and retention contract

| Stage | Reads | Required persistent / reusable outputs | Optional or regenerable outputs |
|---|---|---|---|
| 01 inventory/preflight | External BIDS paths, frozen cohort/splits/config, resources | A: request/config copies, inventory, environment and input provenance; no final-test responses | C: presentation-only logs; retain warnings |
| 02 extraction/nuisance | External CIFTI/confounds/events, anatomical VT resource | A: feature identities, memberships, clip models/designs, QC, run/interval frames/masks/timestamps, manifest. B: run_cleaned and fraction cleaned NPZ | C: QC PNGs regenerable with existing source data; no QC tables removed |
| 03 verification | All nuisance exports/models plus original inputs | A: verification/completion receipts, failures. Every listed nuisance file remains required | No change: verification reconstructs and checks exact exports |
| 04 motion/QC | Raw inputs, denoised exports, models, masks | A: selected examples, motion/variance/association CSVs and QC warnings | C: PNG/PDF duplicate export formats; keep primary PNG and make PDF optional |
| 05 prepare | Validated nuisance fraction exports, cohort, feature contract, segments | B: per-fraction L/R training/movies/normalization and masks. A: cache manifests/identities | Evaluation caches differ across calibration normalization; do not assume identical arrays |
| 05 GPA/HA/HA_rigid/PCA/SRM/ProMises | Training-only caches, original hyperparameters/prior | A: every fitted map/template/PCA component, SRM moments and role IDs, folds, selected strengths, orthogonality/convergence, model manifests | Model NPZ serialization can be losslessly compressed with all members retained |
| 06 validation/test gate | Frozen maps and movie caches; permitted split only | A: participant metrics, BSC query correctness/candidates, ISC clips/features, coverage, summaries, manifests. B: shared input cache | Large prediction/ISC gzip CSVs are REQUIRED by OOD and pooled audits; never remove because summaries exist |
| 07 reports/fractions | Compact stage-06 tables and fit metadata | A: compact tables, methodology/provenance, warnings. C: linked figures/HTML/PDF | Duplicate export formats optional; source scores unchanged |
| Movie variety | Shared nuisance outputs, fixed plan/selections, original stages 05–06 | A: plan, sampled indices, selections/seeds/QC, per-selection results/models if future evaluation is needed. B: per-selection training/cache | Existing prune_completed_selection=true is an explicitly configured destructive retention policy, NOT a new optimization; see risks below |
| Mapping stability | Frozen reference maps and calibration-only fit/check blocks | A: U scores, associations, provenance and status. No bootstrap matrices are saved | C: inline report PNG serialization can become linked assets |
| Exploratory QC notebook | Existing validation performance and nuisance QC only | A: notebook code/config and exact source paths. C: saved notebook display outputs | Do not clear or execute the existing notebook automatically |
| Clip/personal OOD | Cached responses, frozen maps, source metrics and QC, existing U | A: score/association CSVs, QC/status, metadata. B: common upstream cache | C: historical inline-image report encoding; no estimator/FA changes |
| OOF OOD | Same upstream data; fold-only normalization/PCA/covariance, optional SRM | A: OOF unit scores, calibration support, associations, folds/seeds/provenance | No OOF matrices or bootstrap arrays are persisted; leave fold definitions unchanged |
| Consolidated OOD | Same upstream data, or saved compact tables in report-only mode | A: compact typed observations/associations, metadata. C: five linked SVG figures and optional audit | Already storage-efficient; retain this single-report entry point and historical outputs |

A = essential persistent, B = reusable and often expensive/downstream-required, C = optional presentation/debugging, not automatically disposable. Unknown outputs default to retain.

## Prioritized plan and risks

1. **Implement lossless DEFLATE NPZ writes at existing paths**, including native/SRM/ProMises, training caches, and already-compressed nuisance archives. Preserve every key, dtype, shape, order and value. Use sibling staging + atomic replacement so failed writes cannot publish partial archives or mutate a shared hard-link alias. Old `np.load(..., allow_pickle=False)` readers need no migration. Cost: extra compression/decompression CPU and transient staging space. Compression does not remove duplicate P/Q members within HA archives.
2. **Implement optional figure formats and linked legacy-report PNGs.** Keep primary HTML images and all numerical/QC content. Content-keyed assets live beside each report and are reused only when bytes match; orphan suggestions are dry-run only. Retain a compatibility policy for embedded images and all old formats.
3. **Retain existing cache/model provenance gates.** Do not introduce automatic fit skipping based only on filenames. Harden movie-variety completion reuse to reject missing/partial retained outputs, while respecting explicitly pruned selections. No automatic data/model pruning or historical migration.
4. **Implement read-only audit/cleanup commands** with inode-aware sizes. Only managed orphan assets/staging, OS metadata and regenerable bytecode may be suggested. Models, denoised caches, masks, CSV metrics, QC, configurations and historical reports remain protected.
5. **Defer interface-changing proposals:** raw residual references/lazy normalization across fractions, NPZ member aliases for repeated HA P/Q, shared movie-variety caches, lower precision, rounded CSVs, and deleting nuisance interval exports. These affect array rounding, standalone readers, provenance, or future evaluation and require an explicit migration/scientific validation project.

## Savings: measured, calculated and unmeasured

| Opportunity | Evidence | Savings claim |
|---|---|---|
| Baseline hard links | 78 existing inode groups | Already avoid 27,602,307,996 logical duplicate bytes; not additional future savings |
| Uncompressed model/training NPZ | ZIP-directory measurements below | Eligible payload bytes, NOT guaranteed compression savings. Dense random float maps can compress poorly; no cohort-scale compression benchmark/run was performed |
| Linked PNGs in legacy HTML | 19 embedded PNGs; 5,721,054 URI bytes vs 4,290,452 decoded unique PNG bytes | Calculated upper estimate 1,430,602 bytes before short-link/manifest overhead; historical reports remain unchanged |
| Optional secondary export formats | Existing paired PNG/PDF or PNG/SVG writes | Future avoided file sizes depend on selected formats. No primary figure or PDF bundle is automatically removed |
| Cache/selection deletion | Reproducibility and standalone downstream risk | Not implemented or counted as safe savings |

| Stage (unique archives) | Uncompressed member bytes | Current compressed member bytes | ZIP_STORED members |
|---|---:|---:|---:|
| `outputs/run_01/base` | 27,601,773,972 | 27,601,773,972 | 4164 |
| `outputs/run_01/cache` | 7,514,916,660 | 6,165,327,916 | 672 |
| `outputs/run_01/movie_variety` | 4,207,155,888 | 4,207,155,888 | 5824 |
| `outputs/run_01/nuisance` | 7,939,684,150 | 4,290,002,575 | 0 |
| `outputs/run_01/promises` | 5,379,237,864 | 5,379,237,864 | 648 |

No historical allocations have been reclaimed. Small synthetic before/after serialization measurements will be recorded separately after implementation, without extrapolating their compression ratio to the cohort.

## Existing retention hazards

`config/movie_variety.json` currently enables `prune_completed_selection`. Existing code removes selection models and most cache members after completion. This is not evidence they are scientifically disposable: future FA evaluation needs those maps or a deterministic refit. This task does not run that policy or remove more files. Set that existing option to false before an experiment when frozen per-selection mappings must remain available. Historical pruned selections cannot be recovered by a storage migration.
Generic stage reruns currently reset their own output directories. That behavior is not invoked by this audit and will not be broadened. Use a new run name for future optimized runs. Do not recompress historical archives in place: source receipts check paths/mtime/bytes/hashes, and shared hard links must be preserved.

## Validation plan

Bitwise compare old/new NPZ members (including NaN payloads, signed zero, endian, booleans, Unicode/feature/participant IDs), model application and small native fits; old readers; atomic failure and hard-link safety; optional/embedded/linked report assets; stale/partial reuse; strict synthetic nuisance/FA/variety/OOD regression suites. Test only synthetic fixtures. Preserve and compare metadata/stat signatures of existing outputs after implementation.
