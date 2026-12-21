# External resource files

Resource payloads are intentionally absent from this code-only staging copy. Do not copy or publish them until redistribution and participant-data permissions are confirmed.

The exact pipeline configuration currently expects these paths under `resources/`:

- `vt_dk_fsLR32k_v1/build/vt_dk_anatomical.dscalar.nii` and its reviewed provenance/build artifacts.
- `spatial_prior/L.midthickness.surf.gii` and `spatial_prior/R.midthickness.surf.gii` (subject-derived surfaces).
- `promises_reference_v1/` (pinned upstream ProMises source; the existing attribution record notes that its snapshot has no license file).
- `licenses/`, plus any additional runtime artifacts documented by `docs/ATTRIBUTION.md` and `config/`.

The code does not download, synthesize, or substitute these inputs. Exact reproduction remains blocked until the authorized resource set is supplied and its provenance and hashes are checked against the source project's `resources/source_inventory.json`.
