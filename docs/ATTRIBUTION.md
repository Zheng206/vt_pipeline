# Source and upstream attribution

> **GitHub staging notice:** This document records provenance for the original full project bundle. Resource payloads are intentionally absent from this staging copy, and this attribution record does not grant redistribution rights. See [../resources/README.md](../resources/README.md) and confirm each applicable license/data-use term before restoring files.

Project workflow code was transferred from the current Functional Alignment,
Spacetop Aim 1 project. `resources/source_inventory.json` records the original
source filenames, hashes and byte-identical resource copies. Paths in that
inventory are provenance labels, never import or file-resolution targets. No
blanket license has been invented for project-owned code.

- **Reviewed ROI**: DK-defined anatomical VT adaptation (bilateral fusiform and
  inferior temporal), based on Blauch et al. (2025), Imaging Neuroscience,
  DOI 10.1162/imag_a_00488, section 2.1.5. It is not an exact published Haxby mask.
  Reviewed mask, independent approval, build manifest, mapping artifacts, source
  labels and HCP registration spheres are copied byte-for-byte under
  `resources/vt_dk_fsLR32k_v1/`.
- **FreeSurfer 7.3.2**: fsaverage source annotations/surfaces and their original
  provenance are retained. The locally available FreeSurfer Software License
  Agreement is in `resources/licenses/FreeSurfer-SLA.txt`. No FreeSurfer user
  registration key or credentials are included.
- **HCPpipelines**: pinned commit
  `f4f1726948447e831eef47af2f84911e0800ab6a`; attribution and source URLs remain
  in the original readme and resource receipts. A separate HCP license file was
  not found among the local frozen resources; no license text was fabricated
  or fetched.
- **PyMVPA**: numerical HA/Procrustes port, commit
  `f699189b5b7e7a1bcaaf6f0a19aa077d8879b422`. MIT `COPYING` is preserved in
  `resources/licenses/PyMVPA-COPYING`. Mapper containers use local NumPy arrays.
- **ProMisesModel**, Angela Andreella and contributors:
  `angeella/ProMisesModel`, commit
  `1ffbb8ce2c09338f5f1ca26ea59f6f9b2523441f`. Original source and source receipts
  are preserved under `resources/promises_reference_v1/`. The numerical adapter
  executes/checks the original bodies with mapper/container/scheduling shims
  only when fitting is explicitly launched. No license file exists in the
  locally pinned source snapshot; redistribution terms have not been inferred.
- **BrainIAK 0.12**: official `brainiak.funcalign.srm.SRM`, Apache license text
  retained as `resources/licenses/BrainIAK-LICENSE`. BrainIAK itself is an
  environment dependency, not a reimplementation bundled into this folder.
- **Spacetop inputs**: original fMRIPrep ds007070 derivatives and ds005256 movie
  events remain external. The fixed spatial prior uses existing ds007070
  sub-0015 ses-01 fsLR32k midthickness surfaces, copied as ordinary files under
  `resources/spatial_prior/`; this participant is outside the frozen cohort.
  Original hashes, topology pins and dataset attribution remain in the configs.

The signed reviewed ROI records intentionally retain historical command strings
and source-installation locations. These strings are historical provenance, not
runtime machine paths; changing them would invalidate the preserved review
hash chain. Every artifact actually opened by the standalone pipeline resolves
inside this folder or through explicitly configured external data roots.

No resources are regenerated, inferred or silently downloaded. Missing or
changed pinned artifacts fail before participant processing.
