"""Verified anatomical VT-mask interface; no inferred ROI or on-the-fly mapping.

One column per represented surface vertex, canonically ordered left then right,
then surface vertex ID. Grayordinate offsets are resolved independently per image.
"""
import sys
from pathlib import Path
import hashlib
import json
import nibabel as nib
import numpy as np
import pandas as pd
from ._cortical_geometry import HEMIS

SPEC_KEYS = {"kind", "mask", "reference_cifti"}
OPTIONAL_SPEC_KEYS = {"provenance", "mask_sha256", "provenance_sha256"}


class PendingVTReview(ValueError):
    """The resource exists, but independent approval has not been recorded."""


def identity_hash(features):
    keys = [[str(s), int(v)] for s, v in zip(features.structure, features.vertex)]
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def validate_spec(spec):
    keys = set(spec)
    if not SPEC_KEYS <= keys or keys - SPEC_KEYS - OPTIONAL_SPEC_KEYS or spec["kind"] != "vt_vertices":
        raise ValueError(
            "feature_extraction needs kind='vt_vertices', mask and reference_cifti "
            "(optional: provenance)"
        )
    for key in ["mask", "reference_cifti"]:
        if not isinstance(spec[key], str) or not spec[key]:
            raise ValueError("Missing VT resource path: " + key)


def load_mask(spec):
    """Read the binary fsLR32k VT mask. Returns (selected vertex keys, provenance record)."""
    validate_spec(spec)
    path = Path(spec["mask"])
    if not path.is_file():
        raise FileNotFoundError("Missing VT mask: " + str(path))
    record = {}
    if spec.get("provenance") and Path(spec["provenance"]).is_file():
        record = json.loads(Path(spec["provenance"]).read_text())
    image = nib.load(path)
    if (
        not isinstance(image, nib.Cifti2Image)
        or len(image.shape) != 2
        or image.shape[0] != 1
    ):
        raise ValueError("VT mask must be one binary CIFTI map, already in fsLR32k")
    axis = image.header.get_axis(1)
    if not isinstance(
        axis, nib.cifti2.BrainModelAxis
    ) or axis.nvertices != dict.fromkeys(HEMIS, 32492):
        raise ValueError("VT mask must identify both fsLR32k cortical surface meshes")
    if not np.isin(axis.name, HEMIS).all() or (axis.vertex < 0).any():
        raise ValueError(
            "VT mask cannot contain subcortex or invalid surface vertex IDs"
        )
    keys = list(zip(map(str, axis.name), map(int, axis.vertex)))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate VT mask hemisphere/vertex identities")
    values = np.asarray(image.dataobj)[0]
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError(
            "VT mask must contain binary anatomical membership; no implicit thresholding"
        )
    selected = {key for key, keep in zip(keys, values) if keep == 1}
    if any((not any((s == hemi for s, _ in selected)) for hemi in HEMIS)):
        raise ValueError("VT mask must contain a nonempty ROI in each hemisphere")
    return (selected, record)


def _represented(image, selected):
    if len(image.shape) != 2:
        raise ValueError("Expected time by grayordinate CIFTI responses")
    axis = image.header.get_axis(1)
    if not isinstance(
        axis, nib.cifti2.BrainModelAxis
    ) or axis.nvertices != dict.fromkeys(HEMIS, 32492):
        raise ValueError("Response cortical meshes do not match fsLR32k VT target")
    lookup = {}
    for offset, (structure, vertex) in enumerate(zip(axis.name, axis.vertex)):
        if structure not in HEMIS:
            continue
        key = (str(structure), int(vertex))
        if key in lookup:
            raise ValueError("Duplicate response hemisphere/vertex identities")
        lookup[key] = offset
    keys = sorted(selected & set(lookup), key=lambda key: (HEMIS.index(key[0]), key[1]))
    if any((not any((s == hemi for s, _ in keys)) for hemi in HEMIS)):
        raise ValueError("No represented VT vertices in one hemisphere")
    return pd.DataFrame(
        {
            "feature_id": [
                ("L" if s == HEMIS[0] else "R") + f":vertex-{v}" for s, v in keys
            ],
            "structure": [s for s, v in keys],
            "vertex": [v for s, v in keys],
            "grayordinate_index": [lookup[key] for key in keys],
        }
    )


def feature_table(image, spec):
    selected, record = load_mask(spec)
    reference_path = Path(spec["reference_cifti"])
    if not reference_path.is_file():
        raise FileNotFoundError(
            "Missing frozen VT correspondence reference CIFTI: " + str(reference_path)
        )
    reference = _represented(nib.load(reference_path), selected)
    features = _represented(image, selected)
    if features.feature_id.tolist() != reference.feature_id.tolist():
        raise ValueError(
            "Participant VT vertex correspondence differs from the frozen reference; no silent intersection/drop"
        )
    return features


def extract_vertices(image, spec, chunk_frames):
    features = feature_table(image, spec)
    indices = features.grayordinate_index.to_numpy(dtype=int)
    raw = np.empty((image.shape[0], len(features)), dtype=np.float64)
    for start in range(0, len(raw), chunk_frames):
        stop = min(start + chunk_frames, len(raw))
        block = np.asarray(image.dataobj[start:stop, :])[:, indices]
        if not np.isfinite(block).all():
            raise ValueError(
                "Nonfinite VT responses; no silent imputation or vertex dropping"
            )
        raw[start:stop] = block
    members = {
        key: features[key].to_numpy(dtype=str if key == "structure" else np.int64)
        for key in ["grayordinate_index", "structure", "vertex"]
    }
    return (raw, features, members)


def contract(spec):
    selected, record = load_mask(spec)
    features = feature_table(nib.load(spec["reference_cifti"]), spec)
    return {
        "kind": "vt_vertices",
        "feature_unit": "surface_vertex",
        "space": "fsLR",
        "density": "32k",
        "ordering": "left then right; ascending surface vertex ID within hemisphere",
        "mask": spec["mask"],
        "identity_sha256": identity_hash(features),
        "n_features": len(features),
        "represented_by_hemisphere": {
            h: int(features.structure.eq(h).sum()) for h in HEMIS
        },
        "mask_vertices_by_hemisphere": {
            h: sum((s == h for s, _ in selected)) for h in HEMIS
        },
        "unrepresented_mask_vertices": len(selected) - len(features),
        "reference_cifti": spec["reference_cifti"],
        "coverage_policy": "All mask vertices represented in the frozen reference, including constants. Every participant must match this exact set; grayordinate offsets are independently joined.",
    }
