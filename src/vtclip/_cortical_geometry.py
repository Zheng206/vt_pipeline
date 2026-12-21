"""Verified atlas joins and hemisphere-specific physical neighborhoods."""
import numpy as np

HEMIS = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")


def atlas_vertex_join(
    structures, vertices, atlas_structures, atlas_vertices, atlas_values, label_names
):
    keys = list(zip(map(str, atlas_structures), map(int, atlas_vertices)))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate atlas structure/vertex keys")
    lookup = dict(zip(keys, map(int, atlas_values)))
    selected = list(zip(map(str, structures), map(int, vertices)))
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate response vertex keys")
    if any((s not in HEMIS or v < 0 for s, v in selected)):
        raise ValueError("Subcortex/invalid vertices cannot enter surface mapping")
    missing = [key for key in selected if key not in lookup]
    if missing:
        raise ValueError(f"Atlas lacks {len(missing)} cortical response vertices")
    out = np.array([lookup[key] for key in selected], dtype=np.int32)
    for label in np.unique(out):
        if label == 0:
            continue
        name = label_names[int(label)]
        prefix = (
            "L_" if name.startswith("L_") else "R_" if name.startswith("R_") else None
        )
        if prefix is None:
            raise ValueError("Unidentified atlas hemisphere: " + name)
        expected = HEMIS[0] if prefix == "L_" else HEMIS[1]
        if set(np.asarray(structures)[out == label]) != {expected}:
            raise ValueError("Atlas hemisphere mismatch")
    return out
