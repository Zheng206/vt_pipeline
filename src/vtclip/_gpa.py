"""Reference-only GPA numerical implementation, copied from the current project."""
import numpy as np
from ._movie_alignment_base import orthogonal_fit


def fit_gpa(ref_data, iterations=6):
    """Generalized Procrustes template, initialized in anatomical CIFTI coordinates."""
    ids = list(ref_data)
    template = np.mean(np.stack([ref_data[s] for s in ids]), axis=0)
    for iteration in range(iterations):
        maps = {s: orthogonal_fit(ref_data[s], template) for s in ids}
        nxt = np.mean(np.stack([ref_data[s] @ maps[s] for s in ids]), axis=0)
        change = float(
            np.linalg.norm(nxt - template) / max(np.linalg.norm(template), 1e-10)
        )
        print(
            f"GPA iteration {iteration + 1}: relative template change={change:.5g}",
            flush=True,
        )
        template = nxt
    maps = {s: orthogonal_fit(ref_data[s], template) for s in ids}
    return (template, maps)
