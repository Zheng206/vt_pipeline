"""Restricted NumPy port of PyMVPA's default three-stage hyperalignment.

Reference: PyMVPA f699189b5b7e7a1bcaaf6f0a19aa077d8879b422,
mvpa2/algorithms/hyperalignment.py and mappers/procrustean.py (MIT license;
COPYING retained in resources/licenses/PyMVPA-COPYING).
Only equal-dimensional, centered/scaled orthogonal mappings are supported.
All fits accept training responses only. Matrices are time x feature.
"""
from dataclasses import dataclass
import numpy as np


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd == 0, 1, sd)


@dataclass
class AffineMap:
    rotation: np.ndarray
    scale: float
    input_mean: np.ndarray
    output_mean: np.ndarray
    scaling: bool = True

    @property
    def projection(self):
        return self.rotation * (self.scale if self.scaling else 1.0)

    def apply(self, x):
        return (
            np.asarray(x, dtype=np.float64) - self.input_mean
        ) @ self.projection + self.output_mean


def procrustes(x, y, scaling=True):
    x, y = (np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if (
        x.shape != y.shape
        or x.ndim != 2
        or (not np.isfinite(x).all())
        or (not np.isfinite(y).all())
    ):
        raise ValueError("Need matching finite training time x feature responses")
    mx, my = (x.mean(axis=0), y.mean(axis=0))
    a, b = (x - mx, y - my)
    nx, ny = (np.linalg.norm(a), np.linalg.norm(b))
    if min(nx, ny) <= 1e-12:
        raise ValueError("Invariant training dataset")
    cross = (b / ny).T @ (a / nx)
    try:
        u, s, vh = np.linalg.svd(cross, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd

        u, s, vh = svd(cross, full_matrices=False, lapack_driver="gesvd")
        error = np.linalg.norm(u * s @ vh - cross) / max(np.linalg.norm(cross), 1e-30)
        if error > 1e-10:
            raise ValueError("Fallback SVD reconstruction failed")
        print("[HA numerical fallback] scipy gesvd", flush=True)
    return AffineMap(vh.T @ u.T, float(s.sum() * ny / nx), mx, my, scaling)


def fit_hyperalignment(training, reference_ids, scaling=True):
    """Ordered reference-only stages 1/2; final fresh stage-3 reference maps."""
    refs = list(reference_ids)
    if len(refs) < 2 or len(set(refs)) != len(refs):
        raise ValueError("Need at least two distinct ordered references")
    xs = [np.asarray(training[s], dtype=np.float64) for s in refs]
    if len({x.shape for x in xs}) != 1:
        raise ValueError("Reference dimensions/timepoints differ")
    common = zscore(xs[0])
    mapped = list(xs)
    for i in range(1, len(xs)):
        mapped[i] = zscore(procrustes(xs[i], common, scaling).apply(xs[i]))
        common = zscore((mapped[i] + common) / 2.0)
    common = np.mean(mapped, axis=0)
    for i, x in enumerate(xs):
        target = zscore((common * len(xs) - mapped[i]) / (len(xs) - 1))
        mapped[i] = zscore(procrustes(x, target, scaling).apply(x))
    common = zscore(np.mean(mapped, axis=0))
    maps = {s: procrustes(training[s], common, scaling) for s in refs}
    return (common, maps)


def fit_new_subjects(training, common, evaluation_ids, scaling=True):
    return {s: procrustes(training[s], common, scaling) for s in evaluation_ids}


def fit_anatomical_pca(training, reference_ids, k):
    """One common anatomical projection, with reference-training-only centering."""
    x = np.concatenate([training[s] for s in reference_ids]).astype(np.float64)
    mean = x.mean(axis=0)
    _, _, vh = np.linalg.svd(x - mean, full_matrices=False)
    if not 1 <= k <= vh.shape[0]:
        raise ValueError("Invalid PCA dimension")
    return (mean, vh[:k].T)
