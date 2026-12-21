"""Orthogonal fit and Frobenius score helpers retained from the original pilot."""
import numpy as np

RUNS = ("01", "02", "03", "04")
TRAIN_RUNS = RUNS[:2]
TEST_RUNS = RUNS[2:]


def orthogonal_fit(x, y):
    cross = x.T @ y
    scale = float(np.max(np.abs(cross)))
    if scale > 0:
        cross = cross / scale
    try:
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        result = u @ vt
        gram = result.T @ result if result.shape[0] >= result.shape[1] else result @ result.T
        error = float(np.linalg.norm(gram - np.eye(len(gram))))
        if error > 1e-8:
            raise np.linalg.LinAlgError("poor orthogonality")
    except np.linalg.LinAlgError:
        from scipy.linalg import svd

        u, _, vt = svd(cross, full_matrices=False, lapack_driver="gesvd")
        result = u @ vt
        gram = result.T @ result if result.shape[0] >= result.shape[1] else result @ result.T
        error = float(np.linalg.norm(gram - np.eye(len(gram))))
        if error > 1e-8:
            raise ValueError("Fallback SVD orthogonality failed")
        print("[GPA numerical fallback] scipy gesvd", flush=True)
    return result


def score(x, y):
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.sum(x * y) / den) if den > 0 else np.nan
