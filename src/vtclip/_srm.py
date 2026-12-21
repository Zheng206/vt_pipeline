"""Actual BrainIAK SRM worker: accepts a training-only NPZ, never test data."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import time
import numpy as np
from ._storage import save_npz
from threadpoolctl import threadpool_limits


def fit_reference(arrays, refs, k, iterations, seed, *, diagnostics=None,
                  checkpoint_iterations=(), iteration_callback=None):
    """Official SRM, with optional full-precision likelihood observations only.

    BrainIAK runs a fixed iteration count; it has no native convergence flag.
    Its likelihood hook observes E-step (iteration-start) parameters. Enabling
    that hook does not change initialization, EM updates or the returned model.
    """
    import logging
    from mpi4py import MPI
    from brainiak.funcalign import srm

    model = srm.SRM(n_iter=iterations, features=k, rand_seed=seed, comm=MPI.COMM_SELF)
    checkpoints = set(checkpoint_iterations)
    if checkpoints and (iteration_callback is None or any(type(n) is not int or not 1 <= n <= iterations for n in checkpoints)):
        raise ValueError("Valid checkpoint iterations and callback required")
    if diagnostics is None and not checkpoints:
        model.fit([arrays[s] for s in refs])
        return model
    if diagnostics is None: diagnostics = []
    original = model._likelihood
    started = time.perf_counter()
    callback_seconds = 0.
    def observe(*args, **kwargs):
        nonlocal callback_seconds
        value = float(original(*args, **kwargs))
        previous = diagnostics[-1]["log_likelihood"] if diagnostics else None
        diagnostics.append({"iteration": len(diagnostics) + 1, "log_likelihood": value,
            "relative_likelihood_change": None if previous is None else
                (value - previous) / max(abs(previous), 1.),
            "elapsed_seconds": time.perf_counter() - started - callback_seconds})
        if len(diagnostics) in checkpoints:
            # The official hook is called after this iteration's M-step, before
            # SRM.fit assigns its return values to model attributes. Observe those
            # local outputs without replacing or advancing the library's loop.
            frame = inspect.currentframe().f_back
            try:
                if frame.f_code is not srm.SRM._srm.__code__:
                    raise ValueError("Unsupported BrainIAK checkpoint hook caller")
                state = frame.f_locals
                snapshot = srm.SRM(n_iter=len(diagnostics), features=k, rand_seed=seed, comm=MPI.COMM_SELF)
                snapshot.w_ = [w.copy() for w in state["w"]]
                snapshot.s_ = state["shared_response"].copy()
                snapshot.sigma_s_ = state["sigma_s"].copy()
                snapshot.mu_ = [mu.copy() for mu in state["mu"]]
                snapshot.rho2_ = state["rho2"].copy()
            finally:
                del frame
            checkpoint_started = time.perf_counter()
            try:
                iteration_callback(len(diagnostics), snapshot)
            finally:
                callback_seconds += time.perf_counter() - checkpoint_started
        return value
    model._likelihood = observe
    logger = srm.logger
    level, propagate = logger.level, logger.propagate
    handler = logging.NullHandler()
    try:
        logger.addHandler(handler)
        logger.propagate = False
        logger.setLevel(logging.INFO)
        model.fit([arrays[s] for s in refs])
    finally:
        logger.setLevel(level)
        logger.propagate = propagate
        logger.removeHandler(handler)
        del model._likelihood
    if checkpoints: model._diagnostic_callback_seconds = callback_seconds
    return model


def fit_models(training_file, output, dimensions=(10, 20, 40, 80, 120), iterations=10, seed=42):
    import brainiak
    import shutil
    from mpi4py import MPI
    from brainiak.funcalign.srm import SRM

    if output.exists():
        shutil.rmtree(output)
    with np.load(training_file, allow_pickle=False) as f:
        if str(f["cache_role"]) != "training_runs_01_02_only":
            raise ValueError("Fitting worker accepts training-only caches")
        refs = f["reference_ids"].tolist()
        evaluation = f["evaluation_ids"].tolist()
        if set(refs) & set(evaluation) or len(refs + evaluation) != len(
            set(refs + evaluation)
        ):
            raise ValueError("Participant roles/order are invalid")
        arrays = {s: f["X_" + s].astype(np.float64).T for s in refs + evaluation}
        feature_metadata = {}
        feature_identity = None
        hemisphere = None
        if "hemisphere" in f:
            hemisphere = str(f["hemisphere"])
            feature_metadata = {
                key: f[key].copy() for key in ["feature_id", "structure", "vertex"]
            }
            if set(feature_metadata["structure"]) != {hemisphere} or any(
                (
                    len(v) != next(iter(arrays.values())).shape[0]
                    for v in feature_metadata.values()
                )
            ):
                raise ValueError(
                    "SRM cache mixes hemispheres or has mismatched vertex metadata"
                )
            keys = [
                [str(s), int(v)]
                for s, v in zip(
                    feature_metadata["structure"], feature_metadata["vertex"]
                )
            ]
            if len(keys) != len(set(map(tuple, keys))):
                raise ValueError("Duplicate SRM vertex identities")
            feature_identity = hashlib.sha256(
                json.dumps(keys, separators=(",", ":")).encode()
            ).hexdigest()
    if len({x.shape for x in arrays.values()}) != 1:
        raise ValueError("Training samples/features disagree")
    output.mkdir(parents=True)
    records = []
    cache_manifest = training_file.parent / "manifest.json"
    cache_built_at = (
        json.loads(cache_manifest.read_text()).get("built_at")
        if cache_manifest.is_file()
        else None
    )
    for k in dimensions:
        start = time.perf_counter()
        model = fit_reference(arrays, refs, k, iterations, seed)
        shared = model.s_.copy()
        maps = dict(zip(refs, model.w_))
        maps.update({s: model.transform_subject(arrays[s]) for s in evaluation})
        np.testing.assert_array_equal(shared, model.s_)
        err = max((float(np.linalg.norm(w.T @ w - np.eye(k))) for w in maps.values()))
        if err > 1e-08:
            raise AssertionError("SRM mapping is not column-orthonormal")
        save_npz(
            output / f"K{k}.npz",
            **{"W_" + s: w for s, w in maps.items()},
            **feature_metadata,
            shared_response=model.s_,
            shared_covariance=model.sigma_s_,
            reference_mu=np.stack(model.mu_),
            reference_rho2=model.rho2_,
            reference_ids=np.array(refs),
            evaluation_ids=np.array(evaluation),
        )
        rec = {
            "method": f"SRM_K{k}",
            "K": k,
            "features_input": next(iter(arrays.values())).shape[0],
            "training_samples": next(iter(arrays.values())).shape[1],
            "fit_seconds": time.perf_counter() - start,
            "maximum_column_orthogonality_error": err,
        }
        records.append(rec)
        print(json.dumps(rec), flush=True)
    src = Path(inspect.getfile(SRM))
    manifest = {
        "brainiak_version": brainiak.__version__,
        "MPI": MPI.Get_library_version(),
        "hemisphere": hemisphere,
        "feature_identity_sha256": feature_identity,
        "mpi_size": MPI.COMM_SELF.Get_size(),
        "n_iter": iterations,
        "seed": seed,
        "dimensions": list(dimensions),
        "training_cache": str(training_file),
        "cache_built_at": cache_built_at,
        "source_file": str(src),
        "reference_ids": refs,
        "evaluation_ids": evaluation,
        "models": records,
        "application": "features x time -> W.T @ X; official transform does not subtract mu",
        "evaluation_map_api": "SRM.transform_subject(training_response)",
        "test_data_seen_during_fit": False,
        "K_selection": "all prespecified K reported",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
