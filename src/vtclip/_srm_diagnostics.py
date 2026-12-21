"""Calibration-only SRM diagnostic worker; imported in the BrainIAK environment."""
import json
from pathlib import Path
import time

import numpy as np

from ._srm import fit_reference
from ._storage import atomic_file, save_npz


def finite(value):
    if isinstance(value, dict): return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list): return [finite(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def convergence(trace, iterations, tolerance, patience, decrease_tolerance):
    """A prespecified diagnostic, not a native BrainIAK stopping condition."""
    values = np.array([r["log_likelihood"] for r in trace], dtype=float)
    if len(values) != iterations or not np.isfinite(values).all():
        return False, "incomplete_or_nonfinite_trace"
    changes = np.diff(values) / np.maximum(np.abs(values[:-1]), 1.)
    if np.any(changes < -decrease_tolerance):
        return False, "likelihood_decrease"
    if len(changes) < patience or not np.all(np.abs(changes[-patience:]) <= tolerance):
        return False, "iteration_limit_without_convergence"
    return True, "converged_by_prespecified_likelihood_diagnostic"


def model_arrays(model, refs, validation, arrays):
    shared = model.s_.copy()
    maps = dict(zip(refs, model.w_))
    maps.update({sid: model.transform_subject(arrays[sid]) for sid in validation})
    np.testing.assert_array_equal(shared, model.s_)
    return {**{"W_" + sid: w for sid, w in maps.items()},
        "shared_response": model.s_, "shared_covariance": model.sigma_s_,
        "reference_mu": np.stack(model.mu_), "reference_rho2": model.rho2_,
        "reference_ids": np.array(refs), "evaluation_ids": np.array(validation)}


def parameter_qc(model, fitted, refs, validation, arrays, k):
    if not all(np.isfinite(x).all() for key, x in fitted.items() if key not in {"reference_ids", "evaluation_ids"}):
        raise ValueError("Nonfinite SRM parameters")
    ortho = max(float(np.linalg.norm(fitted["W_" + sid].T @ fitted["W_" + sid] - np.eye(k))) for sid in refs + validation)
    if ortho > 1e-8 or np.any(model.rho2_ <= 0):
        raise ValueError("Nonorthogonal maps or nonpositive reference noise variance")
    residuals = []
    for sid, mu in zip(refs, model.mu_):
        centered = arrays[sid] - mu[:, None]
        residuals.append(float(np.linalg.norm(centered - fitted["W_" + sid] @ model.s_) ** 2 /
                               max(np.linalg.norm(centered) ** 2, 1e-30)))
    if not np.isfinite(residuals).all(): raise ValueError("Nonfinite reference reconstruction error")
    return {"mean_reference_relative_reconstruction_sse": float(np.mean(residuals)),
            "maximum_column_orthogonality_error": ortho, "reference_noise_variance_min": float(model.rho2_.min())}


def exact_match(fitted, path):
    if not Path(path).is_file(): return False
    with np.load(path, allow_pickle=False) as f:
        return all(key in f and np.array_equal(value, f[key]) for key, value in fitted.items())


def mapping_changes(previous, current, refs, validation, k, start, stop):
    """Raw, reference-gauge-aligned, and subspace changes; diagnostics only."""
    # Align the later latent basis to the earlier one with ONE global rotation,
    # estimated from reference maps only. Never alter fitting/scoring maps.
    cross = sum(current[sid].T @ previous[sid] for sid in refs)
    u, _, vh = np.linalg.svd(cross, full_matrices=False)
    gauge = u @ vh
    rows = []
    for sid in refs + validation:
        a, b = previous[sid], current[sid]
        overlap = np.linalg.norm(a.T @ b) ** 2
        rows.append({"participant_id": sid, "split_role": "reference" if sid in refs else "validation",
            "iteration_from": start, "iteration_to": stop,
            "raw_map_change": float(np.linalg.norm(b-a) / np.sqrt(k)),
            "gauge_aligned_map_change": float(np.linalg.norm(b @ gauge-a) / np.sqrt(k)),
            "subspace_change": float(np.sqrt(max(0., 1. - overlap / k)))})
    return rows


def diagnose(request, *, checkpoint_callback=None):
    """One fit only, all reference participants, no unseen movies or final-test data."""
    import brainiak
    import scipy
    import inspect
    import hashlib
    from brainiak.funcalign.srm import SRM
    from mpi4py import MPI
    from threadpoolctl import threadpool_limits

    started, trace = time.perf_counter(), []
    refs, validation = request["reference_ids"], request["validation_ids"]
    k, iterations = request["K"], request["iterations"]
    result = {"K": k, "seed": request["seed"], "iterations_requested": iterations,
        "converged": False, "historical_model_exact_match": False,
        "status": "numerical_failure", "trace": trace, "final_test_loaded": False,
        "brainiak_version": brainiak.__version__, "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "MPI": MPI.Get_library_version(), "MPI_size": MPI.COMM_SELF.Get_size(),
        "source_sha256": hashlib.sha256(Path(inspect.getfile(SRM)).read_bytes()).hexdigest()}
    checkpoint_summaries, stability = [], []
    checkpoint_iterations = request.get("checkpoint_iterations", [])
    first_maps, first_iteration, previous_maps, previous_iteration = None, None, None, None
    latest = None
    try:
        with threadpool_limits(limits=1):
            with np.load(request["training_cache"], allow_pickle=False) as f:
                if (str(f["cache_role"]) != "training_runs_01_02_only"
                        or f["reference_ids"].tolist() != refs or f["evaluation_ids"].tolist() != validation
                        or len(set(refs + validation)) != len(refs + validation)):
                    raise ValueError("Wrong calibration role/order or overlapping participants")
                # Explicit members only: never iterate over participant arrays in an archive.
                arrays = {sid: f["X_" + sid].astype(np.float64).T for sid in refs + validation}
            shape = next(iter(arrays.values())).shape
            if (len({x.shape for x in arrays.values()}) != 1 or min(shape) < k
                    or list(shape) != request.get("expected_shape", list(shape))
                    or not all(np.isfinite(x).all() for x in arrays.values())):
                raise ValueError("Invalid calibration dimensions/values or infeasible K")
            fit_started = time.perf_counter()
            def capture(iteration, snapshot):
                nonlocal first_maps, first_iteration, previous_maps, previous_iteration, latest
                qc = {**result, "trace": list(trace), "iterations_completed": iteration,
                      "iterations_requested": iterations, "iteration": iteration,
                      "numerically_valid": False, "converged": False,
                      "model_fitting_seconds": trace[-1]["elapsed_seconds"]}
                changes, fitted = [], None
                try:
                    fitted = model_arrays(snapshot, refs, validation, arrays)
                    qc.update(parameter_qc(snapshot, fitted, refs, validation, arrays, k))
                    if not np.isfinite([r["log_likelihood"] for r in trace]).all():
                        raise ValueError("Nonfinite likelihood trajectory")
                    converged, reason = convergence(trace, iteration, request["relative_likelihood_tolerance"],
                        request["convergence_patience"], request["likelihood_decrease_tolerance"])
                    qc.update(numerically_valid=True, converged=converged, status=reason,
                              log_likelihood=trace[-1]["log_likelihood"],
                              likelihood_parameter_phase="iteration_start_E_step", mapping_parameter_phase="after_iteration_M_step",
                              final_relative_likelihood_change=trace[-1]["relative_likelihood_change"])
                    maps = {sid: fitted["W_" + sid] for sid in refs + validation}
                    if previous_maps is not None:
                        changes += mapping_changes(previous_maps, maps, refs, validation, k, previous_iteration, iteration)
                    if first_maps is not None and previous_iteration != first_iteration:
                        changes += mapping_changes(first_maps, maps, refs, validation, k, first_iteration, iteration)
                    if first_maps is None: first_maps, first_iteration = maps, iteration
                    previous_maps, previous_iteration = maps, iteration
                    if (iteration == request.get("historical_iterations") and request["seed"] == request.get("historical_seed")):
                        qc["historical_model_exact_match"] = exact_match(fitted, request["historical_model"])
                except (ValueError, AssertionError, np.linalg.LinAlgError, FloatingPointError) as error:
                    qc.update(status="numerical_failure", error=str(error), numerically_valid=False, converged=False)
                model_path = None
                if qc["numerically_valid"] and not qc["historical_model_exact_match"]:
                    model_path = Path(request["model_output"])
                    if checkpoint_callback is None:
                        model_path = model_path.with_name(f"checkpoint-{iteration}.npz")
                    # Only maps are needed for scoring. No duplicate imaging,
                    # shared-response or covariance arrays are written.
                    save_npz(model_path, **{key: value for key, value in fitted.items()
                                          if key.startswith("W_") or key in {"reference_ids", "evaluation_ids"}})
                checkpoint_summaries.append({key: value for key, value in qc.items() if key != "trace"})
                stability.extend(changes)
                latest = qc
                if checkpoint_callback is not None:
                    checkpoint_callback(finite(qc), model_path, changes)
            model = fit_reference(arrays, refs, k, iterations, request["seed"], diagnostics=trace,
                checkpoint_iterations=checkpoint_iterations, iteration_callback=capture if checkpoint_iterations else None)
            result["model_fitting_seconds"] = time.perf_counter() - fit_started - getattr(model, "_diagnostic_callback_seconds", 0.)
            if checkpoint_iterations:
                if latest is None or latest["iteration"] != iterations:
                    raise ValueError("Final requested checkpoint was not captured")
                result.update({key: value for key, value in latest.items() if key not in {"trace", "model_fitting_seconds"}})
            else:
                fitted = model_arrays(model, refs, validation, arrays)
                result.update(parameter_qc(model, fitted, refs, validation, arrays, k))
                converged, reason = convergence(trace, iterations, request["relative_likelihood_tolerance"],
                    request["convergence_patience"], request["likelihood_decrease_tolerance"])
                result.update(converged=converged, status=reason, iterations_completed=len(trace))
                if request["historical_settings_match"]:
                    result["historical_model_exact_match"] = exact_match(fitted, request["historical_model"])
                if converged and not result["historical_model_exact_match"]:
                    save_npz(Path(request["model_output"]), **fitted)
    except (ValueError, AssertionError, np.linalg.LinAlgError, FloatingPointError) as error:
        result.update(converged=False, status="numerical_failure", error=str(error), iterations_completed=len(trace))
    result["runtime_seconds"] = time.perf_counter() - started
    if checkpoint_iterations:
        result.update(checkpoint_summaries=checkpoint_summaries, mapping_stability=stability)
    result = finite(result)
    with atomic_file(Path(request["result_output"])) as stream:
        stream.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    return result
