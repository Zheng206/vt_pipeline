"""Pinned ProMises numerical adapter with reference-only blocked calibration CV.

Authors' full-model rotation/template equations; PyMVPA mapper containers and
multiprocessing scheduling are replaced by NumPy arrays and a serial loop.
"""
from pathlib import Path
import ast
import hashlib
import json
import os
import shutil
import time
from types import SimpleNamespace
import nibabel as nib
import numpy as np
from ._storage import save_npz
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import svd as scipy_svd
from ._aim1_update_utils import write_json
from ._movie_nuisance import load_export_arrays
from ._cortical_geometry import HEMIS
from ._vt_features import identity_hash
from ._movie_alignment_base import score

COMMIT = "1ffbb8ce2c09338f5f1ca26ea59f6f9b2523441f"


def parent_configuration(e):
    p = e.get("promises")
    if not p:
        return e
    parent = json.loads(Path(p["parent_configuration"]).read_text())
    expected = {
        **parent,
        "methods": parent["methods"] + ["ProMises"],
        "output_dir": p["output_dir"],
        "promises": p,
    }
    if e != expected:
        raise ValueError(
            "config/promises.json must equal config/base.json plus the ProMises additions. "
            "Regenerate both with scripts/make_configs.py, then rerun stage 01."
        )
    if Path(e["output_dir"]).resolve() == Path(parent["output_dir"]).resolve():
        raise ValueError("ProMises must write to a new output tree")
    return parent


def polar_update(x, prior, k, target, scaling=False, *, diagnostics=None):
    data_cross = target.T.dot(x)
    cross = (data_cross + k * prior.T).T
    if not np.isfinite(cross).all():
        raise ValueError("Nonfinite ProMises cross-product")
    try:
        u, s, vh = np.linalg.svd(cross, full_matrices=False)
        backend = "numpy_gesdd"
    except np.linalg.LinAlgError:
        u, s, vh = scipy_svd(cross, full_matrices=False, lapack_driver="gesvd")
        error = np.linalg.norm(u * s @ vh - cross) / max(np.linalg.norm(cross), 1e-30)
        if error > 1e-10:
            raise ValueError("Fallback SVD reconstruction failed")
        print(
            f"[ProMises numerical fallback] scipy gesvd; reconstruction_relative_error={error:.3g}",
            flush=True,
        )
        backend = "scipy_gesvd"
    rotation = u.dot(vh)
    if diagnostics is not None:
        data_norm = float(np.linalg.norm(data_cross))
        prior_norm = float(abs(k) * np.linalg.norm(prior))
        diagnostics.update(data_cross_frobenius=data_norm, prior_cross_frobenius=prior_norm,
                           alignment_scale=float(s.sum()) if scaling else 1.0,
                           prior_to_data_ratio=prior_norm / max(data_norm, 1e-30),
                           cross_smallest_singular_value=float(s[-1]),
                           cross_effective_rank=int(np.sum(s > s[0] * max(cross.shape) * np.finfo(float).eps)),
                           svd_fallback=int(backend == "scipy_gesvd"))
    return (x.dot(rotation) * (float(s.sum()) if scaling else 1.0), rotation)


def normalized_inputs(data):
    centered = [np.asarray(x, dtype=np.float64) - np.mean(x, axis=0) for x in data]
    norms = [np.linalg.norm(x) for x in centered]
    if any((not np.isfinite(v) or v <= 0 for v in norms)):
        raise ValueError("Degenerate ProMises calibration input")
    return [x / n for x, n in zip(centered, norms)]


def fit_template(
    data, prior, k, max_iterations=6, tolerance=0.001, scaling=False, progress=None,
    *, diagnostics=None, relative_tolerance=None, mapping_tolerance=None,
    initial_state=None, state_callback=None
):
    """Authors' updates; optional diagnostics do not alter the objective.

    ``tolerance`` remains the historical ABSOLUTE template Frobenius change.
    Optional relative/mapping criteria are additional stopping requirements.
    Scaling-enabled diagnostics use the objective consistent with the authors'
    updates: .5 sum ||s_i X_i R_i-M||² - k sum s_i tr(F.T R_i).
    ``initial_state`` continues an existing trajectory; max_iterations is the
    TOTAL cap, not additional iterations. A callback can save template-only state.
    """
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("At least one ProMises iteration is required")
    for value in [tolerance, relative_tolerance, mapping_tolerance]:
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError("Invalid ProMises convergence tolerance")
    tracking = diagnostics is not None or mapping_tolerance is not None or state_callback is not None or initial_state is not None
    started = time.perf_counter() if tracking else None
    xs = normalized_inputs(data)
    template = np.mean(xs, axis=0, dtype=np.float64)
    trace = []
    rotations = None
    previous_objective, two_back = None, None
    offset, elapsed_offset = 0, 0.
    if tracking:
        initial_loss = .5 * sum(float(np.sum((x - template) ** 2)) for x in xs)
        previous_objective = initial_loss - k * len(xs) * float(np.trace(prior))
    if initial_state is not None:
        offset = initial_state["iteration"]
        if (type(offset) is not int or not 0 < offset < max_iterations
                or initial_state["scaling"] != scaling or initial_state["kappa"] != k
                or initial_state["last_absolute_change"] <= tolerance
                or mapping_tolerance is not None):
            raise ValueError("Invalid/completed continuation state or unsupported resumed map stopping criterion")
        template = np.asarray(initial_state["template"], dtype=float)
        if template.shape != xs[0].shape or not np.isfinite(template).all():
            raise ValueError("Continuation template shape/values differ")
        two_back = initial_state.get("previous_template")
        if two_back is not None and (two_back.shape != template.shape or not np.isfinite(two_back).all()):
            raise ValueError("Invalid previous continuation template")
        previous_objective = float(initial_state["objective"])
        elapsed_offset = float(initial_state.get("elapsed_seconds", 0.))
        if not np.isfinite(previous_objective) or not np.isfinite(elapsed_offset) or elapsed_offset < 0:
            raise ValueError("Invalid continuation objective/time")
    for iteration in range(offset, max_iterations):
        iteration_started = time.perf_counter() if tracking else None
        old_rotations = rotations if tracking else None
        aligned = []
        rotations = []
        steps, ratios, data_norms, singular_min, ranks, scales, fallbacks, prior_alignment = [], [], [], [], [], [], 0, 0.
        for index, x in enumerate(xs):
            detail = {} if tracking else None
            y, r = polar_update(x, prior, k, template, scaling, diagnostics=detail)
            if tracking:
                if old_rotations is not None or iteration == 0:
                    step = (np.sqrt(max(0., 2 * len(r) - 2 * np.trace(r))) / np.sqrt(len(r))
                            if old_rotations is None else np.linalg.norm(r - old_rotations[index]) / np.sqrt(len(r)))
                    steps.append(float(step))
                if old_rotations is not None:
                    old_rotations[index] = None  # release maps as they are replaced
                ratios.append(detail["prior_to_data_ratio"])
                data_norms.append(detail["data_cross_frobenius"])
                singular_min.append(detail["cross_smallest_singular_value"])
                ranks.append(detail["cross_effective_rank"])
                fallbacks += detail["svd_fallback"]
                scales.append(detail["alignment_scale"])
                prior_alignment += detail["alignment_scale"] * float(np.sum(prior * r))
            aligned.append(y)
            rotations.append(r)
        new = np.mean(aligned, axis=0)
        change = float(np.linalg.norm(new - template, ord="fro"))
        relative = change / max(float(np.linalg.norm(template)), 1e-30)
        mapping_ok = mapping_tolerance is None or max(steps) <= mapping_tolerance
        relative_ok = relative_tolerance is None or relative <= relative_tolerance
        if tracking:
            loss = .5 * sum(float(np.sum((y - new) ** 2)) for y in aligned)
            penalty = -float(k) * prior_alignment
            objective = loss + penalty
            increase = objective - previous_objective
            row = {"iteration": iteration + 1, "objective": objective, "objective_change": increase,
                   "objective_convention": "scaled_update" if scaling else "orthogonal_only",
                   "elapsed_seconds": elapsed_offset + time.perf_counter() - started,
                   "iteration_seconds": time.perf_counter() - iteration_started,
                   "data_loss": loss, "prior_penalty": penalty, "absolute_template_change": change,
                   "relative_template_change": relative, "mapping_change_max": max(steps) if steps else None,
                   "mapping_change_mean": float(np.mean(steps)) if steps else None,
                   "alignment_scale_mean": float(np.mean(scales)), "alignment_scale_max": max(scales),
                   "two_step_template_change": (float(np.linalg.norm(new - two_back)) /
                                                max(float(np.linalg.norm(two_back)), 1e-30)) if two_back is not None else None,
                   "data_cross_frobenius_mean": float(np.mean(data_norms)),
                   "prior_cross_frobenius": float(abs(k) * np.linalg.norm(prior)),
                   "prior_to_data_ratio_mean": float(np.mean(ratios)),
                   "prior_to_data_ratio_max": max(ratios), "svd_fallbacks": fallbacks,
                   "cross_smallest_singular_value_min": min(singular_min),
                   "cross_effective_rank_min": min(ranks), "cross_effective_rank_max": max(ranks),
                   "converged": bool(change <= tolerance and relative_ok and mapping_ok)}
            if diagnostics is not None:
                diagnostics.append(row)
            if not np.isfinite(objective) or increase > 1e-9 * max(1., abs(previous_objective)):
                raise ValueError(f"ProMises numerical failure at iteration {iteration + 1}: "
                                 f"objective {previous_objective:.12g} -> {objective:.12g} "
                                 f"(change {increase:.3g}); increase/nonfinite value exceeds tolerance")
            previous_objective = objective
            two_back = template
        previous_template = template
        template = new
        trace.append(change)
        if progress:
            progress(iteration + 1, change)
        if state_callback:
            state_callback({"iteration": iteration + 1, "template": template,
                "previous_template": previous_template, "objective": objective,
                "last_absolute_change": change, "scaling": scaling, "kappa": float(k),
                "elapsed_seconds": row["elapsed_seconds"]})
        if change <= tolerance and relative_ok and mapping_ok:
            break
    if rotations is None:
        raise ValueError("At least one ProMises iteration is required")
    return (template, rotations, trace)


def fit_query(x, template, prior, k):
    return polar_update(normalized_inputs([x])[0], prior, k, template, False)[1]


def check_upstream(receipt):
    """Read the receipt describing the bundled original ProMises source."""
    record = json.loads(Path(receipt).read_text())
    for file in record["files"]:
        if not Path(file["path"]).is_file():
            raise FileNotFoundError("Missing bundled ProMises source: " + file["path"])
    return record


def verify_upstream_numeric(receipt):
    """Execute original numerical bodies; shim only PyMVPA containers and Pool."""
    record = check_upstream(receipt)
    source = next(
        (x["path"] for x in record["files"] if x["upstream_path"] == "ProMisesModel.py")
    )
    tree = ast.parse(Path(source).read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "gpaSub":
            nodes.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "ProMisesModel":
            node.bases = []
            node.body = [x for x in node.body if isinstance(x, ast.FunctionDef)]
            nodes.append(node)

    class Mapper:
        def __init__(self, *args, **kwargs):
            pass

    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def apply(self, fn, args):
            return fn(*args)

        def close(self):
            pass

    mvpa = SimpleNamespace(
        datasets=SimpleNamespace(base=SimpleNamespace(Dataset=type("Dataset", (), {}))),
        mappers=SimpleNamespace(
            staticprojection=SimpleNamespace(StaticProjectionMapper=Mapper)
        ),
    )
    env = {
        "np": np,
        "mvpa2": mvpa,
        "mp": SimpleNamespace(Pool=Pool, cpu_count=lambda: 1),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), source, "exec"), env)
    rng = np.random.default_rng(702)
    data = [rng.normal(size=(45, 7)) for _ in range(3)]
    coords = rng.normal(size=(7, 3))
    prior = np.exp(-cdist(coords, coords) / 5.0)
    errors = []
    for scaling in [False, True]:
        original = env["ProMisesModel"](
            6, 0.001, 0.03, prior, None, scaling, True, False
        ).gpa(data)
        template, rotations, trace = fit_template(data, prior, 0.03, 6, 0.001, scaling)
        np.testing.assert_allclose(template, original[4], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace, original[3][1:], rtol=1e-12, atol=1e-12)
        for a, b in zip(rotations, original[2]):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        errors.append(float(np.max(np.abs(template - original[4]))))
    return {
        "status": "passed",
        "commit": COMMIT,
        "maximum_template_absolute_error": max(errors),
        "tested_scaling": [False, True],
        "reflection": True,
        "rotations_templates_and_iteration_traces_match": True,
        "dependency_shims": "Only PyMVPA mapper/container types and serial Pool scheduling; original numerical function/method bodies executed unchanged.",
    }


def spatial_prior(features, code, p):
    spec = p["surfaces"][code]
    path = Path(spec["path"])
    for file in [path, Path(spec["topology_reference"])]:
        if not file.is_file():
            raise FileNotFoundError("Missing ProMises prior surface file: " + str(file))
    image = nib.load(path)
    xyz = image.agg_data("NIFTI_INTENT_POINTSET")
    faces = image.agg_data("NIFTI_INTENT_TRIANGLE")
    target = nib.load(spec["topology_reference"]).agg_data("NIFTI_INTENT_TRIANGLE")
    if (
        xyz.shape != (32492, 3)
        or not np.isfinite(xyz).all()
        or (not np.array_equal(faces, target))
        or (set(features.structure) != {HEMIS[["L", "R"].index(code)]})
        or (not np.all(np.diff(features.vertex) > 0))
        or (features.vertex.min() < 0)
        or (features.vertex.max() >= 32492)
    ):
        raise ValueError(
            "Surface topology, hemisphere or vertex identities are incompatible"
        )
    pointset = next((a for a in image.darrays if a.intent == 1008))
    transform = pointset.coordsys.xform if pointset.coordsys is not None else np.eye(4)
    selected = nib.affines.apply_affine(
        transform, xyz[features.vertex.to_numpy(dtype=int)]
    ).astype(float)
    if len(np.unique(selected, axis=0)) != len(selected):
        raise ValueError("Duplicate prior vertex coordinates")
    distance = cdist(selected, selected, metric="euclidean")
    prior = np.exp(-distance / p["distance_scale_mm"])
    return (
        prior,
        selected,
        {
            "surface": spec,
            "coordinates": "fsLR32k-ordered native midthickness RAS coordinates (mm)",
            "distance": "Straight 3D Euclidean chord distance in physical millimeters; not cortical geodesic distance.",
            "kernel": f"exp(-distance_mm / {p['distance_scale_mm']:g} mm); diagonal=1; no row/spectral normalization",
            "identity_sha256": identity_hash(features),
            "maximum_distance_mm": float(distance.max()),
            "length_scale_mm": p["distance_scale_mm"],
            "coordinate_geometry_subject": p["geometry_subject"],
            "pointset_coordinate_transform": transform.tolist(),
            "limitation": "Fixed external-participant anatomy, outside the current cohort, rather than a group-average fsLR template.",
        },
    )


def blocked_selection(reference, blocks, prior, p, output, *, fold_names=None):
    """Two calibration blocks; default blocks are whole acquisition runs."""
    ids = list(reference)
    count = p["cv_query_references"]
    if len(ids) <= count + 1:
        raise ValueError(
            "Insufficient reference participants for fixed CV training/query groups"
        )
    train_ids, query_ids = (ids[:-count], ids[-count:])
    rows = []
    for k in p["strength_grid"]:
        for held in [0, 1]:
            started = time.perf_counter()
            train = blocks != held
            test = blocks == held
            if min(train.sum(), test.sum()) < 4:
                raise ValueError(
                    "Insufficient reference calibration rows in blocked CV"
                )
            normalized = {}
            for sid, x in reference.items():
                mean = x[train].mean(axis=0)
                sd = x[train].std(axis=0)
                if (sd < 1e-06).any():
                    raise ValueError(
                        "Constant training-fold vertex; no feature dropping"
                    )
                normalized[sid] = ((x[train] - mean) / sd, (x[test] - mean) / sd)

            def progress(it, diff):
                fold_label = "held_block" if fold_names else "held_run"
                print(
                    f"[ProMises CV] k={k:g} {fold_label}={held + 1:02d} iteration={it} change={diff:.6g} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )

            common, rr, trace = fit_template(
                [normalized[s][0] for s in train_ids],
                prior,
                k,
                p["max_iterations"],
                p["tolerance"],
                False,
                progress,
            )
            maps = dict(zip(train_ids, rr))
            maps.update(
                {s: fit_query(normalized[s][0], common, prior, k) for s in query_ids}
            )
            target = np.mean([normalized[s][1] @ maps[s] for s in train_ids], axis=0)
            for sid in query_ids:
                rows.append(
                    {
                        "strength": k,
                        ("held_block" if fold_names else "held_run"): f"{held + 1:02d}",
                        "participant_id": sid,
                        "agreement": score(normalized[sid][1] @ maps[sid], target),
                        "training_frames": int(train.sum()),
                        "held_frames": int(test.sum()),
                        "template_reference_count": len(train_ids),
                        "iterations": len(trace),
                        "converged": trace[-1] <= p["tolerance"],
                        "final_template_change": trace[-1],
                    }
                )
            pd.DataFrame(rows).to_csv(output / "blocked_cv_progress.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(output / "blocked_cv_scores.csv", index=False)
    means = table.groupby("strength").agreement.mean().sort_index()
    if not np.isfinite(means).all():
        raise ValueError("Invalid reference-only CV metric")
    selected = float(means.idxmax())
    write_json(
        output / "selection.json",
        {
            "selected_strength": selected,
            "strength_grid": p["strength_grid"],
            "template_reference_ids": train_ids,
            "CV_query_reference_ids": query_ids,
            "folds": fold_names or ["train01_score02", "train02_score01"],
            "objective": f"Mean held-{'block' if fold_names else 'run'} Frobenius agreement for {count} calibrated reference-only query participants against fixed remaining reference group.",
            "tie_rule": "Smallest strength on exact ties",
            "validation_or_final_test_used": False,
            "fold_normalization": "Means/SD from the training " + ("block" if fold_names else "run") + " only; full-calibration normalization is refit after selection.",
        },
    )
    return selected


def link_baselines(parent, output, fraction):
    """Read-only hard links to frozen native/SRM files; new method writes separately."""
    source = Path(parent["output_dir"]) / "models" / f"fraction-{fraction:g}"
    if not source.is_dir():
        raise FileNotFoundError(
            f"No native/SRM models at {source}; run stage 05 native and srm first"
        )
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    records = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        dest = output / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            os.link(path, dest)
        else:
            shutil.copy2(path, dest)
        records.append(
            {
                "source": str(path),
                "destination": str(dest),
                "mode": "hard link (npz) or copy of the native/SRM baseline",
            }
        )
    write_json(output / "baseline_sources.json", records)


def fit_models(e, cache_root, fraction, *, calibration_blocks=None):
    from ._vt_movie import split_table, verify_cache, budget_name

    p = e["promises"]
    parent = parent_configuration(e)
    record = check_upstream(p["upstream_receipt"])
    split = split_table(e)
    refs = split.loc[split.split_role.eq("reference"), "participant_id"].tolist()
    queries = split.loc[split.split_role.eq("validation"), "participant_id"].tolist()
    if p["geometry_subject"] in split.participant_id.tolist():
        raise ValueError(
            "Prior geometry must be independent of this fixed analysis cohort"
        )
    root = Path(e["output_dir"]) / "models" / budget_name(fraction)
    caches = {
        code: verify_cache(cache_root / budget_name(fraction) / code, e)
        for code in ["L", "R"]
    }
    link_baselines(parent, root, fraction)
    verification = verify_upstream_numeric(p["upstream_receipt"])
    write_json(root / "upstream_equivalence.json", verification)
    for code in ["L", "R"]:
        cache = cache_root / budget_name(fraction) / code
        dest = root / code / "denoised"
        audit = dest / "promises_fit"
        audit.mkdir(parents=True, exist_ok=True)
        features = pd.read_csv(cache / "features.csv")
        prior, xyz, prior_info = spatial_prior(features, code, p)
        np.save(audit / "spatial_prior.npy", prior)
        features.assign(x_mm=xyz[:, 0], y_mm=xyz[:, 1], z_mm=xyz[:, 2]).to_csv(
            audit / "vertex_coordinates.csv", index=False
        )
        write_json(audit / "prior.json", prior_info)
        common = np.load(cache / "common_training_valid.npy")
        segments = pd.read_csv(cache / "segments.csv", dtype={"run": str})
        n_first = int(
            segments.loc[segments.run.eq(e["training_runs"][0]), "sampled_TRs"].sum()
        )
        blocks = (np.arange(len(common)) >= n_first).astype(int)[common]
        if calibration_blocks is not None:
            blocks = np.asarray(calibration_blocks)
            if (blocks.shape != (int(common.sum()),)
                    or set(blocks.tolist()) != {0, 1}):
                raise ValueError("Invalid explicit calibration CV blocks")
        fold_table = {
            "original_stimulus_grid_index": np.flatnonzero(common),
            "calibration_run": np.where(blocks == 0, "01", "02"),
        }
        if calibration_blocks is not None:
            fold_table["temporal_half_within_clip"] = blocks
            fold_table["calibration_run"] = np.where(np.flatnonzero(common) < n_first, "01", "02")
        pd.DataFrame(fold_table).to_csv(audit / "blocked_folds.csv", index=False)
        with np.load(cache / "denoised_training.npz", allow_pickle=False) as f:
            reference = {s: f["X_" + s].astype(float) for s in refs}
        print(
            f"[ProMises] hemisphere={code}; reference-only blocked CV starts",
            flush=True,
        )
        selected = blocked_selection(
            reference, blocks, prior, p, audit,
            fold_names=(["train_late_score_early_within_clip", "train_early_score_late_within_clip"]
                        if calibration_blocks is not None else None),
        )
        started = time.perf_counter()

        def progress(it, diff):
            print(
                f"[ProMises full] {code} k={selected:g} iteration={it} change={diff:.6g} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

        common_response, rr, trace = fit_template(
            [reference[s] for s in refs],
            prior,
            selected,
            p["max_iterations"],
            p["tolerance"],
            False,
            progress,
        )
        maps = dict(zip(refs, rr))
        frozen = common_response.copy()
        with np.load(cache / "denoised_training.npz", allow_pickle=False) as f:
            for sid in queries:
                maps[sid] = fit_query(
                    f["X_" + sid].astype(float), common_response, prior, selected
                )
        np.testing.assert_array_equal(frozen, common_response)
        dimension = len(features)
        zero = np.zeros(dimension)
        data = {
            "common_response": common_response,
            "reference_ids": np.array(refs),
            "evaluation_ids": np.array(queries),
        }
        errors = []
        for sid, r in maps.items():
            data.update({"P_" + sid: r, "mu_in_" + sid: zero, "mu_out_" + sid: zero})
            errors.append(float(np.linalg.norm(r.T @ r - np.eye(dimension))))
        if max(errors) > 1e-08:
            raise ValueError("ProMises orthogonality failed")
        save_npz(dest / "ProMises.npz", **data)
        write_json(
            dest / "ProMises_manifest.json",
            {
                "status": "complete",
                "upstream_commit": record["commit"],
                "numeric_agreement": verification,
                "training_cache": str(cache / "denoised_training.npz"),
                "cache_built_at": caches[code].get("built_at"),
                "hemisphere": HEMIS[["L", "R"].index(code)],
                "feature_identity_sha256": identity_hash(features),
                "prior": prior_info,
                "selected_strength": selected,
                "strength_selection_reference_only": True,
                "reference_ids": refs,
                "validation_ids": queries,
                "final_test_loaded": False,
                "max_orthogonality_error": max(errors),
                "iterations": len(trace),
                "template_changes": trace,
                "converged": trace[-1] <= p["tolerance"],
                "scaling": False,
                "reflection": True,
                "application": "Authors returned rotation mapper: standardized calibration-frozen X @ R, without refitting or additional response normalization.",
            },
        )
