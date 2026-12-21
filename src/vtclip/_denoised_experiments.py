"""Frozen native alignment, map application and participant-bootstrap adapters."""
from pathlib import Path
import json
import numpy as np
from ._storage import save_npz
import pandas as pd
from ._movie_nuisance import write_json
from ._movie_alignment_base import orthogonal_fit
from ._published_hyperalignment import (
    fit_hyperalignment,
    fit_new_subjects,
    fit_anatomical_pca,
)
from ._movie_isc_bsc import paired_bootstrap
from . import _gpa as gpa


def load_train(cache, condition):
    with np.load(cache / (condition + "_training.npz"), allow_pickle=False) as f:
        if str(f["cache_role"]) != "training_runs_01_02_only":
            raise ValueError("Wrong cache role")
        refs, ev = (f["reference_ids"].tolist(), f["evaluation_ids"].tolist())
        return ({s: f["X_" + s].astype(float) for s in refs + ev}, refs, ev)


def fit_full_models(e, cache, output):
    for condition in e["conditions"]:
        dest = output / condition
        dest.mkdir(parents=True, exist_ok=True)
        for old in dest.glob("*.npz"):  # replace previous native models (srm/ is separate)
            old.unlink()
        train, refs, ev = load_train(cache, condition)
        template, maps = gpa.fit_gpa({s: train[s] for s in refs}, e["gpa_iterations"])
        maps.update({s: orthogonal_fit(train[s], template) for s in ev})
        dimension = next(iter(train.values())).shape[1]
        zero = np.zeros(dimension)
        data = {
            "common_response": template,
            "reference_ids": np.array(refs),
            "evaluation_ids": np.array(ev),
        }
        for sid, w in maps.items():
            data.update({"P_" + sid: w, "mu_in_" + sid: zero, "mu_out_" + sid: zero})
        save_npz(dest / "GPA.npz", **data)
        errors = {
            "GPA": max(
                (
                    float(np.linalg.norm(w.T @ w - np.eye(dimension)))
                    for w in maps.values()
                )
            )
        }
        for name, scaling in [("HA", True), ("HA_rigid", False)]:
            common, mm = fit_hyperalignment(train, refs, scaling)
            mm.update(fit_new_subjects(train, common, ev, scaling))
            data = {
                "common_response": common,
                "reference_ids": np.array(refs),
                "evaluation_ids": np.array(ev),
            }
            for sid, m in mm.items():
                data.update(
                    {
                        "P_" + sid: m.projection,
                        "mu_in_" + sid: m.input_mean,
                        "mu_out_" + sid: m.output_mean,
                        "Q_" + sid: m.rotation,
                        "scale_" + sid: np.array(m.scale),
                    }
                )
            save_npz(dest / (name + ".npz"), **data)
            errors[name] = max(
                (
                    float(np.linalg.norm(m.rotation.T @ m.rotation - np.eye(dimension)))
                    for m in mm.values()
                )
            )
        for k in e["srm_dimensions"]:
            mu, pca = fit_anatomical_pca(train, refs, k)
            save_npz(dest / f"PCA_K{k}.npz", mean=mu, projection=pca)
        if max(errors.values()) > 1e-08:
            raise ValueError("Rotation orthogonality failed")
        write_json(
            dest / "manifest.json",
            {
                "status": "complete",
                "fitted_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                "reference_ids": refs,
                "evaluation_ids": ev,
                "training_cache": str(cache / (condition + "_training.npz")),
                "orthogonality": errors,
                "test_responses_seen_in_fit": False,
                "methods": ["GPA", "HA", "HA_rigid"],
                "GPA_iterations": e["gpa_iterations"],
                "HA_source": "unchanged _published_hyperalignment.py",
                "template_policy": "Same fixed reference participants; native templates estimated from training movies only and frozen. Different latent spaces require native reference targets.",
            },
        )
        print("Full-dimensional models fitted: " + condition, flush=True)


def method_transform(x, sid, method, models, condition, contrast=False):
    if method == "anatomical":
        return x
    if method.startswith("PCA_K"):
        with np.load(models / condition / (method + ".npz"), allow_pickle=False) as f:
            return (x if contrast else x - f["mean"]) @ f["projection"]
    folder = models / condition
    filename = method + ".npz"
    if method.startswith("SRM_K"):
        folder = folder / "srm"
        filename = "K" + method.split("K")[1] + ".npz"
    with np.load(folder / filename, allow_pickle=False) as f:
        if method.startswith("SRM"):
            return x @ f["W_" + sid]
        if contrast:
            return x @ f["P_" + sid]
        return (x - f["mu_in_" + sid]) @ f["P_" + sid] + f["mu_out_" + sid]


def metric_summary(rows, group_keys, e, loss_metrics=()):
    table = pd.DataFrame(rows)
    out = []
    for keys, g in table.groupby(group_keys, dropna=False, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        good = g[np.isfinite(g.anat) & np.isfinite(g.functional)]
        a, f = (good.anat.to_numpy(), good.functional.to_numpy())
        metric = str(g.metric.iloc[0])
        sign = -1 if metric in loss_metrics else 1
        ci = (
            paired_bootstrap(a * sign, f * sign, e["bootstrap_draws"], e["seed"])
            if len(good)
            else [np.nan, np.nan]
        )
        out.append(
            {
                **dict(zip(group_keys, keys)),
                "n_participants": len(g),
                "n_valid_participants": len(good),
                "anat_mean": float(a.mean()) if len(a) else np.nan,
                "functional_mean": float(f.mean()) if len(f) else np.nan,
                "mean_improvement": float((sign * (f - a)).mean())
                if len(a)
                else np.nan,
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "bootstrap_unit": "participant",
                "bootstrap_draws": e["bootstrap_draws"],
                "conditional_on_fixed_reference": True,
            }
        )
    return pd.DataFrame(out)


def verify_model_inputs(e, cache, models):
    """Model/cache staleness is checked in _vt_movie.evaluate (cache build time)."""
    for condition in e["conditions"]:
        for manifest in [models / condition / "manifest.json", models / condition / "srm/manifest.json"]:
            if not manifest.is_file():
                raise FileNotFoundError("Missing fitted models: " + str(manifest))


def evaluate_movies(
    e, cache, models, output, evaluation_ids=None, bsc_min_references=None
):
    from ._vt_comparison import evaluate_movies as evaluate_jointly

    if "ProMises" not in e["methods"]:
        raise ValueError(
            "Standalone validation requires the frozen full paired method set, including ProMises"
        )
    return evaluate_jointly(
        e, cache, models, output, evaluation_ids, bsc_min_references
    )
