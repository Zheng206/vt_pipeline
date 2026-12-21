"""Calibration diagnostics and optional validation selection; no final-test access.

Fixed-k checkpoints retain two templates, never reference/validation maps.
Grid cases are scored immediately; compact completed results support restart.
"""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import promises_tuning as shared
from . import promises_validation_tuning as efficient
from ._promises import fit_template, fit_query, normalized_inputs, polar_update
from ._storage import save_npz, atomic_file
from ._vt_comparison import evaluate_movies

OWNER = "promises_sensitivity_v3"


def safe(value):
    if isinstance(value, dict): return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path) as temp:
        temp.write((json.dumps(safe(value), indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path) as temp:
        temp.write(pd.DataFrame(rows).to_csv(index=False).encode())


def load_scope(c, pipeline=shared.PIPELINE):
    s = efficient.load_scope(c, pipeline)
    if s["e"]["promises"]["distance_scale_mm"] != 5.:
        raise ValueError("This sensitivity retains the existing 5-mm prior")
    if type(c["checkpoint_interval"]) is not int or c["checkpoint_interval"] < 1:
        raise ValueError("Positive checkpoint interval required")
    return s


def prepare(c, output, pipeline=shared.PIPELINE):
    s = load_scope(c, pipeline)
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(s["run"]) or s["run"].is_relative_to(output):
        raise ValueError("Use an experiment directory outside historical source outputs")
    marker = output / "workflow.json"
    if output.exists() and any(output.iterdir()):
        if not marker.is_file(): raise ValueError("Nonempty destination is not owned by this workflow")
        m = shared.read_json(marker)
        if m.get("analysis") != OWNER or m["configuration"] != c or m["source_run"] != str(s["run"]):
            raise ValueError("Destination belongs to another configuration; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        write_json(marker, {"analysis": OWNER, "configuration": c, "source_run": str(s["run"]),
            "reference_ids": s["refs"], "validation_ids": s["ids"],
            "created_at_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "final_test_results_or_responses_read": False})
    return s, output


def path_from_config(value, pipeline):
    p = Path(value).expanduser()
    return (p if p.is_absolute() else pipeline / p).resolve()


def identity(s, source, hemi, strength, scaling, c):
    profile = {"reference_ids": s["refs"], "validation_ids": s["ids"], "hemisphere": hemi,
        "kappa": float(strength), "scaling": scaling, "tolerance": c["tolerance"],
        "normalization": "original calibrated features; centered/unit Frobenius; original mean initialization",
        "inputs": source["inputs"], "source_metadata": s["inputs"],
        "prior_digest": shared.digest(source["prior"]), "common_digest": source["common_digest"],
        "engine_sha256": shared.signature(Path(__file__).with_name("_promises.py"))["sha256"],
        "source_adapter_sha256": shared.signature(Path(shared.__file__))["sha256"],
        "software": {k: version(k) for k in ["numpy", "scipy"]}}
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()


def checkpoint_path(output, hemi, scaling):
    return output / "checkpoints" / f"{hemi}_scaling_{str(scaling).lower()}.npz"


def save_checkpoint(path, state, trace, key, summary=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"analysis": OWNER, "identity": key, "trace": safe(trace), "summary": safe(summary),
            "state": {k: safe(v) for k, v in state.items() if k not in {"template", "previous_template"}}}
    save_npz(path, template=state["template"], previous_template=state["previous_template"],
             manifest=np.array(json.dumps(meta, allow_nan=False)))


def read_checkpoint(path, key):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"template", "previous_template", "manifest"}:
            raise ValueError("Unexpected checkpoint members")
        m = json.loads(str(f["manifest"].item()))
        if m["analysis"] != OWNER or m["identity"] != key:
            raise ValueError("Checkpoint source/prior/criterion/scaling/software identity differs")
        state = {**m["state"], "template": f["template"], "previous_template": f["previous_template"]}
    if not np.isfinite(state["template"]).all() or not np.isfinite(state["previous_template"]).all():
        raise ValueError("Nonfinite checkpoint templates")
    trace = m["trace"]
    if (state["template"].shape != state["previous_template"].shape or not trace
            or [r["iteration"] for r in trace] != list(range(1, state["iteration"] + 1))
            or state["objective"] != trace[-1]["objective"]
            or state["last_absolute_change"] != trace[-1]["absolute_template_change"]):
        raise ValueError("Checkpoint trajectory/state integrity differs")
    return state, m["trace"], m["summary"]


def historical_trace(s, source, hemi, c, pipeline):
    """Only reuse a historical seed when data and the original trace agree."""
    if not c.get("historical_diagnosis"): return None
    folder = path_from_config(c["historical_diagnosis"], pipeline)
    if not (folder / "summary.json").is_file(): return None
    m = shared.read_json(folder / "summary.json")
    if (Path(m["source_run"]).resolve() != s["run"] or m["reference_ids"] != s["refs"]
            or m["validation_ids"] != s["ids"] or m["configuration"]["diagnostic_strength"] != .001
            or m["optimizer"]["tolerance"] != c["tolerance"]):
        raise ValueError("Historical continuation seed uses different inputs/settings")
    for p in m["inputs"]:
        if shared.signature(p["path"]) != p:
            raise ValueError("Historical diagnosis source changed: " + p["path"])
    d = pd.read_csv(folder / "iterations.csv")
    d = d.loc[d.hemisphere.eq(hemi)].sort_values("iteration")
    n = source["original"].get("iterations", len(source["original"]["template_changes"]))
    if (source["original"]["selected_strength"] != .001 or len(d) < n
            or not np.allclose(d.absolute_template_change.iloc[:n], source["original"]["template_changes"], rtol=1e-10, atol=1e-12)):
        raise ValueError("Historical original-fit prefix mismatch")
    return d


def historical_seed(s, source, hemi, c, pipeline):
    d = historical_trace(s, source, hemi, c, pipeline)
    if d is None: return None, []
    n = source["original"].get("iterations", len(source["original"]["template_changes"]))
    if n >= c["max_iterations"] or source["original"]["converged"]:
        return None, []
    with np.load(source["models"] / "ProMises.npz", allow_pickle=False) as f:
        template = f["common_response"]
    prefix = safe(d.loc[d.iteration.le(n)].to_dict("records"))
    last = prefix[-1]
    return {"template": template, "iteration": int(n), "previous_template": None,
            "objective": last["objective"], "last_absolute_change": last["absolute_template_change"],
            "elapsed_seconds": last["elapsed_seconds"], "scaling": False, "kappa": .001}, prefix


def reconstruct(source, refs, state):
    """Recover final rotations from M[t-1], without a template-optimization loop."""
    maps, aggregate = {}, np.zeros_like(state["template"])
    for sid in refs:
        x = normalized_inputs([source["reference"][sid]])[0]
        y, r = polar_update(x, source["prior"], state["kappa"], state["previous_template"], state["scaling"])
        aggregate += y / len(refs)
        if np.linalg.norm(r.T @ r - np.eye(len(r))) > 1e-8:
            raise ValueError("Reconstructed map violates orthogonality")
        maps[sid] = r
    if not np.allclose(aggregate, state["template"], rtol=1e-10, atol=1e-12):
        raise ValueError("Checkpoint did not reproduce its final reference template")
    return maps


def fit_case(s, source, hemi, strength, scaling, c, output, *, need_maps=False, pipeline=shared.PIPELINE):
    key = identity(s, source, hemi, strength, scaling, c)
    fixed = strength == .001
    cp = checkpoint_path(output, hemi, scaling)
    state, trace, cached = None, [], None
    started, resumed = time.perf_counter(), "original mean initialization"
    candidate_cp = cp
    if fixed and not candidate_cp.exists() and c.get("resume_directory"):
        candidate_cp = checkpoint_path(path_from_config(c["resume_directory"], pipeline), hemi, scaling)
    if fixed and candidate_cp.exists():
        state, trace, cached = read_checkpoint(candidate_cp, key)
        resumed = f"checkpoint iteration {state['iteration']}"
    elif fixed and not scaling:
        state, trace = historical_seed(s, source, hemi, c, pipeline)
        if state is not None: resumed = f"saved historical template at iteration {state['iteration']} (not iteration 30)"
    maps, error = None, None
    complete = state is not None and (state["last_absolute_change"] <= c["tolerance"] or state["iteration"] >= c["max_iterations"])
    if state is not None and state["iteration"] > c["max_iterations"]:
        raise ValueError("Checkpoint exceeds requested total cap")
    new_rows = []
    last_state = [state]
    def checkpoint(current):
        last_state[0] = current
        if fixed and (current["iteration"] % c["checkpoint_interval"] == 0
                      or current["last_absolute_change"] <= c["tolerance"] or current["iteration"] == c["max_iterations"]):
            save_checkpoint(cp, current, trace + new_rows, key)
    def progress(iteration, change):
        print(f"{hemi} scaling={scaling} k={strength:g} iteration={iteration}/{c['max_iterations']} "
              f"absolute_change={change:.6g} session_elapsed={time.perf_counter()-started:.1f}s", flush=True)
    try:
        if not complete:
            template, rr, _ = fit_template([source["reference"][sid] for sid in s["refs"]], source["prior"],
                strength, c["max_iterations"], c["tolerance"], scaling, progress, diagnostics=new_rows,
                relative_tolerance=None, mapping_tolerance=None, initial_state=state, state_callback=checkpoint)
            maps = dict(zip(s["refs"], rr))
            state = last_state[0]
            trace += new_rows
            ortho = max(float(np.linalg.norm(r.T @ r - np.eye(len(r)))) for r in maps.values())
            if ortho > 1e-8: raise ValueError("Reference orthogonality failed")
        else:
            if (need_maps and state["last_absolute_change"] <= c["tolerance"]) or cached is None:
                maps = reconstruct(source, s["refs"], state)
            ortho = cached["max_orthogonality_error"] if cached is not None else max(float(np.linalg.norm(r.T @ r - np.eye(len(r)))) for r in maps.values())
        if fixed and not scaling:
            old = historical_trace(s, source, hemi, c, pipeline)
            if old is not None:
                n = min(len(old), len(trace))
                if not np.allclose([r["absolute_template_change"] for r in trace[:n]], old.absolute_template_change.iloc[:n], rtol=1e-10, atol=1e-12):
                    raise ValueError("Continuation differs from the recorded 30-step trajectory")
                if not np.allclose([r["objective"] for r in trace[:n]], old.objective.iloc[:n], rtol=1e-10, atol=1e-12):
                    raise ValueError("Continuation objective differs from the recorded 30-step trajectory")
    except (ValueError, np.linalg.LinAlgError) as exc:
        if "Checkpoint" in str(exc) or "trajectory" in str(exc): raise
        error = str(exc)
        state = last_state[0]
        trace += [r for r in new_rows if r not in trace]
        ortho = None
    last = trace[-1] if trace else {}
    converged = bool(last.get("converged", False)) and error is None
    summary = {"hemisphere": hemi, "scaling": scaling, "strength": float(strength),
        "n_reference": len(s["refs"]), "n_features": source["prior"].shape[0],
        "n_training_frames": source["reference"][s["refs"][0]].shape[0],
        "converged": converged, "status": "numerical_failure" if error else "converged" if converged else "iteration_limit",
        "iterations": int(last.get("iteration", 0)), "max_iterations": c["max_iterations"], "absolute_tolerance": c["tolerance"],
        "final_absolute_change": last.get("absolute_template_change"), "final_relative_change": last.get("relative_template_change"),
        "objective": last.get("objective"), "objective_change": last.get("objective_change"),
        "objective_convention": "scaled_update" if scaling else "orthogonal_only", "resume_origin": resumed,
        "template_norm": float(np.linalg.norm(state["template"])) if state is not None else None,
        "alignment_scale_mean": last.get("alignment_scale_mean", 1. if not scaling else None),
        "max_orthogonality_error": ortho, "error": error, "session_seconds": time.perf_counter()-started,
        "trajectory_fit_seconds": last.get("elapsed_seconds"),
        "behavior": efficient.behavior(trace)[0] if trace else "unavailable"}
    if error is None and fixed:
        save_checkpoint(cp, state, trace, key, summary)
    if not need_maps: maps = None
    return state, maps, safe(summary), safe(trace)


def verify_inputs(inputs):
    for old in inputs:
        if shared.signature(old["path"]) != old: raise ValueError("Source changed: " + old["path"])


def convergence(c, output, pipeline=shared.PIPELINE):
    s, output = prepare(c, output, pipeline)
    summaries, rows, inputs, common = [], [], list(s["inputs"]), None
    with threadpool_limits(limits=1):
        for hemi in c["hemispheres"]:
            source = shared.calibration_source(s, hemi, c, include_folds=False)
            if common is not None and common != source["common_digest"]:
                raise ValueError("Hemisphere calibration eligibility differs")
            common = source["common_digest"]
            _, _, summary, trace = fit_case(s, source, hemi, .001, False, c, output, pipeline=pipeline)
            summaries.append(summary)
            rows += [{"hemisphere": hemi, "scaling": False, "strength": .001, **r} for r in trace]
            inputs += source["inputs"]
            del source
    verify_inputs(inputs)
    write_csv(output / "convergence/iterations.csv", rows)
    meta = {"status": "complete" if all(r["converged"] for r in summaries) else "needs_attention",
        "configuration": c, "cases": summaries, "inputs": inputs, "calibration_only": True,
        "fit_engine": shared.signature(Path(__file__).with_name("_promises.py")),
        "final_test_results_or_responses_read": False}
    write_json(output / "convergence/summary.json", meta)
    render(output)
    return meta


def required_stage(output, name, c):
    path = output / name / "summary.json"
    if not path.is_file(): raise ValueError(f"Run {name} first")
    m = shared.read_json(path)
    if m["configuration"] != c: raise ValueError("Stage configuration differs")
    if shared.signature(m["fit_engine"]["path"]) != m["fit_engine"]:
        raise ValueError("Fit engine changed since the calibration stage")
    verify_inputs(m["inputs"])
    if any(r["status"] == "numerical_failure" for r in m["cases"]):
        raise ValueError("Resolve numerical failures before downstream analysis")
    return m


def scaling_sensitivity(c, output, pipeline=shared.PIPELINE):
    s, output = prepare(c, output, pipeline)
    required_stage(output, "convergence", c)
    summaries, rows, differences, templates, inputs = [], [], [], [], list(s["inputs"])
    with threadpool_limits(limits=1):
        for hemi in c["hemispheres"]:
            source = shared.calibration_source(s, hemi, c, include_folds=False)
            false_state, _, a, _ = fit_case(s, source, hemi, .001, False, c, output, pipeline=pipeline)
            true_state, _, b, trace = fit_case(s, source, hemi, .001, True, c, output, pipeline=pipeline)
            summaries.extend([a, b])
            rows += [{"hemisphere": hemi, "scaling": True, "strength": .001, **r} for r in trace]
            if a["status"] != "numerical_failure" and b["status"] != "numerical_failure":
                sums = [np.zeros_like(false_state["template"]), np.zeros_like(true_state["template"])]
                for sid in s["refs"]:
                    x = normalized_inputs([source["reference"][sid]])[0]
                    ya, ra = polar_update(x, source["prior"], .001, false_state["previous_template"], False)
                    yb, rb = polar_update(x, source["prior"], .001, true_state["previous_template"], True)
                    sums[0] += ya / len(s["refs"]); sums[1] += yb / len(s["refs"])
                    differences.append({"hemisphere": hemi, "participant_id": sid,
                        "rotation_difference_relative": float(np.linalg.norm(rb-ra)/np.sqrt(len(ra))),
                        "calibration_action_difference_relative": float(np.linalg.norm(x@(rb-ra))/np.linalg.norm(x)),
                        "both_converged": a["converged"] and b["converged"]})
                for recovered, state in zip(sums, [false_state, true_state]):
                    if not np.allclose(recovered, state["template"], rtol=1e-10, atol=1e-12):
                        raise ValueError("Mapping comparison failed template reconstruction")
                A, B = false_state["template"], true_state["template"]
                templates.append({"hemisphere": hemi, "relative_template_difference": float(np.linalg.norm(B-A)/np.linalg.norm(A)),
                    "unit_norm_template_difference": float(np.linalg.norm(B/np.linalg.norm(B)-A/np.linalg.norm(A))),
                    "false_template_norm": float(np.linalg.norm(A)), "true_template_norm": float(np.linalg.norm(B))})
            inputs += source["inputs"]
            del source
    verify_inputs(inputs)
    write_csv(output / "scaling/iterations.csv", rows)
    write_csv(output / "scaling/mapping_differences.csv", differences)
    meta = {"status": "complete" if all(r["converged"] for r in summaries) else "needs_attention",
        "configuration": c, "cases": summaries, "template_comparison": templates, "inputs": inputs,
        "fit_engine": shared.signature(Path(__file__).with_name("_promises.py")),
        "calibration_only": True, "final_test_results_or_responses_read": False,
        "comparison": "Only scaling convention changes at k=.001; rotations compared in the same anatomical basis"}
    write_json(output / "scaling/summary.json", meta)
    render(output)
    return meta


def evaluate_validation(s, source, maps, original, support):
    candidates, features, minimum = support
    def transform(x, sid, method, models, condition):
        if sid not in s["refs"] + s["ids"]: raise ValueError("Protected participant")
        if method == "anatomical": return x
        if method != "ProMises" or condition != "denoised": raise ValueError("Only ProMises varies")
        # Authors return rotation-only mappers even when their training Xest is
        # scaled. Keep the historical application convention for BOTH modes.
        return x @ maps[sid]
    with tempfile.TemporaryDirectory(prefix="vtclip-promises-sensitivity-") as tmp:
        dest = Path(tmp) / "evaluation"
        evaluate_movies({**s["e"], "methods": ["ProMises"]}, source["cache"], source["models"].parent,
            dest, s["ids"], minimum, transform=transform, fixed_candidates=candidates, fixed_features=features,
            phases=[("unseen_movie", ["03", "04"])], bsc_and_frobenius=True)
        updated = pd.read_csv(dest / "participant_metrics.csv", dtype={"scope": str, "participant_id": str})
        paired = shared.paired_results(original.loc[original.metric.isin(["BSC", "Frobenius"])], updated, "")
    if len(paired) != 2 * len(s["ids"]) or set(paired.participant_id) != set(s["ids"]):
        raise ValueError("Validation participant/metric pairing differs")
    return paired.drop(columns="hemisphere")


def select_by_scaling(rows):
    selections = []
    for (hemi, scaling), g in pd.DataFrame(rows).groupby(["hemisphere", "scaling"], sort=False):
        valid = g.loc[g.selection_eligible & g.converged].sort_values(["validation_BSC", "strength"], ascending=[False, True])
        selections.append({"hemisphere": hemi, "scaling": bool(scaling),
            "selected_strength": float(valid.strength.iloc[0]) if len(valid) else None,
            "eligible_candidates": len(valid), "attempted_candidates": len(g)})
    return selections


def tuning(c, output, pipeline=shared.PIPELINE):
    s, output = prepare(c, output, pipeline)
    required_stage(output, "convergence", c)
    required_stage(output, "scaling", c)
    folder = output / "validation_tuning"
    profile = {"configuration": c, "evaluation_engine": shared.signature(Path(__file__).with_name("_vt_comparison.py")),
               "metrics_engine": shared.signature(Path(__file__).with_name("_movie_isc_bsc.py")),
               "workflow_engine": shared.signature(Path(__file__))}
    progress_path = folder / "progress.json"
    progress = shared.read_json(progress_path) if progress_path.is_file() else {"profile": profile, "cases": {}}
    if progress["profile"] != profile: raise ValueError("Tuning progress uses different configuration/code")
    inputs, historical = list(s["inputs"]), []
    with threadpool_limits(limits=1):
        for hemi in c["hemispheres"]:
            source = shared.calibration_source(s, hemi, c, include_folds=False)
            eval_folder = s["folder"] / hemi
            original = pd.read_csv(eval_folder / "participant_metrics.csv", dtype={"scope": str, "participant_id": str})
            original = original.loc[original.phase.eq("unseen_movie") & original.scope.eq("pooled")
                                    & original.method.eq("ProMises") & original.metric.isin(["BSC", "Frobenius"])]
            for metric, g in original.groupby("metric", sort=False):
                for name, column in [("historical", "functional"), ("anatomical", "anat")]:
                    historical.append({"hemisphere": hemi, "label": name, "metric": metric,
                        "value": float(g[column].mean()), "n_participants": int(g[column].notna().sum()),
                        "scaling": False if name == "historical" else None,
                        "strength": .001 if name == "historical" else None, "factor_changed": "baseline",
                        "converged": source["original"]["converged"] if name == "historical" else None,
                        "iterations": source["original"].get("iterations", len(source["original"]["template_changes"])) if name == "historical" else None})
            inputs += source["inputs"] + [shared.signature(eval_folder / name) for name in
                ["participant_metrics.csv", "manifest.json", "shared_candidate_sets.csv", "isc_feature_clips.csv.gz"]]
            support = None
            for scaling in [False, True]:
                for strength in c["strength_grid"]:
                    name = f"{hemi}|{scaling}|{strength:g}"
                    key = identity(s, source, hemi, strength, scaling, c)
                    if name in progress["cases"]:
                        if progress["cases"][name]["identity"] != key: raise ValueError("Cached tuning source identity differs")
                        continue
                    started = time.perf_counter()
                    state, maps, row, trace = fit_case(s, source, hemi, strength, scaling, c, output, need_maps=True, pipeline=pipeline)
                    row.update(selection_eligible=False, validation_BSC=None, validation_Frobenius=None,
                               n_validation_BSC=0, n_validation_Frobenius=0)
                    participant_rows = []
                    if row["converged"]:
                        try:
                            with np.load(source["cache"] / "denoised_training.npz", allow_pickle=False) as f:
                                for sid in s["ids"]:
                                    x = f["X_" + sid].astype(float)
                                    if x.shape != (int(source["reference"][s["refs"][0]].shape[0]), source["prior"].shape[0]) or not np.isfinite(x).all():
                                        raise ValueError("Invalid validation CALIBRATION matrix")
                                    maps[sid] = fit_query(x, state["template"], source["prior"], strength)
                                    if np.linalg.norm(maps[sid].T @ maps[sid] - np.eye(len(maps[sid]))) > 1e-8:
                                        raise ValueError("Validation query orthogonality failed")
                            if support is None: support = shared.fixed_support(s, source, hemi)
                            paired = evaluate_validation(s, source, maps, original, support)
                            for metric, g in paired.groupby("metric", sort=False):
                                good = g.loc[np.isfinite(g[["anatomical", "original", "updated"]]).all(axis=1)]
                                row["validation_" + metric] = float(good.updated.mean()) if len(good) else None
                                row["n_validation_" + metric] = len(good)
                            row["selection_eligible"] = row["validation_BSC"] is not None
                            row["status"] = "scored"
                            paired["hemisphere"], paired["scaling"], paired["strength"] = hemi, scaling, strength
                            participant_rows = safe(paired.to_dict("records"))
                        except (ValueError, np.linalg.LinAlgError) as exc:
                            row.update(status="mapping_or_evaluation_failure", error=str(exc), selection_eligible=False)
                    row["total_seconds"] = time.perf_counter() - started
                    progress["cases"][name] = {"identity": key, "row": safe(row), "participants": participant_rows,
                        "trace": [{"hemisphere": hemi, "scaling": scaling, "strength": strength, **r} for r in trace]}
                    write_json(progress_path, progress)
                    del maps
            del source
    verify_inputs(inputs)
    rows = [v["row"] for v in progress["cases"].values()]
    selections = select_by_scaling(rows)
    table = pd.DataFrame(rows)
    table["selected"] = [any(r["hemisphere"] == h["hemisphere"] and r["scaling"] == h["scaling"]
                             and r["strength"] == h["selected_strength"] for h in selections) for r in rows]
    write_csv(folder / "summary.csv", table)
    write_csv(folder / "participant_metrics.csv", [r for v in progress["cases"].values() for r in v["participants"]])
    write_csv(folder / "iterations.csv", [r for v in progress["cases"].values() for r in v["trace"]])
    comparison = list(historical)
    for row in rows:
        selected = next(h["selected_strength"] for h in selections if h["hemisphere"] == row["hemisphere"] and h["scaling"] == row["scaling"])
        if row["strength"] != .001 and row["strength"] != selected: continue
        for metric in ["BSC", "Frobenius"]:
            anchor = next(r for r in rows if r["hemisphere"] == row["hemisphere"] and r["scaling"] == row["scaling"] and r["strength"] == .001)
            a, b = anchor.get("validation_" + metric), row.get("validation_" + metric)
            comparison.append({"hemisphere": row["hemisphere"], "scaling": row["scaling"], "strength": row["strength"],
                "label": "fixed_kappa" if row["strength"] == .001 else "validation_selected_kappa",
                "metric": metric, "value": b, "n_participants": row.get("n_validation_" + metric, 0),
                "status": row["status"], "converged": row["converged"],
                "factor_changed": "convergence_only" if row["strength"] == .001 and not row["scaling"] else
                                  "scaling_only_at_fixed_kappa" if row["strength"] == .001 else "kappa_within_fixed_scaling",
                "delta_vs_same_scaling_kappa_0.001": b-a if a is not None and b is not None else None})
    write_csv(folder / "comparison.csv", comparison)
    meta = {"status": "complete" if all(s["selected_strength"] is not None for s in selections) else "partial_no_eligible_candidate",
        "configuration": c, "selections": selections, "inputs": inputs,
        "selection_metric": "Mean primary pooled validation BSC; smallest kappa on exact ties. Frobenius is secondary only.",
        "validation_runs_03_04_used_for_selection": True, "unbiased_test_performance": False,
        "final_test_results_or_responses_read": False, "reference_cross_validation_performed": False,
        "application": "Rotation-only authors mapper, identically applied in both scaling conventions; no learned training scale applied to movies"}
    write_json(folder / "selections.json", meta)
    render(output)
    return meta


def render(output):
    """Standalone report from compact stage tables; no response/model reads."""
    import html
    from io import StringIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    meta = shared.read_json(output / "workflow.json")
    c = meta["configuration"]
    def table(rows):
        return '<div class="scroll">' + pd.DataFrame(rows).to_html(index=False, escape=True, na_rep="unavailable", float_format=lambda v: f"{v:.5g}") + '</div>'
    def figure(fig, caption):
        buffer = StringIO(); fig.savefig(buffer, format="svg", bbox_inches="tight"); plt.close(fig)
        svg = buffer.getvalue()
        return '<figure>' + svg[svg.index('<svg'):] + '<figcaption>' + html.escape(caption) + '</figcaption></figure>'
    body, traces, cases = [], [], []
    for stage in ["convergence", "scaling"]:
        if (output / stage / "summary.json").is_file():
            m = shared.read_json(output / stage / "summary.json")
            if m["configuration"] != c: raise ValueError("Report stage configuration mismatch")
            traces.append(pd.read_csv(output / stage / "iterations.csv"))
            cases += [r for r in m["cases"] if stage == "convergence" or r["scaling"]]
    with matplotlib.rc_context({"font.size": 10, "svg.fonttype": "none", "figure.constrained_layout.use": True,
                               "axes.spines.top": False, "axes.spines.right": False}):
        if traces:
            trace = pd.concat(traces, ignore_index=True)
            fig, axes = plt.subplots(3, len(c["hemispheres"]), figsize=(6 * len(c["hemispheres"]), 8), squeeze=False, sharex="col")
            for col, hemi in enumerate(c["hemispheres"]):
                for scaling, color in [(False, "#2166ac"), (True, "#c65c12")]:
                    g = trace.loc[trace.hemisphere.eq(hemi) & trace.scaling.eq(scaling)]
                    if g.empty: continue
                    axes[0, col].plot(g.iteration, g.absolute_template_change, ".-", color=color, label=f"scaling={scaling}")
                    axes[1 if not scaling else 2, col].plot(g.iteration, g.objective, ".-", color=color)
                axes[0, col].axhline(c["tolerance"], ls=":", color="#777777")
                axes[0, col].set(title=hemi + " VT · κ=0.001", ylabel="Absolute template change", yscale="log")
                axes[0, col].legend(frameon=False)
                axes[1, col].set(ylabel="Orthogonal-only objective J₀")
                axes[2, col].set(ylabel="Scaled-update objective Jₛ", xlabel="Total reference iteration")
                for ax in axes[:, col]: ax.grid(alpha=.2)
            body.append('<h2>Calibration convergence and scaling sensitivity</h2>' + figure(fig,
                "Same κ, initialization, data, prior and absolute tolerance. Scaling is the only changed modeling factor. Objectives differ by convention and must not be compared across modes as a model-selection score."))
            cols = ["hemisphere", "scaling", "status", "iterations", "final_absolute_change", "final_relative_change", "objective_change", "template_norm", "alignment_scale_mean", "resume_origin", "trajectory_fit_seconds"]
            body.append(table(pd.DataFrame(cases).reindex(columns=cols)))
        if (output / "scaling/mapping_differences.csv").is_file():
            d = pd.read_csv(output / "scaling/mapping_differences.csv")
            if not d.empty:
                fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
                for ax, field, label in zip(axes, ["rotation_difference_relative", "calibration_action_difference_relative"],
                    ["||Rtrue−Rfalse||F / √vertices", "||X(Rtrue−Rfalse)||F / ||X||F"]):
                    groups = [d.loc[d.hemisphere.eq(h), field].dropna().to_numpy() for h in c["hemispheres"]]
                    ax.boxplot(groups, tick_labels=c["hemispheres"], showfliers=True)
                    ax.set(xlabel="VT hemisphere", ylabel=label); ax.grid(axis="y", alpha=.2)
                body.append(figure(fig, "Rotation differences use the same anatomical basis, without a post-hoc gauge alignment. References share their fitted templates; these distributions are descriptive, not independent model replications. Capped fits are identified in the table."))
                body.append(table(shared.read_json(output / "scaling/summary.json")["template_comparison"]))
        body.append('<h2>Optional validation-based κ selection</h2>')
        if (output / "validation_tuning/selections.json").is_file():
            m = shared.read_json(output / "validation_tuning/selections.json")
            d = pd.read_csv(output / "validation_tuning/summary.csv")
            fig, axes = plt.subplots(1, len(c["hemispheres"]), figsize=(6 * len(c["hemispheres"]), 3.8), squeeze=False)
            for ax, hemi in zip(axes.flat, c["hemispheres"]):
                for scaling, color in [(False, "#2166ac"), (True, "#c65c12")]:
                    g = d.loc[d.hemisphere.eq(hemi) & d.scaling.eq(scaling)].sort_values("strength")
                    ax.plot(g.strength, g.validation_BSC, "o-", color=color, label=f"scaling={scaling}")
                    chosen = next(s["selected_strength"] for s in m["selections"] if s["hemisphere"] == hemi and s["scaling"] == scaling)
                    if chosen is not None: ax.axvline(chosen, color=color, ls="--", alpha=.6)
                ax.set_xscale("symlog", linthresh=.0001)
                ax.set(title=hemi + " VT", xlabel="κ (zero shown explicitly)", ylabel="Mean primary validation BSC")
                ax.set_ylim(0, 1.02)
                ax.grid(alpha=.2); ax.legend(frameon=False)
            body.append(figure(fig, "Validation participants’ runs 03–04 select κ independently within each scaling convention and hemisphere. Failed/capped candidates are gaps, not zero accuracy. Frobenius is secondary and never breaks a BSC tie."))
            body.append(table(m["selections"]))
            body.append(table(d.groupby(["hemisphere", "scaling", "status"], dropna=False).size().reset_index(name="candidate_count")))
            body.append('<h2>Historical ProMises and anatomical comparisons</h2>' + table(pd.read_csv(output / "validation_tuning/comparison.csv")))
            body.append('<p>The factor_changed column separates convergence-only, scaling-only at κ=.001, and κ changes within a fixed scaling convention. A missing fixed-κ anchor prevents a within-convention difference. Selected validation scores are biased by selection and are not independent test estimates.</p>')
            body.append('<p><a href="validation_tuning/summary.csv">All candidates and failures</a> · <a href="validation_tuning/participant_metrics.csv">Paired participant BSC/Frobenius</a> · <a href="validation_tuning/selections.json">Selection provenance</a></p>')
        else:
            body.append('<p>Not run. Calibration stages do not open validation movie responses or performance tables. Selection will use BSC on all fixed validation participants; no final-test evaluation is included.</p>')
    size = sum(p.stat().st_size for p in (output / "checkpoints").glob("*.npz")) if (output / "checkpoints").exists() else 0
    document = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ProMises convergence and sensitivity</title>'
        '<style>body{max-width:1320px;margin:32px auto;padding:0 24px;font:15px/1.5 system-ui;color:#223746}h1,h2{line-height:1.25}figure{margin:24px 0}svg{width:100%;height:auto}figcaption{font-size:12px;color:#526473}.scroll{overflow:auto}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #ddd}.note{background:#edf3f7;padding:12px}</style>'
        '<h1>ProMises convergence and sensitivity</h1>'
        f'<p>Separate VT hemispheres · {c["expected_references"]} references / {c["expected_validation"]} validation participants · fixed 5-mm anatomical prior · total cap {c["max_iterations"]} · absolute tolerance {c["tolerance"]}.</p>'
        '<p class="note">Calibration convergence/scaling diagnostics and validation hyperparameter selection answer different questions. Only the optional tuning command uses validation movies for selection. Final-test response/result files are never accessed.</p>'
        '<p>Both modes retain the authors’ centered/unit-Frobenius inputs and original mean initialization. scaling=False uses J₀=½Σ||XR−M||²−κΣtr(FᵀR). scaling=True uses sᵢ=sum singular values(XᵀM+κF), aligned training sᵢXR, and M=mean(sᵢXR). Its update-consistent diagnostic is Jₛ=½Σ||sᵢXR−M||²−κΣsᵢtr(FᵀR). No false-mode objective test is applied to the true-mode loop. Learned sᵢ changes template estimation; rotation-only mappers are applied to movies identically in both modes.</p>'
        + ''.join(body)
        + f'<p>Checkpoint storage currently {size/1e6:.1f} MB. Only the latest current/preceding templates for fixed κ are retained, not per-participant maps or grid fits. Resumed fits continue their original trajectories; the first resumed map-change diagnostic can be unavailable because old rotations were not retained. Template differences include amplitude; the unit-norm comparison isolates shape. No tolerance is automatically relaxed.</p>'
        '<p>The same absolute tolerance need not imply the same relative precision when scaling changes the template magnitude. Inspect template norms, relative changes and maps. In particular, κ=0 with scaling=True can contract template amplitude; a small absolute change alone does not certify a nondegenerate scientific representation.</p>'
        '<p>All performance differences condition on the shared references and fixed movies. Inspect participant counts, failures and convergence before interpreting gains. Final-test participants remain available for a separately authorized future evaluation.</p></html>')
    with atomic_file(output / "report.html") as temp: temp.write(document.encode())
