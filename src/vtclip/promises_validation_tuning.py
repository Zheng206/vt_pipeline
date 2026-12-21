"""Fixed-k convergence diagnosis, then explicitly optional validation-BSC tuning.

No reference CV, map persistence, selected-model refit, or final-test reads.
"""
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import promises_tuning as shared
from ._promises import fit_template, fit_query
from ._vt_comparison import evaluate_movies

OWNER = "promises_convergence_validation_v2"
DIAG_FILES = ["iterations.csv", "summary.json", "report.html"]
VALIDATION_FILES = ["summary.csv", "selection.json", "participant_bsc.csv", "iterations.csv"]
TRACE_COLUMNS = ["hemisphere", "strength", "iteration", "absolute_template_change", "relative_template_change",
                 "objective", "objective_change", "elapsed_seconds", "iteration_seconds", "converged"]


def optimizer(c):
    return {k: c[k] for k in ["max_iterations", "tolerance", "relative_tolerance", "mapping_tolerance"]}


def load_scope(c, pipeline=shared.PIPELINE):
    s = shared.scope(c, pipeline, require_cv=False)
    if (c["diagnostic_strength"] != .001 or .001 not in c["strength_grid"]
            or c["tolerance"] != s["e"]["promises"]["tolerance"]
            or c["relative_tolerance"] is not None or c["mapping_tolerance"] is not None
            or c["require_convergence"] is not True):
        raise ValueError("Use k=0.001 for diagnosis and the original absolute tolerance only; convergence is required")
    return s


def destination(output, s):
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(s["run"]) or s["run"].is_relative_to(output):
        raise ValueError("Use a separate directory outside the historical source run")
    marker = output / "workflow.json"
    if output.exists() and any(output.iterdir()):
        if not marker.is_file():
            raise ValueError("Destination is nonempty and is not owned by this workflow")
        m = shared.read_json(marker)
        if m.get("analysis") != OWNER or m["source_run"] != str(s["run"]):
            raise ValueError("Destination belongs to a different workflow/source run")
    return output


def behavior(trace):
    """Transparent descriptive heuristics, never a modified stopping rule."""
    if not trace:
        return "unavailable", "No complete iteration was recorded"
    if trace[-1]["converged"]:
        return "converged", "Original absolute template-change tolerance passed"
    tail = trace[-5:]
    if len(tail) < 3:
        return "progressing", "Too few iterations to assess a plateau or cycle"
    cycles = sum(d.get("two_step_template_change") is not None
                 and d["two_step_template_change"] < .25 * d["relative_template_change"] for d in tail)
    if cycles >= 2:
        return "oscillating", "At least two recent two-step changes are <25% of one-step relative changes"
    change_ratio = tail[-1]["absolute_template_change"] / max(tail[0]["absolute_template_change"], 1e-30)
    objective_drop = (tail[0]["objective"] - tail[-1]["objective"]) / max(1., abs(tail[0]["objective"]))
    if objective_drop <= 1e-6 and change_ratio >= .95:
        return "plateauing", "Last five steps: normalized objective drop <=1e-6 and template change improves <5%"
    return "progressing", "Objective or template changes still show progress; cap reached before tolerance"


def fit_reference(s, source, hemi, strength, c):
    """Exactly one reference-template fit; keep failed fits explicit."""
    diagnostics = []
    started = time.perf_counter()
    def progress(iteration, change):
        print(f"{hemi} k={strength:g} iteration={iteration} absolute_change={change:.6g} "
              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
    template, rotations, error = None, None, None
    try:
        template, rotations, _ = fit_template([source["reference"][sid] for sid in s["refs"]],
            source["prior"], strength, c["max_iterations"], c["tolerance"], False, progress,
            diagnostics=diagnostics, relative_tolerance=None, mapping_tolerance=None)
        converged = bool(diagnostics[-1]["converged"])
        status = "converged" if converged else "iteration_limit"
        orthogonality = max(float(np.linalg.norm(r.T @ r - np.eye(len(r)))) for r in rotations)
        if orthogonality > 1e-8:
            raise ValueError("Reference orthogonality error exceeds 1e-8")
    except (ValueError, np.linalg.LinAlgError) as exc:
        converged, status, orthogonality, error = False, "numerical_failure", None, str(exc)
        template, rotations = None, None
    classification, explanation = behavior(diagnostics)
    if error:
        classification, explanation = "numerical_failure", error
    summary = {"hemisphere": hemi, "strength": float(strength), "reference_status": status,
        "max_iterations": c["max_iterations"], "absolute_tolerance": c["tolerance"],
        "relative_stopping_enabled": False, "mapping_stopping_enabled": False,
        "n_reference": len(s["refs"]),
        "converged": converged, "iterations": len(diagnostics), "behavior": classification,
        "explanation": explanation, "error": error, "reference_fit_seconds": time.perf_counter() - started,
        "max_orthogonality_error": orthogonality,
        "final_absolute_change": diagnostics[-1]["absolute_template_change"] if diagnostics else None,
        "final_relative_change": diagnostics[-1]["relative_template_change"] if diagnostics else None,
        "final_objective": diagnostics[-1]["objective"] if diagnostics else None}
    for key in ["final_absolute_change", "final_relative_change", "final_objective", "max_orthogonality_error"]:
        if summary[key] is not None and not np.isfinite(summary[key]):
            summary[key] = None
    rows = [{"hemisphere": hemi, "strength": float(strength), **d} for d in diagnostics]
    return template, rotations, summary, rows


def code_inputs():
    return [shared.signature(Path(__file__).parent / name) for name in
            ["promises_validation_tuning.py", "promises_tuning.py", "_promises.py", "_vt_comparison.py", "_movie_isc_bsc.py"]]


def diagnose(c, output, *, overwrite=False, pipeline=shared.PIPELINE):
    s = load_scope(c, pipeline)
    output = destination(output, s)
    folder = output / "diagnosis"
    if not overwrite and any((folder / name).exists() for name in DIAG_FILES):
        raise ValueError("Diagnosis already exists; choose a new directory or explicitly use --overwrite")
    results, rows, inputs, common = [], [], list(s["inputs"]), None
    with threadpool_limits(limits=1):
        for hemi in c["hemispheres"]:
            source = shared.calibration_source(s, hemi, c, include_folds=False)
            if source["original"]["selected_strength"] != c["diagnostic_strength"]:
                raise ValueError("Saved model does not use the requested existing k=0.001")
            if common is not None and common != source["common_digest"]:
                raise ValueError("Hemisphere calibration eligibility differs")
            common = source["common_digest"]
            template, rotations, summary, trace = fit_reference(s, source, hemi, .001, c)
            prefix = source["original"]["template_changes"]
            n = min(len(prefix), len(trace))
            matches = bool(n and np.allclose([d["absolute_template_change"] for d in trace[:n]], prefix[:n], rtol=1e-10, atol=1e-12))
            summary["historical_prefix_matches"] = matches
            if summary["reference_status"] != "numerical_failure" and not matches:
                raise ValueError("Initial iterations differ from the saved original fit")
            results.append(summary)
            rows.extend(trace)
            inputs.extend(source["inputs"])
            del source, template, rotations
    verified = all(r["converged"] and r["historical_prefix_matches"] for r in results)
    m = {"analysis": OWNER, "source_run": str(s["run"]), "configuration": c, "optimizer": optimizer(c),
        "status": "verified" if verified else "needs_attention", "hemispheres": results,
        "reference_ids": s["refs"], "validation_ids": s["ids"], "inputs": inputs, "code": code_inputs(),
        "created_at_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validation_response_members_read": False, "evaluation_responses_or_outcomes_read": False,
        "final_test_results_or_responses_read": False, "reference_cross_validation_performed": False,
        "normalization_initialization_objective_prior_unchanged": True,
        "behavior_classification": "Descriptive tail heuristics only; they never relax or replace the absolute tolerance"}
    folder.mkdir(parents=True, exist_ok=True)
    shared.write_json(output / "workflow.json", {"analysis": OWNER, "source_run": str(s["run"])})
    pd.DataFrame(rows, columns=list(dict.fromkeys(TRACE_COLUMNS + [k for row in rows for k in row]))).to_csv(folder / "iterations.csv", index=False)
    shared.write_json(folder / "summary.json", m)
    # A deliberate new diagnosis invalidates only this workflow's own selection.
    for name in VALIDATION_FILES:
        (output / "validation_tuning" / name).unlink(missing_ok=True)
    render_diagnosis(output)
    return m


def verified_diagnosis(c, output, s):
    path = output / "diagnosis/summary.json"
    if not path.is_file():
        raise ValueError("Run diagnose first; no convergence diagnosis exists")
    m = shared.read_json(path)
    if (m["analysis"] != OWNER or m["status"] != "verified" or m["optimizer"] != optimizer(c)
            or m["source_run"] != str(s["run"]) or m["reference_ids"] != s["refs"]
            or m["validation_ids"] != s["ids"] or m["configuration"]["hemispheres"] != c["hemispheres"]):
        raise ValueError("Diagnosis is unconverged or settings/splits differ. Inspect the report; no automatic tolerance relaxation")
    for previous in m["inputs"] + m["code"]:
        if shared.signature(previous["path"]) != previous:
            raise ValueError("Source/code changed since diagnosis: " + previous["path"])
    return m


def validation_bsc(s, source, maps, support):
    """Same fixed validation candidates/baseline, using original BSC primitives."""
    candidates, features, minimum, original = support
    def transform(x, sid, method, models, condition):
        if sid not in s["refs"] + s["ids"]:
            raise ValueError("Protected participant")
        if method == "anatomical":
            return x
        if method != "ProMises" or condition != "denoised":
            raise ValueError("Only ProMises is varied")
        return x @ maps[sid]
    with tempfile.TemporaryDirectory(prefix="vtclip-promises-validation-") as tmp:
        folder = Path(tmp) / "evaluation"
        evaluate_movies({**s["e"], "methods": ["ProMises"]}, source["cache"], source["models"].parent,
            folder, s["ids"], minimum, transform=transform, fixed_candidates=candidates, fixed_features=features,
            phases=[("unseen_movie", ["03", "04"])], bsc_only=True)
        updated = pd.read_csv(folder / "participant_metrics.csv", dtype={"scope": str, "participant_id": str})
        paired = shared.paired_results(original.loc[original.metric.eq("BSC")], updated, "")
    if len(paired) != len(s["ids"]) or set(paired.participant_id) != set(s["ids"]):
        raise ValueError("Validation participant pairing differs")
    return paired.drop(columns="hemisphere")


def select_validation(summary):
    """BSC selection only; failed fits never receive an implicit zero score."""
    eligible = summary.loc[summary.selection_eligible].sort_values(["validation_BSC", "strength"], ascending=[False, True])
    return float(eligible.strength.iloc[0]) if len(eligible) else None


def validation_tune(c, output, *, overwrite=False, pipeline=shared.PIPELINE):
    s = load_scope(c, pipeline)
    output = destination(output, s)
    diagnosis = verified_diagnosis(c, output, s)  # before any fitting/outcomes
    folder = output / "validation_tuning"
    if not overwrite and any((folder / name).exists() for name in VALIDATION_FILES):
        raise ValueError("Validation tuning already exists; use a new directory or explicitly use --overwrite")
    summaries, participants, traces, selections, outcome_inputs = [], [], [], [], []
    with threadpool_limits(limits=1):
        for hemi in c["hemispheres"]:
            source = shared.calibration_source(s, hemi, c, include_folds=False)
            candidates, features, minimum = shared.fixed_support(s, source, hemi)
            original = pd.read_csv(s["folder"] / hemi / "participant_metrics.csv", dtype={"scope": str, "participant_id": str})
            original = original.loc[original.phase.eq("unseen_movie") & original.method.eq("ProMises") & original.metric.eq("BSC")]
            support = candidates, features, minimum, original
            outcome_inputs.extend(shared.signature(s["folder"] / hemi / name) for name in
                                  ["manifest.json", "participant_metrics.csv", "shared_candidate_sets.csv", "isc_feature_clips.csv.gz"])
            for strength in c["strength_grid"]:
                candidate_started = time.perf_counter()
                template, rotations, row, trace = fit_reference(s, source, hemi, strength, c)
                traces.extend(trace)
                row.update(status=row["reference_status"], selection_eligible=False, validation_BSC=None,
                           anatomical_BSC=None, original_BSC=None, validation_gain=None, n_validation=0,
                           n_validation_expected=len(s["ids"]), minimum_references=minimum,
                           query_mapping_seconds=0., validation_evaluation_seconds=0.)
                if row["converged"]:
                    maps = dict(zip(s["refs"], rotations))
                    started = time.perf_counter()
                    try:
                        with np.load(source["cache"] / "denoised_training.npz", allow_pickle=False) as f:
                            for sid in s["ids"]:
                                x = f["X_" + sid].astype(float)
                                if x.shape != template.shape or not np.isfinite(x).all():
                                    raise ValueError("Invalid validation CALIBRATION response")
                                r = fit_query(x, template, source["prior"], strength)
                                if np.linalg.norm(r.T @ r - np.eye(len(r))) > 1e-8:
                                    raise ValueError("Query orthogonality failed")
                                maps[sid] = r
                        row["query_mapping_seconds"] = time.perf_counter() - started
                        started = time.perf_counter()
                        paired = validation_bsc(s, source, maps, support)
                        row["validation_evaluation_seconds"] = time.perf_counter() - started
                        good = paired.loc[np.isfinite(paired[["anatomical", "original", "updated"]]).all(axis=1)]
                        row.update(status="scored", selection_eligible=len(good) > 0, n_validation=len(good),
                            validation_BSC=float(good.updated.mean()) if len(good) else None,
                            anatomical_BSC=float(good.anatomical.mean()) if len(good) else None,
                            original_BSC=float(good.original.mean()) if len(good) else None,
                            validation_gain=float(good.updated_gain.mean()) if len(good) else None)
                        paired["hemisphere"], paired["strength"] = hemi, strength
                        participants.append(paired)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        row.update(status="mapping_or_evaluation_failure", error=str(exc), selection_eligible=False)
                    del maps
                row["candidate_total_seconds"] = time.perf_counter() - candidate_started
                summaries.append(row)
                del template, rotations
            h = pd.DataFrame([r for r in summaries if r["hemisphere"] == hemi])
            selections.append({"hemisphere": hemi, "selected_strength": select_validation(h),
                               "eligible_candidates": int(h.selection_eligible.sum()), "attempted_candidates": len(h)})
            del source, support, candidates, features
    for previous in diagnosis["inputs"] + outcome_inputs:
        if shared.signature(previous["path"]) != previous:
            raise ValueError("Source changed during validation tuning: " + previous["path"])
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(summaries)
    table["selected"] = [any(r["hemisphere"] == h["hemisphere"] and r["strength"] == h["selected_strength"] for h in selections) for r in summaries]
    table.to_csv(folder / "summary.csv", index=False)
    (pd.concat(participants, ignore_index=True) if participants else pd.DataFrame(columns=["participant_id", "hemisphere", "strength", "updated"])).to_csv(folder / "participant_bsc.csv", index=False)
    pd.DataFrame(traces, columns=list(dict.fromkeys(TRACE_COLUMNS + [k for row in traces for k in row]))).to_csv(folder / "iterations.csv", index=False)
    meta = {"analysis": OWNER, "status": "complete" if all(h["selected_strength"] is not None for h in selections) else "no_eligible_candidate",
        "configuration": c, "optimizer": optimizer(c), "selections": selections,
        "reference_ids": s["refs"], "validation_ids": s["ids"], "source_run": str(s["run"]),
        "diagnosis_signature": shared.signature(output / "diagnosis/summary.json"), "outcome_inputs": outcome_inputs,
        "created_at_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_metric": "Mean primary pooled BSC over the fixed paired validation participants; smallest k on exact ties",
        "failed_candidates": "Recorded explicitly and excluded from selection; all use identical numerical requirements",
        "reference_template_fits_per_candidate_per_hemisphere": 1, "reference_cross_validation_performed": False,
        "validation_runs_03_04_used_for_selection": True, "unbiased_test_performance": False,
        "final_test_results_or_responses_read": False, "large_arrays_or_maps_saved": False,
        "interpretation": "These are validation tuning scores, not independent generalization estimates. Final-test evaluation is a separate, unexecuted step."}
    shared.write_json(folder / "selection.json", meta)
    return meta


def render_diagnosis(output):
    """One small HTML with inline SVG; reads compact diagnosis files only."""
    import html
    from io import StringIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    folder = output / "diagnosis"
    m = shared.read_json(folder / "summary.json")
    trace = pd.read_csv(folder / "iterations.csv")
    hemis = m["configuration"]["hemispheres"]
    with matplotlib.rc_context({"font.size": 10, "svg.fonttype": "none", "figure.constrained_layout.use": True,
                                "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(3, len(hemis), figsize=(6 * len(hemis), 8), squeeze=False)
        for col, hemi in enumerate(hemis):
            g = trace.loc[trace.hemisphere.eq(hemi)]
            axes[0, col].plot(g.iteration, g.absolute_template_change, ".-", label="Absolute", color="#2166ac")
            axes[0, col].plot(g.iteration, g.relative_template_change, ".--", label="Relative (diagnostic)", color="#c65c12")
            axes[0, col].axhline(m["optimizer"]["tolerance"], color="#777777", ls=":", label="Absolute tolerance")
            axes[0, col].set(title=hemi + " VT · k=0.001", ylabel="Template Frobenius change", yscale="log")
            axes[0, col].legend(frameon=False, fontsize=8)
            axes[1, col].plot(g.iteration, g.objective, ".-", color="#2166ac")
            axes[1, col].set(ylabel="Original penalized objective")
            axes[2, col].plot(g.iteration, g.elapsed_seconds / 60., ".-", color="#2166ac")
            axes[2, col].set(xlabel="Reference iteration", ylabel="Cumulative fit time (minutes)")
            for ax in axes[:, col]: ax.grid(alpha=.2)
        buf = StringIO()
        fig.savefig(buf, format="svg", bbox_inches="tight")
        plt.close(fig)
    svg = buf.getvalue(); svg = svg[svg.index("<svg"):]
    summary = pd.DataFrame(m["hemispheres"])
    fields = ["hemisphere", "reference_status", "behavior", "iterations", "final_absolute_change", "final_relative_change", "reference_fit_seconds", "historical_prefix_matches", "explanation"]
    text = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ProMises convergence diagnosis</title>'
        '<style>body{max-width:1150px;margin:30px auto;padding:0 24px;font:15px/1.5 system-ui;color:#223746}figure{margin:20px 0}svg{width:100%;height:auto}.scroll{overflow:auto}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #ddd}h1,h2{line-height:1.25}</style>'
        '<h1>ProMises convergence at fixed κ=0.001</h1>'
        f'<p>{len(m["reference_ids"])} references · left/right VT separately · cap {m["optimizer"]["max_iterations"]} · original absolute tolerance {m["optimizer"]["tolerance"]} · status: {html.escape(m["status"])}.</p>'
        '<p>The objective, centered/unit-Frobenius input normalization, arithmetic-mean initialization, prior scaling, orthogonal constraints and early stopping are unchanged. Relative change is recorded but does not add a stopping requirement. No validation response or evaluation outcome is opened for this diagnosis.</p>'
        '<figure>' + svg + '</figure><div class="scroll">' + summary.reindex(columns=fields).to_html(index=False, escape=True, float_format=lambda v: f"{v:.5g}") + '</div>'
        '<h2>Reading a nonconverged fit</h2><p>Iteration limit differs from numerical failure. Progressing means the objective/template still improve; plateauing uses five recent steps with normalized objective decrease ≤1e−6 and <5% improvement in template changes. An oscillation flag requires at least two recent two-step relative changes below 25% of one-step changes. These are descriptive heuristics, not automatic changes to tolerances. Inspect the full traces before deciding the next calibration-only action.</p>'
        '<p>Optional validation tuning is enabled only after both reference fits converge under the same requirements. It fits each candidate once using all references, maps validation participants on calibration runs 01–02, and selects κ using validation BSC from runs 03–04. Those scores are tuning scores, not an independent test. Final-test participants remain untouched.</p>'
        '<p><a href="iterations.csv">Per-iteration changes, objective, elapsed time and status</a> · <a href="summary.json">Configuration and provenance</a></p></html>')
    (folder / "report.html").write_text(text)
