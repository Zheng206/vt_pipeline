"""Optional validation-only SRM K selection using frozen caches and metric code."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ._storage import atomic_file
from ._vt_features import identity_hash
from ._cortical_geometry import HEMIS
from ._vt_comparison import evaluate_movies
from ._denoised_experiments import method_transform
from .promises_tuning import signature, read_json, fixed_support, digest

PIPELINE = Path(__file__).resolve().parents[2]
RULE = "mean_participant_mean_hemisphere_pooled_BSC_then_smallest_K"
OWNER = "srm_validation_tuning_v1"


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path) as f: f.write((json.dumps(clean(value), indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, value):
    with atomic_file(Path(path)) as f: f.write(pd.DataFrame(value).to_csv(index=False).encode())


def scope(c, pipeline=PIPELINE):
    if (c["dimensions"] != sorted(set(c["dimensions"])) or not c["dimensions"]
            or any(type(k) is not int or k < 1 for k in c["dimensions"])
            or c["hemispheres"] != ["L", "R"] or c["selection_rule"] != RULE):
        raise ValueError("Use unique ascending K values, separate L/R, and the predefined selection rule")
    for key in ["iterations", "convergence_patience", "expected_references", "expected_validation", "expected_final_test"]:
        if type(c[key]) is not int or c[key] < 1: raise ValueError("Positive integer required: " + key)
    if c["iterations"] <= c["convergence_patience"] or type(c["seed"]) is not int:
        raise ValueError("Seed must be an integer and iterations must exceed convergence patience")
    for key in ["relative_likelihood_tolerance", "likelihood_decrease_tolerance"]:
        if not np.isfinite(c[key]) or c[key] <= 0: raise ValueError("Positive finite tolerance required")
    if "checkpoint_iterations" in c:
        checkpoints = c["checkpoint_iterations"]
        if (not checkpoints or checkpoints != sorted(set(checkpoints))
                or any(type(i) is not int or not 1 <= i <= c["iterations"] for i in checkpoints)
                or checkpoints[-1] != c["iterations"] or c.get("evaluate_unconverged") is not True):
            raise ValueError("Ordered checkpoints ending at the fixed cap and explicit unconverged scoring required")
    run = Path(c["source_run"]).expanduser()
    run = (run if run.is_absolute() else pipeline / run).resolve()
    tag = c["validation_tag"]
    if not tag.startswith("validation_") or Path(tag).name != tag:
        raise ValueError("Only a validation_* source is permitted")
    folder = run / "promises/movie/fraction-1" / tag
    vm = read_json(folder / "vt_manifest.json"); e = vm["configuration"]
    split_path = run / "cache/analysis_split.csv"
    split = pd.read_csv(split_path, dtype=str)
    refs = split.loc[split.split_role.eq("reference"), "participant_id"].tolist()
    ids = split.loc[split.split_role.eq("validation"), "participant_id"].tolist()
    if (split.participant_id.duplicated().any() or not split.session_id.eq("ses-01").all()
            or set(split.split_role) != {"reference", "validation", "final_test"}
            or len(refs) != c["expected_references"] or len(ids) != c["expected_validation"]
            or split.split_role.eq("final_test").sum() != c["expected_final_test"]
            or set(refs) & set(ids) or vm["evaluation_ids"] != ids
            or vm["participant_split"] != "validation" or vm["status"] != "complete"
            or vm["calibration_fraction"] != 1 or e["training_runs"] != ["01", "02"]
            or e["evaluation_runs"] != ["03", "04"] or e["movie_session"] != "ses-01"
            or e["participant_scope"] != "reference_validation_only" or e["conditions"] != ["denoised"]
            or c["seed"] != e["seed"] or not set(c["dimensions"]) <= set(e["srm_dimensions"])
            or c["anatomical_control_method"] not in e["methods"]):
        raise ValueError("Source must match the frozen session-1 fraction-1 reference/validation SRM design")
    if Path(e["cache_dir"]).resolve() != run / "cache" or Path(e["output_dir"]).resolve() != run / "promises":
        raise ValueError("Source configuration paths are stale")
    return {"run": run, "folder": folder, "refs": refs, "ids": ids, "e": e,
            "inputs": [signature(split_path), signature(folder / "vt_manifest.json")]}


def source_for(s, hemi, c):
    cache = s["run"] / "cache/fraction-1" / hemi
    models = s["run"] / "promises/models/fraction-1" / hemi
    cm = read_json(cache / "manifest.json")
    sm = read_json(models / "denoised/srm/manifest.json")
    nm = read_json(models / "denoised/manifest.json")
    em = read_json(s["folder"] / hemi / "manifest.json")
    features = pd.read_csv(cache / "features.csv")
    feature_id = identity_hash(features)
    contract = nm.get("vt_feature_contract", {})
    if (cm["status"] != "complete" or cm["calibration_fraction"] != 1
            or set(features.structure) != {HEMIS[["L", "R"].index(hemi)]}
            or cm["identity_sha256"] != feature_id or sm["feature_identity_sha256"] != feature_id
            or sm["hemisphere"] != cm["hemisphere"] or sm["cache_built_at"] != cm["built_at"]
            or contract.get("built_at") != cm["built_at"] or contract.get("identity_sha256") != feature_id
            or nm["reference_ids"] != s["refs"] or nm["evaluation_ids"] != s["ids"]
            or nm["test_responses_seen_in_fit"]
            or Path(nm["training_cache"]).resolve() != cache / "denoised_training.npz"
            or Path(sm["training_cache"]).resolve() != cache / "denoised_training.npz"
            or sm["reference_ids"] != s["refs"] or sm["evaluation_ids"] != s["ids"]
            or sm["test_data_seen_during_fit"] or sm["seed"] != c["seed"]
            or not set(c["dimensions"]) <= set(sm["dimensions"])
            or em["status"] != "complete" or em["fixed_references"] != s["refs"]
            or em["evaluation_ids"] != s["ids"] or em["final_test_response_arrays_loaded"]
            or not em["maps_frozen_before_evaluation"] or not em["candidate_pairing_asserted"]
            or Path(em["cache_manifest"]).resolve() != cache / "manifest.json"):
        raise ValueError("Cache/model/evaluation provenance differs")
    train = cache / "denoised_training.npz"
    common = np.load(cache / "common_training_valid.npy", allow_pickle=False)
    with np.load(train, allow_pickle=False) as f:
        if (str(f["cache_role"]) != "training_runs_01_02_only" or f["reference_ids"].tolist() != s["refs"]
                or f["evaluation_ids"].tolist() != s["ids"]):
            raise ValueError("Calibration cache role or participant order differs")
        for key in ["feature_id", "structure", "vertex"]:
            if key not in f or not np.array_equal(f[key], features[key].to_numpy()):
                raise ValueError("Calibration vertex order differs from feature contract")
    if common.dtype != bool or common.ndim != 1 or max(c["dimensions"]) > min(int(common.sum()), len(features)):
        raise ValueError("Invalid synchronized calibration clock or infeasible K")
    metrics = pd.read_csv(s["folder"] / hemi / "participant_metrics.csv", dtype={"participant_id": str, "scope": str})
    metrics = metrics.loc[metrics.phase.eq("unseen_movie") & metrics.scope.eq("pooled")
                          & metrics.metric.isin(["BSC", "Frobenius"])].copy()
    if not set(metrics.participant_id) <= set(s["ids"]): raise ValueError("Unexpected query participant")
    paths = [cache / name for name in ["manifest.json", "features.csv", "segments.csv", "common_training_valid.npy",
                                       "denoised_training.npz", "denoised_movies.npz"]]
    paths += [models / "denoised/manifest.json", models / "denoised/srm/manifest.json"]
    paths += [models / f"denoised/PCA_K{k}.npz" for k in c["dimensions"]]
    paths += [models / f"denoised/srm/K{k}.npz" for k in c["dimensions"]]
    paths += [s["folder"] / hemi / name for name in ["manifest.json", "participant_metrics.csv", "shared_candidate_sets.csv", "isc_feature_clips.csv.gz"]]
    return {"cache": cache, "models": models, "historical": sm, "metrics": metrics,
            "minimum": em["minimum_references"], "feature_identity": feature_id,
            "n_features": len(features), "n_calibration_frames": int(common.sum()),
            "common_digest": digest(common), "inputs": [signature(p) for p in paths]}


def launch_worker(request, python, directory, *, on_checkpoint=None):
    request_path = directory / "request.json"
    write_json(request_path, request)
    command = [str(python), "-I", "-B", str(PIPELINE / "analyses/srm_tuning/scripts/worker.py"), str(request_path)]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if on_checkpoint is None:
        subprocess.run(command, check=True, env=env)
    else:
        # The worker pauses at each checkpoint while the main environment scores
        # and removes its maps. Only one temporary map archive exists at a time.
        log_path = directory / "worker.log"
        with log_path.open("w") as log, subprocess.Popen(command, env=env, text=True, stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE, stderr=log) as process:
            try:
                for line in process.stdout:
                    event = json.loads(line)
                    path = Path(event["model_path"]) if event["model_path"] is not None else None
                    if path is not None and path.resolve() != Path(request["model_output"]).resolve():
                        raise ValueError("Worker returned an unexpected model path")
                    on_checkpoint(event["checkpoint"], path, event["mapping_stability"])
                    if path is not None: path.unlink(missing_ok=True)
                    process.stdin.write("continue\n"); process.stdin.flush()
                code = process.wait()
                if code:
                    raise ValueError("SRM worker failed: " + log_path.read_text()[-4000:])
            except BaseException:
                if process.poll() is None: process.terminate()
                raise
    return read_json(request["result_output"])


def environment(python):
    """Version/source inspection without importing BrainIAK or initializing MPI."""
    probe = ('import hashlib, importlib.metadata as m, json, sys; '
             'names=["numpy","scipy","brainiak","mpi4py","scikit-learn"]; '
             'p=m.distribution("brainiak").locate_file("brainiak/funcalign/srm.py"); '
             'print(json.dumps({"python":sys.version,"versions":{n:m.version(n) for n in names},'
             '"brainiak_source_sha256":hashlib.sha256(p.read_bytes()).hexdigest()}))')
    try:
        result = subprocess.run([str(python), "-I", "-B", "-c", probe], check=True, text=True, capture_output=True)
    except subprocess.CalledProcessError as error:
        raise ValueError("SRM environment inspection failed: " + error.stderr.strip()) from error
    return json.loads(result.stdout)


def evaluate_candidate(s, source, hemi, k, model_path):
    method = f"SRM_K{k}"
    support = source.setdefault("fixed_support_cache", {})
    if k not in support: support[k] = fixed_support(s, source, hemi, feature_counts={method: k})
    candidates, features, minimum = support[k]
    with np.load(model_path, allow_pickle=False) as f:
        maps = {sid: f["W_" + sid] for sid in s["refs"] + s["ids"]}
    def apply(x, sid, name, models, condition):
        if sid not in maps: raise ValueError("Protected participant")
        if name == method: return x @ maps[sid]
        if name != f"PCA_K{k}": raise ValueError("Unexpected transformation")
        return method_transform(x, sid, name, models, condition)
    with tempfile.TemporaryDirectory(prefix="vtclip-srm-evaluation-") as tmp:
        destination = Path(tmp) / "metrics"
        evaluate_movies({**s["e"], "methods": [method]}, source["cache"], source["models"], destination,
            s["ids"], minimum, transform=apply, fixed_candidates=candidates, fixed_features=features,
            phases=[("unseen_movie", ["03", "04"])], bsc_and_frobenius=True)
        scores = pd.read_csv(destination / "participant_metrics.csv", dtype={"participant_id": str, "scope": str})
    return scores.loc[scores.scope.eq("pooled") & scores.metric.isin(["BSC", "Frobenius"])].copy()


def participant_records(s, source, hemi, k, scores):
    """Keep PCA-K and full-vertex anatomy distinct, with identical retrieval queries."""
    original = source["metrics"].loc[source["metrics"].method.eq(f"SRM_K{k}")]
    anatomy = source["metrics"].loc[source["metrics"].method.eq(s["anatomical_control_method"])]
    keys = ["participant_id", "metric"]
    for data in [scores, original, anatomy]:
        if len(data) != 2 * len(s["ids"]) or data.duplicated(keys).any():
            raise ValueError("Incomplete or duplicate participant/metric records")
    if not scores.baseline.eq(f"PCA_K{k}").all() or not anatomy.baseline.eq("anatomical").all():
        raise ValueError("Incorrect baseline definition")
    merged = scores.merge(original[keys + ["anat", "n_queries"]], on=keys, suffixes=("", "_old"), validate="one_to_one")
    if (len(merged) != len(scores) or not np.allclose(merged.anat, merged.anat_old, equal_nan=True, rtol=1e-9, atol=1e-10)
            or not np.allclose(merged.n_queries, merged.n_queries_old, equal_nan=True)):
        raise ValueError("PCA baseline or original query eligibility changed")
    merged = merged.merge(anatomy[keys + ["anat", "n_queries"]], on=keys,
                          suffixes=("", "_anatomy"), validate="one_to_one")
    if len(merged) != 2 * len(s["ids"]) or set(merged.participant_id) != set(s["ids"]):
        raise ValueError("Unmatched validation participants")
    bsc = merged.metric.eq("BSC")
    if not np.array_equal(merged.loc[bsc, "n_queries"], merged.loc[bsc, "n_queries_anatomy"]):
        raise ValueError("Anatomical/SRM retrieval query counts differ")
    merged = merged.rename(columns={"functional": "SRM", "anat": "PCA", "anat_anatomy": "anatomical"})
    merged["gain_over_anatomical"] = merged.SRM - merged.anatomical
    merged["gain_over_PCA"] = merged.SRM - merged.PCA
    return clean(merged.assign(hemisphere=hemi, K=k)[keys + ["hemisphere", "K", "SRM", "PCA", "anatomical",
        "gain_over_anatomical", "gain_over_PCA", "n_queries"]].to_dict("records"))


def select(c, ids, cases, participants):
    scores = pd.DataFrame(participants)
    summaries = []
    for k in c["dimensions"]:
        fits = [r for r in cases if r["K"] == k]
        ok = (len(fits) == len(c["hemispheres"]) and all(r.get("converged") and r["status"] == "scored" for r in fits))
        if c.get("checkpoint_iterations"):
            ok = ok and all(r.get("iteration") == c["iterations"] for r in fits)
        value = None
        complete = False
        if not scores.empty:
            g = scores.loc[scores.K.eq(k) & scores.metric.eq("BSC")]
            if c.get("checkpoint_iterations"): g = g.loc[g.iteration.eq(c["iterations"])]
            expected = {(sid, h) for sid in ids for h in c["hemispheres"]}
            complete = (len(g) == len(expected) and set(zip(g.participant_id, g.hemisphere)) == expected
                  and np.isfinite(g[["SRM", "PCA", "anatomical"]].to_numpy(dtype=float)).all())
            if complete: value = float(g.groupby("participant_id").SRM.mean().mean())
        summaries.append({"K": k, "selection_eligible": bool(ok and complete), "validation_BSC": value,
                          "n_participants": len(ids) if complete else 0})
    eligible = [r for r in summaries if r["selection_eligible"]]
    chosen = sorted(eligible, key=lambda r: (-r["validation_BSC"], r["K"]))[0]["K"] if eligible else None
    return chosen, summaries


def score_fit(s, source, hemi, k, qc, model_path, *, iteration=None):
    """Score every valid checkpoint; convergence controls selection, not reporting."""
    qc = dict(qc)
    qc["fit_status"] = qc["status"]
    records = []
    if qc.get("numerically_valid", qc["converged"]):
        started = time.perf_counter()
        try:
            if qc["historical_model_exact_match"]:
                scores = source["metrics"].loc[source["metrics"].method.eq(f"SRM_K{k}")].copy()
                qc["evaluation_source"] = "historical_scores_after_exact_model_replay"
            else:
                if model_path is None: raise ValueError("Numerically valid checkpoint has no maps")
                with threadpool_limits(limits=1):
                    scores = evaluate_candidate(s, source, hemi, k, model_path)
                qc["evaluation_source"] = "existing_evaluator_frozen_candidates_and_features"
            records = participant_records(s, source, hemi, k, scores)
            qc["status"] = "scored" if qc["converged"] else "scored_unconverged"
        except (ValueError, AssertionError, np.linalg.LinAlgError) as error:
            qc.update(status="evaluation_failure", error=str(error))
        qc["evaluation_seconds"] = time.perf_counter() - started
    qc["hemisphere"] = hemi
    if iteration is not None:
        qc["iteration"] = iteration
        records = [{**r, "iteration": iteration, "diagnostic_converged": qc["converged"]} for r in records]
    return {"qc": qc, "participants": records}


def run_checkpoints(c, s, source, hemi, k, request, python, directory, output, progress, key):
    previous = progress.get(key, {})
    entry = {"running": True, "qc": {"K": k, "hemisphere": hemi, "converged": False,
             "status": "running", "trace": []}, "participants": [],
             "checkpoints": previous.get("checkpoints", []), "mapping_stability": []}
    progress[key] = entry
    seen = []
    def checkpoint(qc, model_path, changes):
        iteration = qc["iteration"]
        if qc["K"] != k or iteration != c["checkpoint_iterations"][len(seen)]:
            raise ValueError("Unexpected checkpoint order or K")
        seen.append(iteration)
        old = next((r for r in entry["checkpoints"] if r["qc"]["iteration"] == iteration), None)
        if old is None:
            scored = score_fit(s, source, hemi, k, qc, model_path, iteration=iteration)
            entry["checkpoints"].append(scored)
        else:
            # Partial-case restart replays EM but reuses completed validation
            # evaluations only when the deterministic likelihood prefix agrees.
            if [r["log_likelihood"] for r in old["qc"]["trace"]] != [r["log_likelihood"] for r in qc["trace"]]:
                raise ValueError("Replayed checkpoint likelihood differs")
            scored = old
        entry["mapping_stability"] += [{"hemisphere": hemi, "K": k, **r} for r in changes]
        if iteration == c["iterations"]:
            entry["qc"], entry["participants"] = scored["qc"], scored["participants"]
        write_json(output / "progress.json", progress)
        print(f"  checkpoint {iteration}: {scored['qc']['status']}; diagnostic convergence={qc['converged']}", flush=True)
    request.update(checkpoint_iterations=c["checkpoint_iterations"], evaluate_unconverged=True,
                   historical_iterations=source["historical"]["n_iter"], historical_seed=source["historical"]["seed"])
    try:
        final = launch_worker(request, python, directory, on_checkpoint=checkpoint)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        final = {"K": k, "converged": False, "numerically_valid": False, "status": "worker_failure",
                 "error": str(error), "trace": [], "iterations_requested": c["iterations"]}
    if seen != c["checkpoint_iterations"] or not final.get("numerically_valid"):
        entry["qc"] = {**final, "K": k, "hemisphere": hemi, "converged": False}
        entry["participants"] = []
    else:
        entry["qc"].update({name: final[name] for name in ["runtime_seconds", "model_fitting_seconds", "trace"] if name in final})
    entry["running"] = False
    write_json(output / "progress.json", progress)


def run(c, output, python, *, pipeline=PIPELINE):
    s = scope(c, pipeline)
    s["anatomical_control_method"] = c["anatomical_control_method"]
    sources = {h: source_for(s, h, c) for h in c["hemispheres"]}
    if len({v["common_digest"] for v in sources.values()}) != 1:
        raise ValueError("Left/right calibration frame eligibility differs")
    output = Path(output).expanduser().resolve()
    # Do not resolve the venv executable symlink: that would leave its environment.
    python = Path(os.path.abspath(Path(python).expanduser()))
    if output.is_relative_to(s["run"]) or s["run"].is_relative_to(output):
        raise ValueError("Use a separate experiment directory outside historical outputs")
    code = [Path(__file__), Path(__file__).with_name("_srm.py"), Path(__file__).with_name("_srm_diagnostics.py"),
            Path(__file__).with_name("_vt_comparison.py"), Path(__file__).with_name("_movie_isc_bsc.py"),
            Path(__file__).with_name("_movie_alignment_base.py"), Path(__file__).with_name("_vt_features.py"),
            Path(__file__).with_name("_denoised_experiments.py"), Path(__file__).with_name("promises_tuning.py"),
            PIPELINE / "analyses/srm_tuning/scripts/worker.py"]
    inputs = s["inputs"] + [p for source in sources.values() for p in source["inputs"]]
    identity = {"analysis": OWNER, "configuration": c, "inputs": inputs, "code": [signature(p) for p in code],
                "srm_python": str(python), "reference_ids": s["refs"], "validation_ids": s["ids"]}
    marker = output / "workflow.json"
    if output.exists() and any(output.iterdir()):
        if not marker.is_file() or {k: v for k, v in read_json(marker).items() if k != "software_environment"} != identity:
            raise ValueError("Destination is unowned or settings/source/code changed; use a new output directory")
    identity["software_environment"] = environment(python)
    if marker.is_file() and read_json(marker) != identity:
        raise ValueError("SRM software environment changed; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    write_json(marker, identity)
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {}
    for hemi, source in sources.items():
        for k in c["dimensions"]:
            key = f"{hemi}|{k}"
            if key in progress and not progress[key].get("running"): continue
            print(f"SRM diagnostic fit: {hemi} VT, K={k}, reference={len(s['refs'])}, validation={len(s['ids'])}", flush=True)
            with tempfile.TemporaryDirectory(prefix="vtclip-srm-tuning-") as tmp:
                directory = Path(tmp)
                request = {key: c[key] for key in ["iterations", "seed", "relative_likelihood_tolerance",
                                                    "convergence_patience", "likelihood_decrease_tolerance"]}
                request.update(K=k, training_cache=str(source["cache"] / "denoised_training.npz"),
                    expected_shape=[source["n_features"], source["n_calibration_frames"]],
                    reference_ids=s["refs"], validation_ids=s["ids"], model_output=str(directory / "model.npz"),
                    result_output=str(directory / "qc.json"), historical_model=str(source["models"] / f"denoised/srm/K{k}.npz"),
                    historical_settings_match=source["historical"]["n_iter"] == c["iterations"] and source["historical"]["seed"] == c["seed"])
                if c.get("checkpoint_iterations"):
                    run_checkpoints(c, s, source, hemi, k, request, python, directory, output, progress, key)
                else:
                    try:
                        qc = launch_worker(request, python, directory)
                    except (OSError, subprocess.CalledProcessError) as error:
                        qc = {"K": k, "converged": False, "trace": [], "status": "worker_failure",
                              "error": str(error), "iterations_requested": c["iterations"], "iterations_completed": 0}
                    progress[key] = score_fit(s, source, hemi, k, qc, directory / "model.npz")
                    write_json(progress_path, progress)
            summarize(c, s, sources, output, progress)
    for old in inputs:
        if signature(old["path"]) != old: raise ValueError("Source changed during tuning: " + old["path"])
    result = summarize(c, s, sources, output, progress, finalize=True)
    render(output)
    return result


def comparison_rows(participants, *, checkpoints=False):
    summary = []
    if participants:
        keys = (["iteration"] if checkpoints else []) + ["hemisphere", "K", "metric"]
        for group, g in pd.DataFrame(participants).groupby(keys):
            good = g.loc[np.isfinite(g[["SRM", "PCA", "anatomical"]].to_numpy(dtype=float)).all(axis=1)]
            summary.append({**dict(zip(keys, group)), "n_participants": len(good),
                **{name + "_mean": float(good[name].mean()) for name in ["SRM", "PCA", "anatomical", "gain_over_anatomical", "gain_over_PCA"]},
                "SD_participant_gain_over_anatomical": float(good.gain_over_anatomical.std()),
                **({"diagnostic_converged": bool(g.diagnostic_converged.all())} if checkpoints else {})})
    return summary


def checkpoint_tables(c, progress, output):
    entries = [cp for entry in progress.values() for cp in entry.get("checkpoints", [])]
    participants = [r for cp in entries for r in cp["participants"]]
    write_csv(output / "checkpoint_metrics.csv", participants)
    write_csv(output / "checkpoint_qc.csv", [{key: value for key, value in cp["qc"].items() if key != "trace"} for cp in entries])
    write_csv(output / "checkpoint_comparison.csv", comparison_rows(participants, checkpoints=True))
    write_csv(output / "mapping_stability.csv", [r for entry in progress.values() for r in entry.get("mapping_stability", [])])
    stability = []
    if participants:
        data = pd.DataFrame(participants)
        data = data.loc[data.metric.eq("BSC")]
        data["SRM"] = pd.to_numeric(data.SRM, errors="coerce")
        checkpoints = c["checkpoint_iterations"]
        pairs = list(zip(checkpoints[:-1], checkpoints[1:]))
        pairs += [(checkpoints[0], n) for n in checkpoints[2:]]
        for start, stop in pairs:
            a, b = data.loc[data.iteration.eq(start)], data.loc[data.iteration.eq(stop)]
            keys = ["participant_id", "hemisphere", "K"]
            paired = a.merge(b, on=keys, suffixes=("_from", "_to"), validate="one_to_one", how="outer", indicator=True)
            for row in paired.to_dict("records"):
                valid = row["_merge"] == "both" and np.isfinite([row["SRM_from"], row["SRM_to"]]).all()
                stability.append({**{key: row[key] for key in keys}, "iteration_from": start, "iteration_to": stop,
                    "matched": bool(valid), "BSC_from": row["SRM_from"], "BSC_to": row["SRM_to"],
                    "delta_BSC": row["SRM_to"] - row["SRM_from"] if valid else None})
    write_csv(output / "bsc_stability.csv", stability)


def summarize(c, s, sources, output, progress, *, finalize=False):
    cases = [v["qc"] for v in progress.values()]
    participants = [row for v in progress.values() for row in v["participants"]]
    selected, selection_rows = select(c, s["ids"], cases, participants)
    complete = len(cases) == len(c["dimensions"]) * len(c["hemispheres"]) and not any(v.get("running") for v in progress.values())
    # Do not publish a frozen choice during a partial run.
    if not complete or not finalize: selected = None
    summary = comparison_rows(participants)
    if c.get("checkpoint_iterations"):
        for row in summary:
            fit = next(q for q in cases if q["hemisphere"] == row["hemisphere"] and q["K"] == row["K"])
            row.update(iteration=c["iterations"], diagnostic_converged=fit["converged"], fit_status=fit["status"])
    write_csv(output / "participant_metrics.csv", participants)
    write_csv(output / "comparison.csv", summary)
    write_csv(output / "selection.csv", selection_rows)
    write_csv(output / "fit_qc.csv", [{k: v for k, v in r.items() if k != "trace"} for r in cases])
    write_csv(output / "convergence.csv", [{"hemisphere": r["hemisphere"], "K": r["K"], **t} for r in cases for t in r["trace"]])
    if c.get("checkpoint_iterations"): checkpoint_tables(c, progress, output)
    result = {"status": "incomplete" if not complete else "no_eligible_K" if selected is None else
              "selected_with_excluded_candidates" if not all(r["selection_eligible"] for r in selection_rows) else "selected",
              "selected_K": selected, "selection_rule": RULE, "candidates": selection_rows,
              "validation_used_for_selection": True, "final_test_results_or_responses_read": False}
    if c.get("checkpoint_iterations"):
        result.update(selection_iteration=c["iterations"], checkpoint_iterations_are_diagnostics_only=True)
    write_json(output / "selection.json", result)
    if selected is not None and finalize:
        frozen = {"status": "frozen_for_future_independent_final_test", "selected_K": selected,
            "selected_at_UTC": (read_json(output / "frozen_srm_configuration.json")["selected_at_UTC"]
                                if (output / "frozen_srm_configuration.json").is_file()
                                else datetime.now(timezone.utc).isoformat()), "selection": result,
            "implementation": "brainiak.funcalign.srm.SRM (probabilistic; official initialization and updates)",
            "fitting": {key: c[key] for key in ["iterations", "seed", "relative_likelihood_tolerance", "convergence_patience", "likelihood_decrease_tolerance"]},
            "hemispheres": c["hemispheres"], "calibration_fraction": 1., "session": "ses-01",
            "calibration_runs": ["01", "02"], "unseen_evaluation_runs": ["03", "04"],
            "reference_ids": s["refs"], "validation_ids_used_for_selection": s["ids"],
            "final_test": {"role": "final_test", "count": c["expected_final_test"],
                           "split_table": signature(s["run"] / "cache/analysis_split.csv"), "accessed": False},
            "reference_policy": "Keep reference40 fixed; do not add validation participants or reselect K",
            "future_final_test_policy": "Fit only the locked reference40 on runs01-02 with these settings; fit final-test query maps using their calibration only. Freeze maps before runs03-04. Reuse original reference feature set; do not rebuild reference normalization/common clock using final-test data.",
            "preprocessing_and_evaluation": s["e"],
            "baseline": "reference-only anatomical PCA with selected K; full-vertex anatomical scores reported separately",
            "application": "X @ W; no subtraction of BrainIAK mu at movie application, matching current pipeline",
            "BSC": {"window_frames": 39, "candidate_policy": "existing frozen joint candidate/query sets",
                    "minimum_references": {h: v["minimum"] for h, v in sources.items()}},
            "features": {h: {key: v[key] for key in ["feature_identity", "n_features", "n_calibration_frames", "common_digest"]} for h, v in sources.items()},
            "fit_provenance": [{k: v for k, v in r.items() if k != "trace"} for r in cases if r["K"] == selected],
            "workflow_identity": read_json(output / "workflow.json"),
            "validation_performance_is_unbiased_test_estimate": False}
        if c.get("checkpoint_iterations"):
            frozen.update(selection_iteration=c["iterations"], checkpoint_iterations=c["checkpoint_iterations"],
                          checkpoint_policy="Only the fixed final iteration selects K; earlier iterations assess stability",
                          fitting_iteration_policy=f"Exactly {c['iterations']} EM iterations; no diagnostic early stop")
            frozen["historical_source_configuration"] = frozen["preprocessing_and_evaluation"]
            frozen["preprocessing_and_evaluation"] = {**s["e"], "srm_iterations": c["iterations"],
                "srm_dimensions": [selected], "methods": [f"SRM_K{selected}"]}
        write_json(output / "frozen_srm_configuration.json", frozen)
    return result


def render(output):
    """Report from compact files only, without touching models or response arrays."""
    import html
    from io import StringIO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    meta = read_json(output / "workflow.json"); c = meta["configuration"]
    progress = read_json(output / "progress.json")
    result = read_json(output / "selection.json")
    rows = [v["qc"] for v in progress.values()]
    def read_table(name):
        try: return pd.read_csv(output / name)
        except pd.errors.EmptyDataError: return pd.DataFrame()
    comparison = read_table("comparison.csv")
    def table(data):
        return '<div class="scroll">' + pd.DataFrame(data).to_html(index=False, escape=True, na_rep="unavailable", float_format=lambda x: f"{x:.5g}") + '</div>'
    def figure(fig):
        buffer = StringIO(); fig.savefig(buffer, format="svg", bbox_inches="tight"); plt.close(fig)
        svg = buffer.getvalue(); return '<figure>' + svg[svg.index('<svg'):] + '</figure>'
    body, extra = [], ""
    with matplotlib.rc_context({"font.size": 10, "svg.fonttype": "none", "figure.constrained_layout.use": True,
                               "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), squeeze=False)
        for ax, hemi in zip(axes[0], c["hemispheres"]):
            if not comparison.empty:
                g = comparison.loc[comparison.hemisphere.eq(hemi) & comparison.metric.eq("BSC")].set_index("K").reindex(c["dimensions"])
                for field, label, color in [("SRM_mean", "SRM", "#2166ac"), ("PCA_mean", "PCA-K", "#c65c12"), ("anatomical_mean", "Anatomical", "#555555")]:
                    ax.plot(g.index, g[field], "o-", color=color, label=label)
                if c.get("checkpoint_iterations"):
                    bad = g.loc[g.diagnostic_converged.eq(False)]
                    ax.scatter(bad.index, bad.SRM_mean, marker="x", color="#b2182b", s=70, zorder=4, label="SRM unconverged")
            ax.set(title=hemi + " VT", xlabel="SRM dimensionality K", ylabel="Mean participant validation BSC", ylim=(0, 1.02), xticks=c["dimensions"])
            ax.grid(alpha=.2)
            if ax.lines: ax.legend(frameon=False)
            if result["selected_K"] is not None: ax.axvline(result["selected_K"], color="#777777", ls=":")
        body.append(figure(fig))
        nrows = 2 if c.get("checkpoint_iterations") else 1
        fig, axes = plt.subplots(nrows, 2, figsize=(11, 3.5 * nrows), squeeze=False, sharex="col")
        for col, hemi in enumerate(c["hemispheres"]):
            ax = axes[-1, col]
            for row in rows:
                if row["hemisphere"] != hemi: continue
                trace = pd.DataFrame(row["trace"])
                if len(trace) > 1:
                    ax.plot(trace.iteration, np.abs(trace.relative_likelihood_change), ".-", label=f"K={row['K']}",
                            color=plt.get_cmap("tab10")(c["dimensions"].index(row["K"])))
                    if nrows == 2:
                        axes[0, col].plot(trace.iteration, trace.log_likelihood, "-", label=f"K={row['K']}",
                                          color=plt.get_cmap("tab10")(c["dimensions"].index(row["K"])))
            ax.axhline(c["relative_likelihood_tolerance"], color="#777777", ls=":")
            ax.set(title=hemi + " VT · calibration fit", xlabel="EM iteration", ylabel="Absolute relative likelihood change")
            ax.set_yscale("symlog", linthresh=1e-9)
            if ax.lines and len(ax.lines) > 1: ax.legend(frameon=False, fontsize=8)
            ax.grid(alpha=.2)
            if nrows == 2:
                axes[0, col].set(title=hemi + " VT · calibration likelihood", ylabel="Log likelihood (library convention)")
                axes[0, col].grid(alpha=.2)
                for axis in axes[:, col]:
                    for n in c["checkpoint_iterations"]: axis.axvline(n, color="#cccccc", lw=.7, ls=":")
        body.append('<h2>Convergence diagnostics</h2>' + figure(fig))
        if c.get("checkpoint_iterations"):
            extra = checkpoint_report_blocks(output, c, figure, table, plt)
    qc = [{k: v for k, v in row.items() if k not in {"trace", "MPI", "source_sha256", "checkpoint_summaries", "mapping_stability"}} for row in rows]
    document = '<!doctype html><html><head><meta charset="utf-8"><title>SRM validation tuning</title><style>' \
        'body{font:16px/1.55 system-ui,sans-serif;max-width:1200px;margin:36px auto;padding:0 24px;color:#222}h1,h2{line-height:1.3;margin:1.5em 0 .7em}figure{margin:24px 0 36px}svg{width:100%;height:auto;display:block}.scroll{overflow:auto;margin:20px 0 32px}table{border-collapse:collapse;font-size:13px}th,td{padding:7px 10px;border-bottom:1px solid #ddd;text-align:left}code{overflow-wrap:anywhere}</style></head><body>'
    document += '<h1>SRM dimensionality selection on validation movies</h1>'
    document += f'<p>{len(meta["reference_ids"])} fixed references · {len(meta["validation_ids"])} validation participants · separate left/right VT · calibration fraction 1.0.</p>'
    document += '<p><strong>Status: ' + html.escape(result["status"]) + '; selected K: ' + str(result["selected_K"]) + '</strong>.</p>'
    document += '<p>Calibration: Session 1 runs 01–02. Selection: unseen validation movies in runs 03–04. Final-test responses/results are untouched. Primary selection averages each participant’s pooled BSC equally over hemispheres, then equally over participants. Exact ties choose the smaller K. Frobenius never selects K. All participants and both converged hemispheres are required.</p>'
    if c.get("checkpoint_iterations"):
        document += f'<p><strong>Primary selection uses iteration {c["iterations"]} only.</strong> All numerically valid checkpoints are scored, including unconverged fits. Red crosses mark unconverged final fits; they are descriptive and ineligible for selection. Earlier checkpoint scores do not select K, iteration count or stopping tolerance.</p>'
    labels = {"hemisphere": "VT", "metric": "Metric", "n_participants": "N", "SRM_mean": "SRM",
              "PCA_mean": "PCA-K", "anatomical_mean": "Anatomical", "gain_over_anatomical_mean": "SRM − anatomy",
              "gain_over_PCA_mean": "SRM − PCA-K", "SD_participant_gain_over_anatomical": "Participant SD (gain)"}
    document += body[0] + '<h2>Validation comparison</h2>' + table(comparison.rename(columns=labels))
    document += '<p>PCA-K is the existing shared reference-only anatomical PCA projection, not a participant-specific PCA fit. Anatomy uses the original full vertex representation on the same frozen retrieval queries. Gains are paired within participant; hemisphere rows are repeated measurements, not independent participants. The reported SD describes participant variation, not a confidence interval. Validation scores after selection are optimistic and are not independent test results.</p>'
    document += '<h2>Prespecified selection</h2>' + table(result["candidates"])
    document += body[1] + f'<p>Official BrainIAK runs exactly {c["iterations"]} iterations with seed {c["seed"]}; it does not expose an early-stopping convergence flag. Here convergence requires the last {c["convergence_patience"]} relative likelihood changes to have magnitude ≤ {c["relative_likelihood_tolerance"]}, with no relative decrease exceeding {c["likelihood_decrease_tolerance"]} anywhere. This is an explicit operational diagnostic, not proof of a global optimum. The library likelihood observes iteration-start/E-step parameters. Normalization, initialization and EM updates are unchanged. No tolerance is relaxed automatically.</p>'
    document += '<p>Historical fits lack traces: a single diagnostic replay is necessary to certify each K. Historical evaluation scores are reused only after exact equality of maps and fitted parameters. Otherwise the original evaluator runs with original candidates, PCA projections and feature eligibility; any support change fails explicitly. Reconstruction is mean reference ||X−mu−WS||² / ||X−mu||² on calibration data, and is not a validation objective.</p>' + table(qc)
    document += extra
    if result["selected_K"] is not None:
        document += '<h2>Frozen configuration</h2><p><a href="frozen_srm_configuration.json">frozen_srm_configuration.json</a> records K, fitting settings, convergence rules, seed, participant roles, feature/cache identities and evaluation definitions. Future evaluation must retain reference40 and map final-test queries using calibration only; do not add validation participants to the reference fit or reselect K.</p>'
    else:
        document += '<p>No frozen configuration is published without an eligible K after all candidates finish. Inspect failures; if more iterations are required, choose a new common cap before looking at further validation scores, use a new configuration/output directory, and apply it identically to all K and hemispheres. Do not relax tolerance based on predictive performance.</p>'
    document += '<p>No permanent imaging arrays or grid models are created. Completed compact results support restart; only one temporary candidate model is held on disk at a time.</p></body></html>'
    with atomic_file(output / "report.html") as stream: stream.write(document.encode())


def checkpoint_report_blocks(output, c, figure, table, plt):
    def read(name):
        try: return pd.read_csv(output / name)
        except pd.errors.EmptyDataError: return pd.DataFrame()
    checkpoints = c["checkpoint_iterations"]
    first = checkpoints[0]
    bsc, maps = read("bsc_stability.csv"), read("mapping_stability.csv")
    body = '<h2>Iteration stability: descriptive validation results</h2>'
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, hemi in zip(axes, c["hemispheres"]):
        for j, k in enumerate(c["dimensions"]):
            if bsc.empty: continue
            g = bsc.loc[bsc.hemisphere.eq(hemi) & bsc.K.eq(k) & bsc.iteration_from.eq(first)]
            if g.empty: continue
            means = g.groupby("iteration_to").delta_BSC.mean().reindex(checkpoints[1:])
            baseline = 0. if np.isfinite(g.BSC_from).any() else np.nan
            ax.plot(checkpoints, [baseline] + means.tolist(), "o-", color=plt.get_cmap("tab10")(j), label=f"K={k}")
        ax.axhline(0., color="#777777", lw=.7)
        ax.set(title=hemi + " VT", xlabel="EM iteration", ylabel=f"Mean paired Δ BSC vs iteration {first}", xticks=checkpoints)
        ax.grid(alpha=.2)
        if ax.lines and len(ax.lines) > 1: ax.legend(frameon=False, fontsize=8)
    body += figure(fig)
    body += '<p>Changes pair the same validation participants and frozen retrieval support. Overlapping movies, hemispheres and checkpoint scores are repeated observations, not independent replicates. No uncertainty interval or significance claim is inferred from the number of checkpoints.</p>'
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, hemi in zip(axes, c["hemispheres"]):
        for j, k in enumerate(c["dimensions"]):
            if maps.empty: continue
            g = maps.loc[maps.hemisphere.eq(hemi) & maps.K.eq(k) & maps.iteration_from.eq(first) & maps.split_role.eq("validation")]
            if g.empty: continue
            means = g.groupby("iteration_to").gauge_aligned_map_change.mean().reindex(checkpoints[1:])
            ax.plot(checkpoints, [0.] + means.tolist(), "o-", color=plt.get_cmap("tab10")(j), label=f"K={k}")
        ax.set(title=hemi + " VT · validation maps", xlabel="EM iteration", ylabel=f"Mean gauge-aligned map change vs {first}", xticks=checkpoints)
        ax.grid(alpha=.2)
        if ax.lines: ax.legend(frameon=False, fontsize=8)
    body += figure(fig)
    body += '<p>SRM latent coordinates have rotational freedom. Raw changes ||Wlater−Wearly||F/√K and gauge-aligned changes ||Wlater Q−Wearly||F/√K are both saved. One common Q is estimated using the reference maps only; it is used for diagnostics and never changes fitting or scoring maps. Subspace distance √(1−||Wearly.T Wlater||F²/K) is also saved, without forming large vertex-by-vertex projectors. Plots show mean validation-map changes; CSV summaries include reference maps separately.</p>'
    if not maps.empty:
        summary = maps.groupby(["hemisphere", "K", "split_role", "iteration_from", "iteration_to"]).agg(
            n_participants=("participant_id", "size"), raw_change=("raw_map_change", "mean"),
            aligned_change=("gauge_aligned_map_change", "mean"), subspace_change=("subspace_change", "mean")).reset_index()
        body += '<details><summary>Mapping stability by participant role</summary>' + table(summary) + '</details>'
    diagnostics = read("checkpoint_qc.csv")
    cols = ["hemisphere", "K", "iteration", "numerically_valid", "converged", "status", "log_likelihood", "final_relative_likelihood_change",
            "mean_reference_relative_reconstruction_sse", "maximum_column_orthogonality_error", "model_fitting_seconds", "error"]
    body += '<h2>Checkpoint diagnostics</h2>' + table(diagnostics.reindex(columns=cols))
    body += '<p>All candidates run the full fixed iteration count even if the diagnostic criterion was met earlier. Likelihood rows use BrainIAK’s iteration-start/E-step convention; checkpoint maps are the outputs after that iteration’s M-step, verified against independent fixed-length fits. Fit timing excludes checkpoint evaluation pauses. Total worker runtime includes those pauses.</p>'
    body += '<details><summary>Checkpoint BSC and secondary Frobenius comparisons</summary>' + table(read("checkpoint_comparison.csv")) + '</details>'
    body += '<details><summary>Participant-level paired final-iteration gains</summary>' + table(read("participant_metrics.csv")) + '</details>'
    body += '<p>Compact tables: <a href="checkpoint_metrics.csv">checkpoint participant metrics</a>, <a href="bsc_stability.csv">paired BSC changes</a>, <a href="mapping_stability.csv">participant mapping changes</a>. Checkpoint failures or unmatched outcomes remain explicit; missing scores are never treated as zero or stable.</p>'
    return body
