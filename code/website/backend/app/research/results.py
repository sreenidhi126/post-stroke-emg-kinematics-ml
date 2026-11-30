"""Read-only access to research_results/ for the API, plus model inference
on uploaded recordings with a leakage guard."""

import json
from pathlib import Path

import numpy as np

from app import config

RESULTS_DIR = config.BACKEND_DIR / "research_results"
_cache = {}


def _load(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _cache.get(name)
    if hit and hit[0] == mtime:
        return hit[1]
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    _cache[name] = (mtime, data)
    return data


def models():
    return _load("model_results.json")


def stats():
    return _load("group_statistics.json")


def status():
    m, s = models(), stats()
    return {"models_trained": m is not None, "stats_available": s is not None,
            "run": m.get("run") if m else None,
            "message": None if m else "Model not trained yet. Run: python scripts/run_research.py"}


def stats_scope(scope):
    s = stats()
    if s is None:
        return None
    scope = str(scope)
    return {"scope": scope, "summary": s["summary"].get(scope),
            "table": [r for r in s["table"] if r["scope"] == scope],
            "participant_values": s["participant_values"].get(scope),
            "frequency_summary": s["frequency_summary"], "method": s["method"]}


def summary():
    """Compact numbers for the dashboard and movement cards."""
    m, s = models(), stats()
    out = {"status": status()}
    if s:
        out["stats"] = {k: {kk: v[kk] for kk in ["emg_significant", "emg_tests", "kin_significant", "kin_tests",
                                                 "emg_p05_uncorrected", "kin_p05_uncorrected",
                                                 "emg_median_abs_delta", "kin_median_abs_delta", "families"]}
                        for k, v in s["summary"].items()}
        out["frequency_summary"] = s["frequency_summary"]
    if m:
        out["models"] = {
            "split": m["split"], "comparison": {k: v for k, v in m["comparison"].items()},
            "modes": {mod: {k: v[k] for k in ("label", "selected_algorithm", "algorithm_label", "threshold",
                                              "training_cv", "test")}
                      for mod, v in m["modes"].items()},
        }
    return out


# ---------------- inference on uploaded recordings ----------------

MODE_COLUMNS = {"emg": config.emg_feature_columns(), "kin": config.kin_feature_columns(),
                "combined": config.emg_feature_columns() + config.kin_feature_columns()}


def _model(mod):
    import joblib
    key = f"model::{mod}"
    path = RESULTS_DIR / "models" / f"{mod}.joblib"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    hit = _cache.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    mdl = joblib.load(path)
    _cache[key] = (mtime, mdl)
    return mdl


def origin_of(participant_id, group_collection):
    """Is this upload a fair test? Returns (status, message)."""
    m = models()
    if m is None:
        return "not_trained", "Model not trained yet. Run: python scripts/run_research.py"
    sp = m["split"]
    if str(participant_id).upper().startswith("DEMO_"):
        return "demo", ("Synthetic demo data: session 1 is a held-out test patient's real trials, the follow-up "
                        "session was generated artificially to test this page. It is not a real patient's progress.")
    if group_collection == "DataULdom" or participant_id in sp["train_healthy"]:
        return "healthy", ("Healthy participants are used only for training and for the healthy vs stroke comparison, "
                           "not for testing, so no task verdict is given.")
    if group_collection == "DataULnonpleg":
        return "nonaffected", ("This is the non-affected arm. The models were built for the affected arm only, "
                               "so no task verdict is given.")
    if participant_id in sp["train_stroke"]:
        return "trained", (f"{participant_id} was used to train the model, so its result would not be a fair test "
                           f"and is not shown. Test patients: {', '.join(sp['test_stroke'])}, or a new patient.")
    if participant_id in sp["test_stroke"]:
        return "held_out", f"{participant_id} is one of the stroke patients kept aside for testing."
    if participant_id in sp.get("set_aside_stroke", []):
        return "held_out", (f"{participant_id} was removed from training (never seen by the model) and is not part of the "
                            "3-patient comparison, so it works like a new patient.")
    return "external", ("New patient (not in the project dataset). Results assume the same sensors, placement, "
                        "protocol and preprocessing.")


def _task_medians():
    path = RESULTS_DIR / "models" / "task_medians.json"
    if not path.exists():
        return {}
    hit = _cache.get("task_medians")
    if hit and hit[0] == path.stat().st_mtime:
        return hit[1]
    med = json.loads(path.read_text(encoding="utf-8"))
    _cache["task_medians"] = (path.stat().st_mtime, med)
    return med


def predict_trials(trials, thresholds=None):
    """Stroke-probability per trial for each mode. thresholds: optional {mode: value}.
    Missing values: same person + task first, then the training median for that task."""
    from app.research import missing
    m = models()
    raw = trials.reset_index(drop=True)
    cov_src = raw
    f1_df, f1 = missing.fill_same_person_task(raw)
    trials, f2 = missing.fill_task_median(f1_df, _task_medians())
    out = {"_filled": {"same_person": f1.any(axis=1).to_numpy(), "task_median": f2.any(axis=1).to_numpy()}}
    for mod, cols in MODE_COLUMNS.items():
        mdl = _model(mod)
        if mdl is None:
            out[mod] = {"status": "model_file_missing"}
            continue
        X = trials.reindex(columns=cols).astype(float)
        cov = np.isfinite(cov_src.reindex(columns=cols).astype(float).to_numpy()).mean(axis=1)
        usable = cov >= config.MIN_FEATURE_COVERAGE
        prob = np.full(len(X), np.nan)
        if usable.any():
            prob[usable] = mdl.predict_proba(X[usable])[:, 1]
        thr = float((thresholds or {}).get(mod, m["modes"][mod]["threshold"]))
        out[mod] = {"status": "ok", "threshold": thr, "prob": prob, "usable": usable,
                    "algorithm_label": m["modes"][mod]["algorithm_label"]}
    return out


def task_verdicts(trials, thresholds=None):
    """Per task and mode: median probability and verdict for one session."""
    pr = predict_trials(trials, thresholds)
    fl = pr.pop("_filled")
    tasks = trials["TaskIndex"].to_numpy()
    res = {}
    for mod, p in pr.items():
        if p["status"] != "ok":
            res[mod] = p
            continue
        per = {}
        for t in range(1, 7):
            sel = (tasks == t) & p["usable"]
            if not sel.any():
                per[t] = {"n": 0, "verdict": None}
                continue
            v = p["prob"][sel]
            med = float(np.median(v))
            how = None
            if mod != "emg":
                how = ("task_median" if fl["task_median"][sel].any() else
                       "same_person" if fl["same_person"][sel].any() else None)
            per[t] = {"n": int(sel.sum()), "median_probability": round(med, 4), "filled": how,
                      "stroke_like_trials": int((v >= p["threshold"]).sum()),
                      "verdict": "working" if med < p["threshold"] else "not_working"}
        res[mod] = {"status": "ok", "threshold": p["threshold"], "algorithm_label": p["algorithm_label"],
                    "per_task": per}
    return res


def predict_subject(trials, participant_id, group_collection=None):
    """Used by the recording analysis page: verdicts for one participant x arm."""
    status, msg = origin_of(participant_id, group_collection or str(trials["GroupCollection"].iloc[0]))
    if status not in ("held_out", "external", "demo"):
        return {"status": status, "message": msg}
    return {"status": "ok", "origin": status, "message": msg, "modes": task_verdicts(trials)}
