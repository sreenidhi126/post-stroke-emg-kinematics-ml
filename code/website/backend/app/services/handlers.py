"""Framework-independent request handlers. The FastAPI routes in
app/api/routes.py are thin wrappers around these functions, which keeps the
logic testable without a running server."""

import io

import pandas as pd

from app import config
from app.ml import registry
from app.research import results as research
from app.services import session_store
from app.services.analysis import analyse_subject
from app.services.reference import Reference
from app.services.validation import validate_upload


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


_reference = None


def reference():
    global _reference
    if _reference is None:
        _reference = Reference()
    return _reference


def health():
    ref = reference()
    return {"status": "ok", "reference": ref.manifest, "ml": registry.get_status()}


def movements():
    return config.load_movements()


def methodology():
    ref = reference()
    return {
        "settings": {
            "kin_valid_fraction_threshold": config.KIN_VALID_FRACTION_THRESHOLD,
            "min_feature_coverage": config.MIN_FEATURE_COVERAGE,
            "z_clip": config.Z_CLIP, "scale_rule": "max(1.4826 × MAD, 0.5 × SD) of reference participant medians",
            "borderline_percentile": config.BORDERLINE_PERCENTILE,
            "emg_log_features": sorted(config.EMG_LOG_FEATURES),
            "kin_log_features": sorted(config.KIN_LOG_FEATURES),
            "excluded_angles": config.EXCLUDED_ANGLES,
        },
        "method_check": ref.method_check(),
        "reference": ref.manifest,
        "ml": registry.get_status(),
        "movements": config.load_movements(),
    }


def upload(files):
    data, report = validate_upload(files)
    if report["status"] == "error":
        return {"upload_id": None, **report}
    uid = session_store.put(data, report)
    return {"upload_id": uid, **report}


def get_validation(uid):
    s = session_store.get(uid)
    if not s:
        raise ApiError(404, "Upload not found or expired. Please upload again.")
    return {"upload_id": uid, **s["report"]}


def _session_data(data, participant_id, group_collection, session):
    """Restrict an upload to one session (default: the latest) when a Session column exists."""
    f = data["features"]
    if "Session" not in f.columns:
        return data, None
    from app.services.validation import session_sort_key
    mine = f[(f["ParticipantID"] == participant_id) & (f["GroupCollection"] == group_collection)]
    sessions = sorted(mine["Session"].unique().tolist(), key=session_sort_key)
    if not sessions:
        return data, None
    if session is None:
        session = sessions[-1]
    if session not in sessions:
        raise ApiError(400, f"Session '{session}' not found for {participant_id}. Available: {sessions}")
    out = dict(data)
    out["features"] = f[f["Session"] == session]
    for k in ("windows", "kin_quality", "timeseries"):
        d = data.get(k)
        if d is not None and "Session" in d.columns:
            out[k] = d[d["Session"] == session]
    return out, session


def analyse(uid, participant_id, group_collection, session=None):
    s = session_store.get(uid)
    if not s:
        raise ApiError(404, "Upload not found or expired. Please upload again.")
    data, session = _session_data(s["data"], participant_id, group_collection, session)
    key = f"{participant_id}||{group_collection}||{session}"
    if key not in s["analyses"]:
        try:
            res = analyse_subject(reference(), data, participant_id, group_collection,
                                  registry.get_status())
            res["session"] = session
        except ValueError as exc:
            raise ApiError(400, str(exc))
        res["upload_id"] = uid
        s["analyses"][key] = res
    return s["analyses"][key]


def report_csv(uid, participant_id, group_collection):
    res = analyse(uid, participant_id, group_collection)
    rows = []
    for m in res["movements"]:
        sc = m.get("scores", {})
        row = {"ParticipantID": participant_id, "GroupCollection": group_collection,
               "TaskIndex": m["task_index"], "Movement": m["name"], "Code": m["code"],
               "Trials": m["n_trials"], "Status": m["status"], "StatusText": m["status_text"],
               "Basis": m.get("basis")}
        for mod in ["combined", "emg", "kin"]:
            s = sc.get(mod, {})
            row[f"{mod}_score"] = s.get("score")
            row[f"{mod}_cutoff"] = s.get("cutoff")
            row[f"{mod}_status"] = s.get("status")
        row["QualityWarnings"] = " | ".join(m.get("quality", {}).get("warnings", []))
        mr = m["ml_result"]
        row["ModelVerdict_combined"] = (mr.get("modes", {}).get("combined", {}).get("verdict")
                                        if mr.get("status") == "ok" else mr.get("status"))
        rows.append(row)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


def research_summary():
    return research.summary()


def research_models():
    m = research.models()
    if m is None:
        raise ApiError(404, "Model not trained yet. Run: python scripts/run_research.py")
    return m


def research_stats(scope):
    if str(scope) not in ["all", "1", "2", "3", "4", "5", "6"]:
        raise ApiError(400, "scope must be 'all' or 1-6")
    r = research.stats_scope(scope)
    if r is None:
        raise ApiError(404, "Group statistics not computed yet. Run: python scripts/run_research.py")
    return r


def dataset_info():
    ref = reference()
    t = ref.trials
    kin = config.kin_feature_columns()
    emg = config.emg_feature_columns()
    by_task = t.groupby(["TaskIndex", "Target"]).size().unstack(fill_value=0)
    miss_task = t.groupby("TaskIndex")[kin].apply(lambda d: int(d.isna().sum().sum()))
    return {"n_trials": int(len(t)), "n_participants": int(t.ParticipantID.nunique()),
            "participants": {int(k): sorted(v) for k, v in t.groupby("Target")["ParticipantID"].unique().apply(list).items()},
            "trials_by_target": {int(k): int(v) for k, v in t["Target"].value_counts().sort_index().items()},
            "trials_by_task_target": {int(i): {int(c): int(by_task.loc[i, c]) for c in by_task.columns} for i in by_task.index},
            "trials_per_participant": {k: int(v) for k, v in t.groupby("ParticipantID").size().items()},
            "n_emg_features": len(emg), "n_kin_features": len(kin), "n_combined_features": len(emg) + len(kin),
            "emg_missing_values": int(t[emg].isna().sum().sum()),
            "kin_missing_values": int(t[kin].isna().sum().sum()),
            "trials_with_missing_kin": int(t[kin].isna().any(axis=1).sum()),
            "kin_missing_by_task": {int(k): int(v) for k, v in miss_task.items()},
            "manifest": ref.manifest}


def timeseries(uid, participant_id, group_collection, task):
    from app.services.angle_series import subject_timeseries
    s = session_store.get(uid)
    if not s:
        raise ApiError(404, "Upload not found or expired. Please upload again.")
    ts = s["data"].get("timeseries")
    if ts is None:
        return {"available": False, "reason": "The upload contains no joint-angle time series (only summary features). "
                "Export them with scripts/extract_angle_timeseries.py and upload the CSV to see the recorded movement."}
    return subject_timeseries(ts, participant_id, group_collection, int(task), reference().angle_profiles)


def activity(task, uid=None, participant_id=None, group_collection=None):
    from app.services import activity as act
    task = int(task)
    if task not in range(1, 7):
        raise ApiError(400, "task must be 1-6")
    mv = config.load_movements()
    out = {"task": task, "levels": ["green", "yellow", "orange", "red", "grey"],
           "emg_segments": mv.get("emg_channel_segments", {}), "angle_labels_source": mv.get("angle_labels_source")}
    st = research.stats_scope(task)
    out["group"] = act.group_maps(st, reference().trials, task, mv) if st else None
    out["recording"] = None
    if uid and participant_id and group_collection:
        res = analyse(uid, participant_id, group_collection)
        m = next(x for x in res["movements"] if x["task_index"] == task)
        out["recording"] = act.recording_maps(m, mv)
        if out["recording"]:
            out["recording"]["participant_id"] = participant_id
    return out


def emg_view(task, uid=None, participant_id=None, group_collection=None, session=None):
    from app.services import emg_view as ev
    task = int(task)
    if task not in range(1, 7):
        raise ApiError(400, "task must be 1-6")
    movement, windows = None, None
    if uid and participant_id and group_collection:
        s = session_store.get(uid)
        if not s:
            raise ApiError(404, "Upload not found or expired. Please upload again.")
        res = analyse(uid, participant_id, group_collection, session)
        movement = next(x for x in res["movements"] if x["task_index"] == task)
        windows = s["data"].get("windows")
    return ev.build(reference(), task, research.stats_scope(task), movement, windows, participant_id, group_collection)


def progress(uid, participant_id, group_collection, baseline=None, followup=None, thresholds=None, mode="combined"):
    """Task verdicts for a stroke patient from the trained models (one session,
    or baseline vs follow-up when the upload has a Session column)."""
    from app.services import verdicts
    s = session_store.get(uid)
    if not s:
        raise ApiError(404, "Upload not found or expired. Please upload again.")
    if mode not in ("emg", "kin", "combined"):
        raise ApiError(400, "mode must be emg, kin or combined")
    try:
        return verdicts.build(s["data"]["features"], participant_id, group_collection,
                              baseline, followup, thresholds or {}, mode)
    except ValueError as exc:
        raise ApiError(400, str(exc))
