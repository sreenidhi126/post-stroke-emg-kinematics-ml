"""Upload parsing and validation.

Accepted inputs (CSV, same layout the project scripts produce):
  * trial-level feature file(s): ChN_<feature> and/or AngleN_<feature> columns
    (e.g. primary_combined_dataset.csv, or separate EMG and kinematic files)
  * optional EMG window file (WindowID + ChN_RMS)  -> activation curves
  * optional kinematic quality file (AngleSignal + ValidFraction) -> per-angle quality

Nothing is imputed here. Non-numeric and infinite values become NaN and are
counted; missing values are reported, never filled with zero.
"""

import io
import re

import numpy as np
import pandas as pd

from app import config

KEYS = config.KEY_COLUMNS
EMG_COLS = config.emg_feature_columns()
KIN_COLS = config.kin_feature_columns()
CH_RE = re.compile(r"^Ch(\d+)_(\w+)$")
ANG_RE = re.compile(r"^Angle(\d+)_(\w+)$")


class Report:
    def __init__(self):
        self.messages = []

    def add(self, level, code, message, file=None):
        self.messages.append({"level": level, "code": code, "message": message, "file": file})

    @property
    def has_errors(self):
        return any(m["level"] == "error" for m in self.messages)


def _read_csv(name, raw, rep):
    try:
        return pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as exc:  # pandas raises many types
        rep.add("error", "csv_unreadable", f"Could not read as CSV: {exc}", name)
        return None


TS_RE = re.compile(r"^Angle(\d+)$")


def detect_kind(df):
    cols = set(df.columns)
    if "Frame" in cols and any(TS_RE.match(c) for c in cols):
        return "angle_timeseries"
    if "WindowID" in cols and any(CH_RE.match(c) for c in cols):
        return "emg_windows"
    if {"AngleSignal", "ValidFraction"} <= cols:
        return "kin_quality"
    if any(CH_RE.match(c) or ANG_RE.match(c) for c in cols):
        return "features"
    return "unknown"


def _normalise_keys(df, name, rep):
    missing = [k for k in config.REQUIRED_KEYS if k not in df.columns]
    if missing:
        rep.add("error", "missing_keys",
                f"Required identifier column(s) missing: {', '.join(missing)}. "
                "Each row must carry ParticipantID, TaskIndex and TrialID.", name)
        return None
    df = df.copy()
    if "GroupCollection" not in df.columns:
        df["GroupCollection"] = "Unspecified"
        rep.add("warning", "no_collection",
                "No GroupCollection column: the recorded arm (healthy dominant / affected / "
                "non-affected) is unknown. Results will be labelled 'Unspecified arm'.", name)
    for alias in ["Session", "SessionID", "Session_ID", "session", "Visit", "VisitID", "SessionDate"]:
        if alias in df.columns:
            if alias != "Session":
                df = df.rename(columns={alias: "Session"})
            df["Session"] = df["Session"].astype(str).str.strip()
            break
    df["ParticipantID"] = df["ParticipantID"].astype(str).str.strip()
    df["GroupCollection"] = df["GroupCollection"].fillna("Unspecified").astype(str).str.strip()
    for k in ["TaskIndex", "TrialID"]:
        num = pd.to_numeric(df[k], errors="coerce")
        bad = num.isna() | (num != np.round(num))
        if bad.any():
            rep.add("error", f"bad_{k.lower()}",
                    f"{int(bad.sum())} row(s) have a non-integer or empty {k}.", name)
            return None
        df[k] = num.astype(int)
    out_of_range = ~df["TaskIndex"].between(1, 6)
    if out_of_range.any():
        vals = sorted(df.loc[out_of_range, "TaskIndex"].unique().tolist())
        rep.add("warning", "taskindex_out_of_range",
                f"{int(out_of_range.sum())} row(s) with TaskIndex {vals} are outside 1-6 "
                "and will be ignored.", name)
        df = df[~out_of_range]
    return df


def _clean_numeric(df, cols, name, rep, label):
    bad_text = 0
    n_inf = 0
    for c in cols:
        num = pd.to_numeric(df[c], errors="coerce")
        bad_text += int((num.isna() & df[c].notna()).sum())
        inf = np.isinf(num)
        n_inf += int(inf.sum())
        df[c] = num.mask(inf)
    if bad_text:
        rep.add("warning", "non_numeric",
                f"{bad_text} non-numeric {label} value(s) were treated as missing.", name)
    if n_inf:
        rep.add("warning", "infinite_values",
                f"{n_inf} infinite {label} value(s) were treated as missing.", name)
    return df


def _process_feature_file(df, name, rep):
    angle19 = [c for c in df.columns if ANG_RE.match(c) and int(ANG_RE.match(c).group(1)) in config.EXCLUDED_ANGLES]
    if angle19:
        df = df.drop(columns=angle19)
        rep.add("info", "angle19_dropped",
                f"{len(angle19)} Angle19 column(s) removed (excluded from the project's feature set).", name)
    has_emg = [c for c in EMG_COLS if c in df.columns]
    has_kin = [c for c in KIN_COLS if c in df.columns]
    for label, expected, present in [("EMG", EMG_COLS, has_emg), ("kinematic", KIN_COLS, has_kin)]:
        if present and len(present) < len(expected):
            miss = [c for c in expected if c not in present]
            rep.add("warning", f"partial_{label.lower()}_schema",
                    f"{len(miss)} of {len(expected)} expected {label} feature columns are missing "
                    f"(e.g. {', '.join(miss[:4])}). They will be treated as unavailable.", name)
    unexpected = [c for c in df.columns if (CH_RE.match(c) or ANG_RE.match(c))
                  and c not in EMG_COLS and c not in KIN_COLS]
    if unexpected:
        rep.add("info", "unrecognised_feature_columns",
                f"{len(unexpected)} feature-like column(s) not in the project schema were ignored "
                f"(e.g. {', '.join(unexpected[:4])}).", name)
    df = _clean_numeric(df, has_emg + has_kin, name, rep, "feature")
    sess = ["Session"] if "Session" in df.columns else []
    return df[KEYS + sess + has_emg + has_kin].copy(), has_emg, has_kin


def validate_upload(files):
    """files: list of (filename, bytes). Returns (data dict, report dict)."""
    rep = Report()
    feature_frames, windows, kin_quality, series = [], [], [], []
    file_summaries = []

    if not files:
        rep.add("error", "no_files", "No files were uploaded.")
    for name, raw in files:
        size_mb = len(raw) / 1e6
        entry = {"file": name, "size_mb": round(size_mb, 2), "kind": None, "rows": 0}
        file_summaries.append(entry)
        lower = name.lower()
        if lower.endswith(".mat"):
            entry["kind"] = "matlab"
            rep.add("error", "mat_not_supported",
                    "Raw MATLAB (.mat) upload is not implemented yet. Upload the trial-level "
                    "feature CSV produced by the project pipeline instead.", name)
            continue
        if not lower.endswith(".csv"):
            rep.add("error", "unsupported_type", "Only .csv files are accepted.", name)
            continue
        if size_mb > config.MAX_UPLOAD_MB:
            rep.add("error", "too_large", f"File is larger than {config.MAX_UPLOAD_MB} MB.", name)
            continue
        df = _read_csv(name, raw, rep)
        if df is None:
            continue
        kind = detect_kind(df)
        entry["kind"] = kind
        entry["rows"] = int(len(df))
        if kind == "unknown":
            rep.add("error", "unknown_file",
                    "No recognisable EMG (ChN_...) or kinematic (AngleN_...) columns found.", name)
            continue
        df = _normalise_keys(df, name, rep)
        if df is None:
            continue
        if kind == "features":
            df, e, k = _process_feature_file(df, name, rep)
            entry["emg_columns"], entry["kin_columns"] = len(e), len(k)
            feature_frames.append((name, df, e, k))
        elif kind == "emg_windows":
            wcols = [f"Ch{c}_{f}" for f in ("RMS", "MeanFrequency", "MedianFrequency")
                     for c in range(1, config.N_EMG_CHANNELS + 1) if f"Ch{c}_{f}" in df.columns]
            df = _clean_numeric(df, wcols + ["WindowID"], name, rep, "EMG window")
            windows.append(df[KEYS + ["WindowID"] + wcols])
        elif kind == "angle_timeseries":
            drop = [c for c in df.columns if TS_RE.match(c) and int(TS_RE.match(c).group(1)) in config.EXCLUDED_ANGLES]
            if drop:
                df = df.drop(columns=drop)
                rep.add("info", "angle19_dropped", "Angle19 time series removed (excluded angle).", name)
            acols = [f"Angle{a}" for a in range(1, config.N_ANGLES_RETAINED + 1) if f"Angle{a}" in df.columns]
            if len(acols) < config.N_ANGLES_RETAINED:
                rep.add("warning", "partial_timeseries",
                        f"Only {len(acols)} of {config.N_ANGLES_RETAINED} angle columns present.", name)
            extra = [c for c in ["Time_s", "KinFreq"] if c in df.columns]
            df = _clean_numeric(df, acols + ["Frame"] + extra, name, rep, "angle sample")
            if "KinFreq" not in df.columns:
                df["KinFreq"] = 125.0
                rep.add("warning", "no_kinfreq", "No KinFreq column: 125 Hz assumed for time and velocity.", name)
            if "Time_s" not in df.columns:
                df["Time_s"] = (df["Frame"] - 1) / df["KinFreq"]
            series.append(df[KEYS + ["Frame", "Time_s", "KinFreq"] + acols])
        elif kind == "kin_quality":
            df = _clean_numeric(df, ["AngleSignal", "ValidFraction"], name, rep, "quality")
            df = df[~df["AngleSignal"].isin(config.EXCLUDED_ANGLES)]
            kin_quality.append(df[KEYS + ["AngleSignal", "ValidFraction"]])

    ts = pd.concat(series, ignore_index=True) if series else None
    if ts is not None:
        dup = ts.duplicated(KEYS + ["Frame"]).sum()
        if dup:
            rep.add("error", "duplicate_frames", f"{int(dup)} duplicated frames (same trial and Frame) in the time series.")
        n_tr = ts.groupby(KEYS).ngroups
        rep.add("info", "timeseries_loaded",
                f"Joint-angle time series found for {n_tr} trial(s): the 3D recorded-movement animation and angle-vs-time graphs are available.")
    if not feature_frames and ts is not None and not rep.has_errors:
        from app.services.angle_series import features_from_series
        feature_frames = [("time series", features_from_series(ts), [], config.kin_feature_columns())]
        rep.add("info", "features_from_timeseries",
                "No feature file uploaded: kinematic features were calculated from the time series with the "
                "project's method (7 statistics per angle, 70% valid-sample rule). No EMG analysis is possible.")
    if ts is not None and not kin_quality:
        q = []
        for key, g in ts.groupby(KEYS):
            for c in [c for c in g.columns if TS_RE.match(c)]:
                q.append(dict(zip(KEYS, key), AngleSignal=int(c[5:]), ValidFraction=float(np.isfinite(g[c].to_numpy(float)).mean())))
        kin_quality = [pd.DataFrame(q)]
    features = _merge_features(feature_frames, rep)
    data = {"features": features,
            "windows": pd.concat(windows, ignore_index=True) if windows else None,
            "kin_quality": pd.concat(kin_quality, ignore_index=True) if kin_quality else None,
            "timeseries": ts}

    if features is None and not rep.has_errors:
        rep.add("error", "no_feature_file",
                "A trial-level feature file is required (EMG and/or kinematic features).")
    summary = _summarise(data, rep) if features is not None else {}
    report = {"status": "error" if rep.has_errors else "ready",
              "files": file_summaries, "messages": rep.messages, "summary": summary}
    return data, report


def _merge_features(frames, rep):
    if not frames:
        return None
    merged, emg_from, kin_from = None, None, None
    with_session = ["Session" in df.columns for _, df, _, _ in frames]
    if any(with_session) and not all(with_session):
        rep.add("error", "session_mismatch", "A Session column is in some feature files but not others; add it to all of them.")
        return None
    keys = KEYS + (["Session"] if all(with_session) else [])
    for name, df, e, k in frames:
        dup = df.duplicated(keys, keep=False)
        if dup.any():
            rep.add("error", "duplicate_trials",
                    f"{int(dup.sum())} row(s) share the same ParticipantID/GroupCollection/"
                    f"TaskIndex/TrialID{'/Session' if len(keys) > 4 else ''}. Each trial must appear once.", name)
            return None
        if e and emg_from:
            rep.add("error", "duplicate_modality", f"EMG features already supplied by {emg_from}.", name)
            return None
        if k and kin_from:
            rep.add("error", "duplicate_modality", f"Kinematic features already supplied by {kin_from}.", name)
            return None
        emg_from = emg_from or (name if e else None)
        kin_from = kin_from or (name if k else None)
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on=keys, how="outer", indicator=True)
            only_l = int((merged["_merge"] == "left_only").sum())
            only_r = int((merged["_merge"] == "right_only").sum())
            if only_l or only_r:
                rep.add("warning", "unmatched_trials",
                        f"{only_l + only_r} trial(s) have only one modality after matching on "
                        "ParticipantID, GroupCollection, TaskIndex and TrialID; the missing "
                        "modality is treated as unavailable for those trials.", name)
            merged = merged.drop(columns="_merge").copy()
    return merged.sort_values(keys).reset_index(drop=True)


def session_sort_key(v):
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def _summarise(data, rep):
    f = data["features"]
    emg = [c for c in EMG_COLS if c in f.columns]
    kin = [c for c in KIN_COLS if c in f.columns]
    subjects = []
    for (pid, grp), g in f.groupby(["ParticipantID", "GroupCollection"]):
        per_task = g.groupby("TaskIndex").size().reindex(range(1, 7), fill_value=0)
        sessions = []
        if "Session" in g.columns:
            for sid, sg in sorted(g.groupby("Session"), key=lambda kv: session_sort_key(kv[0])):
                sessions.append({"session": sid, "n_trials": int(len(sg)),
                                 "trials_per_task": {int(t): int(n) for t, n in sg.groupby("TaskIndex").size().reindex(range(1, 7), fill_value=0).items()}})
        subjects.append({"participant_id": pid, "group_collection": grp, "sessions": sessions,
                         "n_trials": int(len(g)),
                         "trials_per_task": {int(t): int(n) for t, n in per_task.items()}})
    if "Session" in f.columns:
        multi = [s for s in subjects if len(s["sessions"]) >= 2]
        rep.add("info", "sessions_found",
                f"Session column found. {len(multi)} participant/arm combination(s) have two or more sessions, "
                "so the Progress page can compare a baseline with a follow-up.")
    if any(str(p).startswith("DEMO_") for p in f["ParticipantID"].unique()):
        rep.add("warning", "demo_data", "This upload contains SYNTHETIC DEMO participants (IDs starting with DEMO_). "
                "They are for testing the website only and are not real patient data.")
    missing_tasks = sorted(set(range(1, 7)) - set(f["TaskIndex"].unique().tolist()))
    if missing_tasks:
        rep.add("warning", "tasks_absent",
                f"No trials found for TaskIndex {missing_tasks}; those movements will show 'No data'.")
    if data["windows"] is None and emg:
        rep.add("info", "no_windows",
                "No EMG window file uploaded: activation-over-time curves will not be shown "
                "(trial-level EMG analysis still runs).")
    if data["kin_quality"] is None and kin:
        rep.add("info", "no_kin_quality",
                "No kinematic quality file uploaded: angle quality is inferred from missing "
                "feature values (an angle with all seven features missing is counted as failed).")
    kin_missing = int(f[kin].isna().sum().sum()) if kin else 0
    emg_missing = int(f[emg].isna().sum().sum()) if emg else 0
    if emg_missing:
        rep.add("warning", "emg_missing", f"{emg_missing} EMG feature value(s) are missing.")
    if kin_missing:
        rep.add("info", "kin_missing",
                f"{kin_missing} kinematic feature value(s) are missing (angles below the "
                "valid-sample threshold). They are excluded, not filled in.")
    return {"n_trials": int(len(f)), "n_participants": int(f["ParticipantID"].nunique()),
            "emg_available": bool(emg), "kin_available": bool(kin),
            "n_emg_features": len(emg), "n_kin_features": len(kin),
            "emg_missing_values": emg_missing, "kin_missing_values": kin_missing,
            "has_emg_windows": data["windows"] is not None,
            "has_kin_quality": data["kin_quality"] is not None,
            "has_timeseries": data.get("timeseries") is not None,
            "has_sessions": "Session" in f.columns,
            "trials_per_task": {int(t): int(n) for t, n in
                                f.groupby("TaskIndex").size().reindex(range(1, 7), fill_value=0).items()},
            "subjects": subjects}
