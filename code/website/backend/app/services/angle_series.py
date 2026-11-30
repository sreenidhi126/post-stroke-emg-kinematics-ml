"""Joint-angle time series: reading the MATLAB files, per-trial statistics and
normalised-time profiles.

MATLAB layout (same as the project's extract_kinematic_features_70.py):
    s.KinFreq                      kinematic sampling rate (default 125 Hz)
    s.<GroupCollection>            list of 6 task structs, TaskIndex = position (1-based)
    task.Angles                    19 x N (or N x 19) joint angles
    task.Events.Start / .End       1-based inclusive frame indices, one pair per trial
Angle19 is dropped. Missing samples stay NaN: nothing is interpolated or filled.
"""

import numpy as np
import pandas as pd

from app import config

GROUPS = ["DataULdom", "DataULpleg", "DataULnonpleg"]
N_ANGLES_RAW = 19
ANGLE_COLS = [f"Angle{a}" for a in range(1, config.N_ANGLES_RETAINED + 1)]
PROFILE_POINTS = 50
PROFILE_COLS = [f"P{i}" for i in range(PROFILE_POINTS)]


def _task_list(v):
    if isinstance(v, list):
        return v
    if isinstance(v, np.ndarray):
        return list(v.ravel())
    return [v]


def read_mat_timeseries(mat_path, participant_id=None):
    """Return (DataFrame long-by-frame, list of issues) for one participant file."""
    from scipy.io import loadmat
    pid = participant_id or mat_path.stem
    issues = []
    mat = loadmat(mat_path, simplify_cells=True)
    s = mat.get("s", {})
    if not isinstance(s, dict):
        return pd.DataFrame(), [{"ParticipantID": pid, "Issue": "No struct 's' in file"}]
    try:
        fs = float(np.asarray(s.get("KinFreq", 125)).squeeze())
        if not np.isfinite(fs) or fs <= 0:
            fs = 125.0
    except (TypeError, ValueError):
        fs = 125.0
    frames = []
    for group in GROUPS:
        if group not in s:
            continue
        for task_idx, task in enumerate(_task_list(s[group]), start=1):
            if not isinstance(task, dict):
                issues.append({"ParticipantID": pid, "GroupCollection": group, "TaskIndex": task_idx, "Issue": "Invalid task structure"})
                continue
            ang = np.asarray(task.get("Angles", []), dtype=float)
            if ang.ndim != 2:
                issues.append({"ParticipantID": pid, "GroupCollection": group, "TaskIndex": task_idx, "Issue": "Angles not 2-D"})
                continue
            if ang.shape[0] != N_ANGLES_RAW and ang.shape[1] == N_ANGLES_RAW:
                ang = ang.T
            if ang.shape[0] != N_ANGLES_RAW:
                issues.append({"ParticipantID": pid, "GroupCollection": group, "TaskIndex": task_idx, "Issue": f"Unexpected Angles shape {ang.shape}"})
                continue
            ev = task.get("Events", {})
            if not isinstance(ev, dict):
                issues.append({"ParticipantID": pid, "GroupCollection": group, "TaskIndex": task_idx, "Issue": "Events missing"})
                continue
            starts = np.atleast_1d(np.asarray(ev.get("Start", []))).ravel()
            ends = np.atleast_1d(np.asarray(ev.get("End", []))).ravel()
            if len(starts) != len(ends):
                issues.append({"ParticipantID": pid, "GroupCollection": group, "TaskIndex": task_idx, "Issue": "Start/End count mismatch"})
                continue
            for trial_id, (st, en) in enumerate(zip(starts, ends), start=1):
                st, en = int(st), int(en)
                if st < 1 or en < st or en > ang.shape[1]:
                    issues.append({"ParticipantID": pid, "GroupCollection": group, "TaskIndex": task_idx, "TrialID": trial_id, "Issue": "Invalid event boundaries"})
                    continue
                seg = ang[:config.N_ANGLES_RETAINED, st - 1:en]   # drop Angle19 (row 19)
                n = seg.shape[1]
                df = pd.DataFrame(seg.T, columns=ANGLE_COLS)
                df.insert(0, "Time_s", np.arange(n) / fs)
                df.insert(0, "Frame", np.arange(1, n + 1))
                df.insert(0, "TrialID", trial_id)
                df.insert(0, "TaskIndex", task_idx)
                df.insert(0, "GroupCollection", group)
                df.insert(0, "ParticipantID", pid)
                df["KinFreq"] = fs
                frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out, issues


def bin_profile(x, n=PROFILE_POINTS):
    """Normalised-time profile by averaging valid samples inside n equal bins.
    A bin with no valid sample stays NaN (no interpolation)."""
    x = np.asarray(x, float)
    if len(x) < n:
        idx = np.linspace(0, len(x), n + 1)
    else:
        idx = np.linspace(0, len(x), n + 1)
    out = np.full(n, np.nan)
    for i in range(n):
        a, b = int(np.floor(idx[i])), int(np.ceil(idx[i + 1]))
        seg = x[a:max(b, a + 1)]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out


def trial_stats(x, fs):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    vf = ok.mean() if len(x) else 0.0
    res = {"valid_fraction": float(vf), "passes": bool(vf >= config.KIN_VALID_FRACTION_THRESHOLD)}
    if ok.sum():
        v = x[ok]
        res.update({"min": float(v.min()), "max": float(v.max()), "rom": float(v.max() - v.min()),
                    "mean": float(v.mean()), "sd": float(v.std())})
        d = np.diff(x)[ok[:-1] & ok[1:]]
        res["mean_abs_velocity"] = float(np.mean(np.abs(d * fs))) if len(d) else None
    return res


def participant_profiles(series):
    """series: long frame table -> participant x collection x task x angle mean
    profile (only trials where that angle passes the validity threshold)."""
    rows = []
    for (pid, grp, task), g in series.groupby(["ParticipantID", "GroupCollection", "TaskIndex"]):
        for col in ANGLE_COLS:
            if col not in g.columns:
                continue
            curves = []
            for _, tg in g.groupby("TrialID"):
                x = tg[col].to_numpy(float)
                if np.isfinite(x).mean() >= config.KIN_VALID_FRACTION_THRESHOLD:
                    curves.append(bin_profile(x))
            if curves:
                with np.errstate(all="ignore"):
                    prof = np.nanmean(np.vstack(curves), axis=0)
                rows.append({"ParticipantID": pid, "GroupCollection": grp, "TaskIndex": int(task),
                             "Angle": int(col[5:]), "NTrials": len(curves), **dict(zip(PROFILE_COLS, prof))})
    return pd.DataFrame(rows)


def features_from_series(series):
    """Trial-level kinematic features from uploaded time series, computed exactly
    like the project's extract_kinematic_features_70.py (population SD, velocity
    only between adjacent valid samples, features only if >=70% valid)."""
    rows = []
    for (pid, grp, task, trial), g in series.groupby(["ParticipantID", "GroupCollection", "TaskIndex", "TrialID"]):
        fs = float(g["KinFreq"].iloc[0]) if "KinFreq" in g.columns and np.isfinite(g["KinFreq"].iloc[0]) else 125.0
        row = {"ParticipantID": pid, "GroupCollection": grp, "TaskIndex": int(task), "TrialID": int(trial)}
        for col in ANGLE_COLS:
            if col not in g.columns:
                continue
            x = g.sort_values("Frame")[col].to_numpy(float)
            ok = np.isfinite(x)
            if len(x) == 0 or ok.mean() < config.KIN_VALID_FRACTION_THRESHOLD:
                continue
            v = x[ok]
            d = np.diff(x)[ok[:-1] & ok[1:]]
            a = col[5:]
            row.update({f"Angle{a}_Mean": v.mean(), f"Angle{a}_Std": v.std(), f"Angle{a}_Minimum": v.min(),
                        f"Angle{a}_Maximum": v.max(), f"Angle{a}_RangeOfMotion": v.max() - v.min(),
                        f"Angle{a}_MeanAbsoluteVelocity": np.mean(np.abs(d * fs)) if len(d) else np.nan,
                        f"Angle{a}_RMS": np.sqrt(np.mean(v ** 2))})
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.reindex(columns=config.KEY_COLUMNS + config.kin_feature_columns())


def subject_timeseries(ts, pid, grp, task, ref_profiles=None, max_points=400):
    """Payload for the 3D recorded animation and angle-vs-time graphs."""
    g = ts[(ts["ParticipantID"] == pid) & (ts["GroupCollection"] == grp) & (ts["TaskIndex"] == task)]
    if g.empty:
        return {"available": False, "reason": "No time series for this participant, arm and movement."}
    acols = [c for c in ANGLE_COLS if c in g.columns]
    trials = []
    for trial, tg in g.sort_values("Frame").groupby("TrialID"):
        fs = float(tg["KinFreq"].iloc[0])
        step = max(1, int(np.ceil(len(tg) / max_points)))
        sub = tg.iloc[::step]
        trials.append({
            "TrialID": int(trial), "kin_fs": fs, "n_frames": int(len(tg)), "decimation": step,
            "time": [round(float(t), 4) for t in sub["Time_s"]],
            "angles": {c[5:]: [None if not np.isfinite(v) else round(float(v), 3) for v in sub[c]] for c in acols},
            "stats": {c[5:]: trial_stats(tg[c].to_numpy(float), fs) for c in acols}})
    prof = participant_profiles(g)
    subject = {str(int(r["Angle"])): [None if not np.isfinite(v) else round(float(v), 3) for v in r[PROFILE_COLS].astype(float)]
               for _, r in prof.iterrows()} if not prof.empty else {}
    healthy = None
    if ref_profiles is not None and not ref_profiles.empty:
        h = ref_profiles[(ref_profiles["GroupCollection"] == "DataULdom") & (ref_profiles["TaskIndex"] == task)
                         & (ref_profiles["ParticipantID"] != pid)]
        healthy = {}
        for a, ag in h.groupby("Angle"):
            m = ag[PROFILE_COLS].to_numpy(float)
            with np.errstate(all="ignore"):
                healthy[str(int(a))] = {"median": np.nanmedian(m, 0).round(3).tolist(),
                                        "q25": np.nanpercentile(m, 25, 0).round(3).tolist(),
                                        "q75": np.nanpercentile(m, 75, 0).round(3).tolist(),
                                        "n_participants": int(len(ag))}
    return {"available": True, "participant_id": pid, "group_collection": grp, "task": int(task),
            "trials": trials, "subject_profile": subject, "healthy_profile": healthy,
            "note": "Samples are shown as recorded; missing samples stay empty. Long trials are decimated for display only."}
