"""EMG activation curves over normalised movement time.

Source: the project's window-level EMG features (250-sample windows, 125-sample
step, i.e. 250 ms windows with 50 % overlap at 1000 Hz). Each trial's window RMS
sequence is resampled onto 0-100 % of the trial so trials of different length
can be averaged. This is a display aid; it is not used in the deviation score.
"""

import numpy as np
import pandas as pd

from app import config

PROFILE_COLS = [f"P{i}" for i in range(config.EMG_PROFILE_POINTS)]


def resample_curve(values, n_points=config.EMG_PROFILE_POINTS):
    """Linear interpolation of a 1-D sequence onto n_points evenly spaced
    positions between its first and last sample. NaNs are dropped first,
    never replaced with zero. Returns all-NaN if fewer than 2 finite values."""
    v = np.asarray(values, dtype=float)
    pos = np.linspace(0.0, 1.0, len(v)) if len(v) > 1 else np.array([0.0])
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(n_points, np.nan)
    target = np.linspace(0.0, 1.0, n_points)
    return np.interp(target, pos[ok], v[ok])


def trial_profiles(windows: pd.DataFrame) -> pd.DataFrame:
    """windows: rows = windows, must contain key columns, WindowID and ChN_RMS.
    Returns long format: keys + Channel + P0..P{n-1}, one row per trial x channel."""
    rms_cols = [f"Ch{c}_RMS" for c in range(1, config.N_EMG_CHANNELS + 1)
                if f"Ch{c}_RMS" in windows.columns]
    rows = []
    keys = config.KEY_COLUMNS
    for key, g in windows.sort_values("WindowID").groupby(keys, sort=False):
        for col in rms_cols:
            ch = int(col[2:].split("_")[0])
            curve = resample_curve(g[col].to_numpy())
            rows.append(dict(zip(keys, key), Channel=ch,
                             **dict(zip(PROFILE_COLS, curve))))
    return pd.DataFrame(rows)


def participant_profiles(trial_prof: pd.DataFrame) -> pd.DataFrame:
    """Average trial curves -> one curve per participant x collection x task x channel."""
    if trial_prof.empty:
        return trial_prof
    g = trial_prof.groupby(["ParticipantID", "GroupCollection", "TaskIndex", "Channel"])
    out = g[PROFILE_COLS].mean().reset_index()
    out["NTrials"] = g.size().to_numpy()
    return out


# ---- multi-feature time courses (RMS activation, mean and median frequency) ----
TIMECOURSE_FEATURES = ["RMS", "MeanFrequency", "MedianFrequency"]


def feature_profiles(windows: pd.DataFrame, features=TIMECOURSE_FEATURES) -> pd.DataFrame:
    """Participant-level normalised-time curves for several window features.
    Returns: ParticipantID, GroupCollection, TaskIndex, Channel, Feature, NTrials, P0..P49.
    Each trial's window sequence is resampled to 0-100 % (NaNs dropped, never zero-filled),
    then trials are averaged per participant."""
    keys = config.KEY_COLUMNS
    rows = []
    for key, g in windows.sort_values("WindowID").groupby(keys, sort=False):
        for feat in features:
            for c in range(1, config.N_EMG_CHANNELS + 1):
                col = f"Ch{c}_{feat}"
                if col in g.columns:
                    rows.append(dict(zip(keys, key), Channel=c, Feature=feat,
                                     **dict(zip(PROFILE_COLS, resample_curve(g[col].to_numpy())))))
    tp = pd.DataFrame(rows)
    if tp.empty:
        return tp
    grp = tp.groupby(["ParticipantID", "GroupCollection", "TaskIndex", "Channel", "Feature"])
    out = grp[PROFILE_COLS].mean().reset_index()
    out["NTrials"] = grp.size().to_numpy()
    return out
