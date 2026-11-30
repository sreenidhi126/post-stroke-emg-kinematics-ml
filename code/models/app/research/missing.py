"""Missing-value handling for the models (v8).

Why values are missing: the project's preprocessing sets all 7 features of an
angle to missing when that angle has < 70% valid samples in a trial. EMG has no
missing values. In the 599 primary trials this is 385 values (0.3%), 12 trials.

Rule used for the models:
  1. Fill a missing value with the median of the SAME person's other trials of
     the SAME task (and same session, if a Session column exists).
  2. Training: if that is impossible (the value is missing in every trial of that
     person and task - only ST01, Hand-to-head, scapula/shoulder angles), the
     trials are left out of kinematics-only and combined training. EMG-only
     still uses them, because their EMG is complete.
  3. Test patients / uploads: if step 1 is impossible, use the median of that
     task over the training participants (stored with the models). Tasks that
     needed this are flagged on the website.
The healthy vs post-stroke statistics do not fill anything: they use the
median of each person's available trials.
"""

import numpy as np
import pandas as pd

from app import config

KIN_COLS = config.kin_feature_columns()
ALL_COLS = config.emg_feature_columns() + KIN_COLS


def _keys(df):
    k = ["ParticipantID", "GroupCollection", "TaskIndex"]
    return k + (["Session"] if "Session" in df.columns else [])


def fill_same_person_task(df, cols=ALL_COLS):
    """Step 1. Returns (filled copy, boolean DataFrame of cells filled)."""
    cols = [c for c in cols if c in df.columns]
    out = df.copy()
    X = out[cols].astype(float)
    med = X.groupby([out[k] for k in _keys(out)]).transform("median")
    filled = X.isna() & med.notna()
    out[cols] = X.fillna(med)
    return out, filled


def still_missing_rows(df, cols=KIN_COLS):
    cols = [c for c in cols if c in df.columns]
    return df[cols].isna().any(axis=1).to_numpy()


def task_medians(train, cols=ALL_COLS):
    cols = [c for c in cols if c in train.columns]
    return {int(t): {c: (None if pd.isna(v) else float(v)) for c, v in g[cols].median().items()}
            for t, g in train.groupby("TaskIndex")}


def fill_task_median(df, medians, cols=ALL_COLS):
    """Step 3. Returns (filled copy, boolean DataFrame of cells filled)."""
    cols = [c for c in cols if c in df.columns]
    out = df.copy()
    X = out[cols].astype(float)
    before = X.isna()
    for t, idx in out.groupby("TaskIndex").groups.items():
        m = medians.get(int(t)) or medians.get(str(int(t)))
        if m:
            X.loc[idx] = X.loc[idx].fillna(pd.Series({c: m.get(c) for c in cols}, dtype=float))
    out[cols] = X
    return out, before & X.notna()


def summary(df, cols=KIN_COLS):
    """Where the missing values are (for the report)."""
    cols = [c for c in cols if c in df.columns]
    miss = df[cols].isna()
    rows = miss.any(axis=1)
    per = []
    for (pid, grp, t), g in df[rows].groupby(["ParticipantID", "GroupCollection", "TaskIndex"]):
        angles = sorted({int(c.split("_")[0][5:]) for c in cols if g[c].isna().any()})
        n_task = int(((df["ParticipantID"] == pid) & (df["TaskIndex"] == t)).sum())
        per.append({"participant": pid, "group": grp, "task": int(t), "trials_affected": int(len(g)),
                    "trials_in_task": n_task, "angles": angles})
    return {"n_values": int(miss.to_numpy().sum()), "n_cells": int(miss.size),
            "n_trials_affected": int(rows.sum()), "n_trials": int(len(df)),
            "emg_missing": int(df[[c for c in config.emg_feature_columns() if c in df.columns]].isna().to_numpy().sum()),
            "by_person_task": per}
