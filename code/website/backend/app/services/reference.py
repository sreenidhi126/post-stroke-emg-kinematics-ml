"""Healthy reference and the movement-specific deviation method.

Plain-language summary
----------------------
For each movement (TaskIndex) we know what 10 healthy people's dominant arm
looked like. For a new person we:
  1. take the median of each feature over their trials of that movement;
  2. compare it with the healthy participants' medians (robust z-score:
     how many "typical healthy spreads" away from the healthy median it is);
  3. average the capped |z| over all EMG features (D_emg) and all kinematic
     features (D_kin); the combined score is the mean of the two, so both
     modalities weigh equally even though they have 84 vs 126 features;
  4. decide what counts as unusual by leave-one-out on the healthy group:
     each healthy person is scored against the others. The largest such
     healthy score is the cut-off; the 80th percentile marks "Borderline".

Units of analysis are PARTICIPANTS (medians over trials), never single trials,
so 5 repetitions are not treated as 5 independent people. If the uploaded
participant is one of the reference participants they are removed from the
reference first (no self-comparison).
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from app import config

KEYS = config.KEY_COLUMNS
EMG_COLS = config.emg_feature_columns()
KIN_COLS = config.kin_feature_columns()
ALL_COLS = EMG_COLS + KIN_COLS
HEALTHY = "DataULdom"
STROKE_AFFECTED = "DataULpleg"


def _log_mask(cols):
    mask = []
    for c in cols:
        feat = c.split("_", 1)[1]
        mask.append((c.startswith("Ch") and feat in config.EMG_LOG_FEATURES) or
                    (c.startswith("Angle") and feat in config.KIN_LOG_FEATURES))
    return np.array(mask)


LOG_MASK = _log_mask(ALL_COLS)


def transform(values: np.ndarray) -> np.ndarray:
    """values: (n, len(ALL_COLS)). log10 for positive skewed features; values
    <= 0 on a log feature become NaN (cannot be compared on that scale)."""
    v = np.array(values, dtype=float, copy=True)
    sub = v[:, LOG_MASK]
    with np.errstate(divide="ignore", invalid="ignore"):
        sub = np.where(sub > 0, np.log10(sub), np.nan)
    v[:, LOG_MASK] = sub
    return v


def participant_medians(trials: pd.DataFrame) -> pd.DataFrame:
    """trials -> one row per participant x collection x task (median over trials,
    NaN-aware), on the transformed scale. Missing columns become NaN."""
    t = trials.reindex(columns=KEYS + ALL_COLS)
    tv = transform(t[ALL_COLS].to_numpy())
    tdf = pd.DataFrame(tv, columns=ALL_COLS)
    for k in ["ParticipantID", "GroupCollection", "TaskIndex"]:
        tdf[k] = t[k].to_numpy()
    g = tdf.groupby(["ParticipantID", "GroupCollection", "TaskIndex"], sort=True)
    med = g[ALL_COLS].median()
    med["NTrials"] = g.size()
    return med.reset_index()


def ref_stats(ref: np.ndarray):
    """ref: (n_participants, F) transformed medians. Returns centre, scale (F,)."""
    with np.errstate(all="ignore"):
        centre = np.nanmedian(ref, axis=0)
        mad = np.nanmedian(np.abs(ref - centre), axis=0)
        sd = np.nanstd(ref, axis=0, ddof=1)
    n_ok = np.sum(np.isfinite(ref), axis=0)
    scale = np.fmax(config.SCALE_MAD_FACTOR * mad, config.SCALE_SD_FLOOR * sd)
    bad = (n_ok < 3) | ~np.isfinite(scale) | (scale <= 0)
    scale = np.where(bad, np.nan, scale)
    return centre, scale


def zscores(x: np.ndarray, centre, scale):
    with np.errstate(all="ignore"):
        return (x - centre) / scale


IDX_EMG = np.arange(len(EMG_COLS))
IDX_KIN = np.arange(len(EMG_COLS), len(ALL_COLS))


def modality_scores(z: np.ndarray):
    """z: (F,) or (n,F). Returns dict with D and coverage per modality."""
    z = np.atleast_2d(z)
    out = {}
    for name, idx in [("emg", IDX_EMG), ("kin", IDX_KIN)]:
        a = np.abs(z[:, idx])
        ok = np.isfinite(a)
        cov = ok.sum(axis=1) / len(idx)
        clipped = np.clip(a, 0, config.Z_CLIP)
        with np.errstate(all="ignore"):
            d = np.nansum(clipped, axis=1) / np.where(ok.sum(axis=1) > 0, ok.sum(axis=1), np.nan)
        d = np.where(cov >= config.MIN_FEATURE_COVERAGE, d, np.nan)
        out[name] = d
        out[name + "_coverage"] = cov
    both = np.isfinite(out["emg"]) & np.isfinite(out["kin"])
    out["combined"] = np.where(both, (out["emg"] + out["kin"]) / 2, np.nan)
    return out


def loo_healthy_scores(ref: np.ndarray):
    """Leave-one-out: score each reference participant against the others.
    Returns dict modality -> array of D values (length n)."""
    n = ref.shape[0]
    res = {"emg": [], "kin": [], "combined": []}
    for i in range(n):
        others = np.delete(ref, i, axis=0)
        c, s = ref_stats(others)
        sc = modality_scores(zscores(ref[i], c, s))
        for m in res:
            res[m].append(float(sc[m][0]))
    return {m: np.array(v) for m, v in res.items()}


def cutoffs_from(loo_vals: np.ndarray):
    v = loo_vals[np.isfinite(loo_vals)]
    if len(v) < 5:
        return None
    return {"cutoff": float(np.max(v)),
            "borderline": float(np.percentile(v, config.BORDERLINE_PERCENTILE)),
            "healthy_median": float(np.median(v)),
            "n_reference": int(len(v)),
            "healthy_loo_scores": [round(float(x), 4) for x in v]}


def classify(d, cut):
    if cut is None or d is None or not np.isfinite(d):
        return "insufficient"
    if d > cut["cutoff"]:
        return "outside"
    if d > cut["borderline"]:
        return "borderline"
    return "within"


class Reference:
    def __init__(self, ref_dir=config.REFERENCE_DIR):
        self.trials = pd.read_csv(ref_dir / "reference_trials.csv")
        self.emg_quality = pd.read_csv(ref_dir / "emg_trial_quality.csv")
        self.kin_quality = pd.read_csv(ref_dir / "kin_signal_quality.csv")
        self.profiles = pd.read_csv(ref_dir / "emg_participant_profiles.csv")
        import json
        with open(ref_dir / "reference_manifest.json", encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        fp = ref_dir / "emg_feature_profiles.csv"
        self.feature_profiles = pd.read_csv(fp) if fp.exists() else None
        ap = ref_dir / "angle_profiles.csv"
        self.angle_profiles = pd.read_csv(ap) if ap.exists() else None
        self.medians = participant_medians(self.trials)
        raw = self.trials.copy()
        g = raw.groupby(["ParticipantID", "GroupCollection", "TaskIndex"])
        self.raw_medians = g[ALL_COLS].median().reset_index()   # untransformed, for display

    # ---- reference pools ----
    def healthy_pool(self, task, exclude_pid=None, raw=False):
        src = self.raw_medians if raw else self.medians
        m = src[(src["GroupCollection"] == HEALTHY) & (src["TaskIndex"] == task)]
        if exclude_pid is not None:
            m = m[m["ParticipantID"] != exclude_pid]
        return m

    def stroke_pool(self, task):
        m = self.medians
        return m[(m["GroupCollection"] == STROKE_AFFECTED) & (m["TaskIndex"] == task)]

    def calibration(self, task, exclude_pid=None):
        pool = self.healthy_pool(task, exclude_pid)
        ref = pool[ALL_COLS].to_numpy()
        centre, scale = ref_stats(ref)
        loo = loo_healthy_scores(ref)
        return {"centre": centre, "scale": scale,
                "pids": pool["ParticipantID"].tolist(),
                "cutoffs": {m: cutoffs_from(loo[m]) for m in loo}}

    # ---- method check (computed once) ----
    @lru_cache(maxsize=1)
    def method_check(self):
        """Nested leave-one-participant-out check of the deviation rule, per task
        and modality. Healthy: each healthy participant is held out, the cut-off
        is re-derived from the remaining 9 (each scored against 8), then the
        held-out person is scored. Stroke affected arm: scored against all 10
        healthy with the cut-off from the 10 LOO scores."""
        out = {}
        for task in range(1, 7):
            res = {}
            healthy = self.healthy_pool(task)
            stroke = self.stroke_pool(task)
            href = healthy[ALL_COLS].to_numpy()
            # stroke side
            c_all, s_all = ref_stats(href)
            loo_all = loo_healthy_scores(href)
            cut_all = {m: cutoffs_from(loo_all[m]) for m in loo_all}
            st_scores = modality_scores(zscores(stroke[ALL_COLS].to_numpy(), c_all, s_all))
            # healthy side (nested)
            h_flags = {m: [] for m in ["emg", "kin", "combined"]}
            for i in range(len(href)):
                others = np.delete(href, i, axis=0)
                c, s = ref_stats(others)
                loo = loo_healthy_scores(others)
                sc = modality_scores(zscores(href[i], c, s))
                for m in h_flags:
                    h_flags[m].append(classify(float(sc[m][0]), cutoffs_from(loo[m])))
            for m in ["emg", "kin", "combined"]:
                s_flags = [classify(float(d), cut_all[m]) for d in st_scores[m]]
                h_ass = [f for f in h_flags[m] if f != "insufficient"]
                s_ass = [f for f in s_flags if f != "insufficient"]
                spec = (sum(f != "outside" for f in h_ass) / len(h_ass)) if h_ass else None
                det = (sum(f == "outside" for f in s_ass) / len(s_ass)) if s_ass else None
                if spec is None or det is None:
                    verdict = "not_assessable"
                else:
                    j = det + spec - 1
                    verdict = "good" if j >= 0.5 else ("weak" if j >= 0.2 else "not_separating")
                res[m] = {"healthy_assessed": len(h_ass),
                          "healthy_within_or_borderline": sum(f != "outside" for f in h_ass),
                          "stroke_assessed": len(s_ass),
                          "stroke_outside": sum(f == "outside" for f in s_ass),
                          "specificity": spec, "detection_rate": det, "verdict": verdict}
            out[task] = res
        return out
