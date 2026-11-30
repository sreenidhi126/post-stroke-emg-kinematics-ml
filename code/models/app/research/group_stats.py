"""Healthy vs post-stroke group comparison of every feature, per movement.

Statistical unit = participant. For each participant we take the median of a
feature over their trials of one movement (or over all their trials for
"all movements"), giving 10 healthy vs 10 stroke values. Trials are not
treated as independent observations.

Test: two-sided Mann-Whitney U (exact for small samples). Effect size:
Cliff's delta = P(stroke > healthy) - P(stroke < healthy), from -1 to +1
(|d| < 0.147 negligible, < 0.33 small, < 0.474 medium, otherwise large;
Romano et al. 2006 thresholds). Multiple testing: Benjamini-Hochberg FDR
within each family (feature type x scope), reported as q-values.
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from app import config

FAMILIES = {
    "emg_frequency": ("EMG frequency", ["MeanFrequency", "MedianFrequency"], "emg"),
    "emg_amplitude": ("EMG amplitude", ["RMS", "MAV", "Variance"], "emg"),
    "emg_other": ("EMG other", ["WaveformLength", "ZeroCrossings"], "emg"),
    "kinematic": ("Kinematic", config.KIN_FEATURES, "kin"),
}
SCOPES = ["all"] + list(range(1, 7))


def cliffs_delta(u_stroke, n_h, n_s):
    return 2.0 * u_stroke / (n_h * n_s) - 1.0


def magnitude(d):
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def bh_fdr(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _family_of(col):
    src, feat = col.split("_", 1)
    for key, (_, feats, mod) in FAMILIES.items():
        if feat in feats and ((mod == "emg") == src.startswith("Ch")):
            return key
    return None


def participant_values(df, cols, scope):
    d = df if scope == "all" else df[df["TaskIndex"] == scope]
    return d.groupby(["ParticipantID", "Target"])[cols].median().reset_index()


def compute(df):
    cols = config.emg_feature_columns() + config.kin_feature_columns()
    rows, values = [], {}
    for scope in SCOPES:
        pv = participant_values(df, cols, scope)
        tr = df if scope == "all" else df[df["TaskIndex"] == scope]
        values[str(scope)] = {
            "participants": pv["ParticipantID"].tolist(), "target": pv["Target"].astype(int).tolist(),
            "features": {c: [None if not np.isfinite(v) else round(float(v), 6) for v in pv[c]] for c in cols}}
        for c in cols:
            h = pv.loc[pv["Target"] == 0, c].dropna().to_numpy()
            s = pv.loc[pv["Target"] == 1, c].dropna().to_numpy()
            th = tr.loc[tr["Target"] == 0, c].dropna().to_numpy()
            ts = tr.loc[tr["Target"] == 1, c].dropna().to_numpy()
            row = {"scope": str(scope), "feature": c, "family": _family_of(c),
                   "source": int(c.split("_")[0][2:]) if c.startswith("Ch") else int(c.split("_")[0][5:]),
                   "feature_type": c.split("_", 1)[1],
                   "n_healthy": len(h), "n_stroke": len(s),
                   "healthy_mean": h.mean() if len(h) else np.nan, "healthy_sd": h.std(ddof=1) if len(h) > 1 else np.nan,
                   "stroke_mean": s.mean() if len(s) else np.nan, "stroke_sd": s.std(ddof=1) if len(s) > 1 else np.nan,
                   "healthy_median": np.median(h) if len(h) else np.nan, "stroke_median": np.median(s) if len(s) else np.nan,
                   "trial_healthy_mean": th.mean() if len(th) else np.nan, "trial_healthy_sd": th.std(ddof=1) if len(th) > 1 else np.nan,
                   "trial_stroke_mean": ts.mean() if len(ts) else np.nan, "trial_stroke_sd": ts.std(ddof=1) if len(ts) > 1 else np.nan,
                   "n_trials_healthy": len(th), "n_trials_stroke": len(ts),
                   "p": np.nan, "cliffs_delta": np.nan}
            if len(h) >= 5 and len(s) >= 5:
                u_s, p = mannwhitneyu(s, h, alternative="two-sided")
                row["p"] = p
                row["cliffs_delta"] = cliffs_delta(u_s, len(h), len(s))
            rows.append(row)
    res = pd.DataFrame(rows)
    res["q"] = np.nan
    for (scope, fam), idx in res.groupby(["scope", "family"]).groups.items():
        res.loc[idx, "q"] = bh_fdr(res.loc[idx, "p"].to_numpy())
    res["magnitude"] = [magnitude(d) if np.isfinite(d) else None for d in res["cliffs_delta"]]
    res["significant_fdr05"] = res["q"] < 0.05
    return res, values


def movement_summary(res):
    out = {}
    for scope in ["all"] + [str(t) for t in range(1, 7)]:
        r = res[res["scope"] == scope]
        fam = {}
        for key, (label, _, _) in FAMILIES.items():
            f = r[r["family"] == key]
            fam[key] = {"label": label, "n_tests": int(f["p"].notna().sum()),
                        "n_significant_fdr05": int(f["significant_fdr05"].sum()),
                        "n_p05_uncorrected": int((f["p"] < 0.05).sum()),
                        "median_abs_delta": float(np.nanmedian(np.abs(f["cliffs_delta"]))) if len(f) else None,
                        "n_large_effect": int((np.abs(f["cliffs_delta"]) >= 0.474).sum())}
        emg = r[r["feature"].str.startswith("Ch")]
        kin = r[r["feature"].str.startswith("Angle")]
        top = r.reindex(r["cliffs_delta"].abs().sort_values(ascending=False).index).head(8)
        out[scope] = {"families": fam,
                      "emg_significant": int(emg["significant_fdr05"].sum()), "emg_tests": int(emg["p"].notna().sum()),
                      "emg_p05_uncorrected": int((emg["p"] < 0.05).sum()),
                      "kin_p05_uncorrected": int((kin["p"] < 0.05).sum()),
                      "kin_significant": int(kin["significant_fdr05"].sum()), "kin_tests": int(kin["p"].notna().sum()),
                      "emg_median_abs_delta": float(np.nanmedian(np.abs(emg["cliffs_delta"]))),
                      "kin_median_abs_delta": float(np.nanmedian(np.abs(kin["cliffs_delta"]))),
                      "top_features": top[["feature", "family", "cliffs_delta", "q", "healthy_median", "stroke_median"]].to_dict("records")}
    return out


def frequency_text(res):
    """Plain summary of the frequency findings, generated from the table."""
    r = res[res["family"] == "emg_frequency"]
    lines = []
    for scope in ["all"] + [str(t) for t in range(1, 7)]:
        f = r[r["scope"] == scope]
        sig = f[f["significant_fdr05"]]
        lower = int((sig["cliffs_delta"] < 0).sum())
        higher = int((sig["cliffs_delta"] > 0).sum())
        lines.append({"scope": scope, "n_tests": int(len(f)), "n_significant": int(len(sig)),
                      "n_p05_uncorrected": int((f["p"] < 0.05).sum()),
                      "n_lower_in_stroke": lower, "n_higher_in_stroke": higher,
                      "median_delta": float(np.nanmedian(f["cliffs_delta"]))})
    return lines
