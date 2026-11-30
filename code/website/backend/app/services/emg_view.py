"""Data for the movement view's 2D muscle diagram: per-channel EMG activation
(RMS) and frequency (mean / median frequency, Hz) for one movement, as static
values and as normalised-time curves (0-100 % of the movement).

Sources:
  group      healthy dominant arm vs post-stroke affected arm participants
  recording  an uploaded participant (needs the EMG window file for curves)
Channel-to-muscle placement is NOT decided here: the frontend only colours a
muscle when the user (or a verified config) has assigned a channel to it.
"""

import numpy as np

from app import config
from app.services.emg_profiles import PROFILE_COLS, TIMECOURSE_FEATURES, feature_profiles

FEATS = TIMECOURSE_FEATURES


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _band(rows):
    m = rows[PROFILE_COLS].to_numpy(float)
    if len(m) == 0:
        return None
    with np.errstate(all="ignore"):
        return {"median": [_r(v) for v in np.nanmedian(m, 0)], "q25": [_r(v) for v in np.nanpercentile(m, 25, 0)],
                "q75": [_r(v) for v in np.nanpercentile(m, 75, 0)], "n": int(len(m))}


def build(ref, task, stats_scope, movement=None, windows=None, pid=None, grp=None):
    mv = config.load_movements()
    prof = getattr(ref, "feature_profiles", None)
    curves = {f: {} for f in FEATS}
    subj = None
    if windows is not None and pid is not None:
        w = windows[(windows["ParticipantID"] == pid) & (windows["GroupCollection"] == grp) & (windows["TaskIndex"] == task)]
        if not w.empty:
            subj = feature_profiles(w)
    in_ref = pid is not None and pid in set(ref.trials.loc[ref.trials["GroupCollection"] == "DataULdom", "ParticipantID"])
    for f in FEATS:
        for c in range(1, config.N_EMG_CHANNELS + 1):
            entry = {"healthy": None, "stroke": None, "subject": None}
            if prof is not None:
                sel = prof[(prof["TaskIndex"] == task) & (prof["Feature"] == f) & (prof["Channel"] == c)]
                h = sel[sel["GroupCollection"] == "DataULdom"]
                if in_ref:
                    h = h[h["ParticipantID"] != pid]
                entry["healthy"] = _band(h)
                entry["stroke"] = _band(sel[sel["GroupCollection"] == "DataULpleg"])
            if subj is not None:
                s = subj[(subj["Feature"] == f) & (subj["Channel"] == c)]
                if not s.empty:
                    entry["subject"] = [_r(v) for v in s[PROFILE_COLS].to_numpy(float)[0]]
            curves[f][c] = entry
    rows = {r["feature"]: r for r in stats_scope["table"]} if stats_scope else {}
    mchan = {c["channel"]: c for c in (movement or {}).get("emg_channels", [])}
    channels = []
    for c in range(1, config.N_EMG_CHANNELS + 1):
        static = {}
        for f in FEATS:
            r = rows.get(f"Ch{c}_{f}", {})
            m = mchan.get(c, {}).get(f, {}) if f in ("RMS", "MeanFrequency", "MedianFrequency") else {}
            static[f] = {"healthy_median": r.get("healthy_median"), "stroke_median": r.get("stroke_median"),
                         "healthy_mean": r.get("healthy_mean"), "healthy_sd": r.get("healthy_sd"),
                         "stroke_mean": r.get("stroke_mean"), "stroke_sd": r.get("stroke_sd"),
                         "delta": r.get("cliffs_delta"), "p": r.get("p"), "q": r.get("q"),
                         "subject": m.get("value"), "subject_z": m.get("z"), "subject_ref_median": m.get("ref_median")}
        channels.append({"channel": c, "label": f"Channel {c}", "static": static})
    return {"task": task, "points": len(PROFILE_COLS), "features": FEATS, "channels": channels, "curves": curves,
            "has_subject_curves": subj is not None, "participant_id": pid,
            "verified_channel_muscles": mv.get("emg_channel_segments", {}) if mv.get("channel_labels_verified") else {},
            "note": "Window values: 250 ms windows, 50 % overlap, resampled to 0-100 % of each trial and averaged per participant. "
                    "Mean/median frequency describe the filtered (20-450 Hz) EMG spectrum, not the 1000 Hz sampling rate."}
