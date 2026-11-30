"""Movement-wise analysis of one uploaded participant x arm (GroupCollection).

Everything returned here is computed from the uploaded features and the
healthy reference. No ML prediction is produced (see app/ml/registry.py).
"""

import numpy as np
import pandas as pd

from app import config
from app.services import emg_profiles
from app.research import results as research
from app.services.explanation import explain_movement, explain_overall
from app.services.reference import (ALL_COLS, EMG_COLS, KIN_COLS, IDX_EMG, IDX_KIN,
                                    Reference, classify, modality_scores,
                                    participant_medians, zscores)

STATUS_TEXT = {
    "outside": "Deviates from the healthy reference pattern",
    "borderline": "Borderline: near the edge of healthy variation",
    "within": "Close to the healthy reference pattern",
    "insufficient": "Insufficient valid data for assessment",
    "no_data": "No trials uploaded for this movement",
}
COLLECTION_TEXT = {"DataULdom": "Healthy dominant arm", "DataULpleg": "Stroke affected arm",
                   "DataULnonpleg": "Stroke non-affected arm", "Unspecified": "Unspecified arm"}
FEATURE_TEXT = {"RMS": "RMS amplitude", "MAV": "mean absolute value", "Variance": "variance",
                "WaveformLength": "waveform length", "ZeroCrossings": "zero-crossing rate",
                "MeanFrequency": "mean frequency", "MedianFrequency": "median frequency",
                "Mean": "mean angle", "Std": "angle variability (SD)", "Minimum": "minimum angle",
                "Maximum": "maximum angle", "RangeOfMotion": "range of motion",
                "MeanAbsoluteVelocity": "mean angular speed"}


def _f(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def channel_label(ch, mv):
    lab = mv.get("emg_channel_labels", {}).get(str(ch))
    return f"Ch {ch} ({lab})" if lab and mv.get("channel_labels_verified") else f"Channel {ch}"


def angle_label(a, mv):
    lab = mv.get("angle_labels", {}).get(str(a))
    return f"Angle {a} ({lab})" if lab and mv.get("angle_labels_verified") else f"Angle {a}"


def feature_label(col, mv):
    src, feat = col.split("_", 1)
    if src.startswith("Ch"):
        return f"{channel_label(int(src[2:]), mv)} {FEATURE_TEXT[feat]}"
    return f"{angle_label(int(src[5:]), mv)} {FEATURE_TEXT[feat]}"


def _kin_quality_table(trials, kin_quality, kin_present):
    """Per trial x angle valid fraction. Uses uploaded quality file when given,
    otherwise infers: angle counted valid if any of its 7 features is finite."""
    rows = []
    if kin_quality is not None:
        q = kin_quality.merge(trials[config.KEY_COLUMNS], on=config.KEY_COLUMNS, how="inner")
        for _, r in q.iterrows():
            rows.append({"TrialID": int(r["TrialID"]), "angle": int(r["AngleSignal"]),
                         "valid_fraction": _f(r["ValidFraction"], 3),
                         "passes": bool(r["ValidFraction"] >= config.KIN_VALID_FRACTION_THRESHOLD),
                         "source": "quality_file"})
    elif kin_present:
        for _, r in trials.iterrows():
            for a in range(1, config.N_ANGLES_RETAINED + 1):
                cols = [f"Angle{a}_{f}" for f in config.KIN_FEATURES if f"Angle{a}_{f}" in trials.columns]
                ok = bool(np.isfinite(pd.to_numeric(r[cols], errors="coerce").astype(float)).any()) if cols else False
                rows.append({"TrialID": int(r["TrialID"]), "angle": a, "valid_fraction": None,
                             "passes": ok, "source": "inferred_from_features"})
    return rows


def analyse_subject(ref: Reference, data, participant_id, group_collection, model_status):
    mv = config.load_movements()
    feats = data["features"]
    subj = feats[(feats["ParticipantID"] == participant_id) &
                 (feats["GroupCollection"] == group_collection)]
    if subj.empty:
        raise ValueError("No trials for that participant / collection in this upload.")
    emg_present = any(c in subj.columns for c in EMG_COLS)
    kin_present = any(c in subj.columns for c in KIN_COLS)
    in_dataset = participant_id in set(ref.trials["ParticipantID"])
    in_reference = participant_id in set(
        ref.trials.loc[ref.trials["GroupCollection"] == "DataULdom", "ParticipantID"])
    med = participant_medians(subj)
    subj_full = subj.reindex(columns=config.KEY_COLUMNS + ALL_COLS)

    # EMG activation curves for the subject (if a window file was uploaded)
    subj_prof = None
    if data.get("windows") is not None:
        w = data["windows"]
        w = w[(w["ParticipantID"] == participant_id) & (w["GroupCollection"] == group_collection)]
        if not w.empty:
            subj_prof = emg_profiles.participant_profiles(emg_profiles.trial_profiles(w))

    method = ref.method_check()
    prediction = research.predict_subject(subj_full, participant_id, group_collection)
    movements = []
    for m in mv["movements"]:
        t = m["task_index"]
        movements.append(_analyse_task(ref, mv, m, t, subj_full[subj_full["TaskIndex"] == t],
                                       med[med["TaskIndex"] == t], participant_id,
                                       in_reference, subj_prof, data.get("kin_quality"),
                                       emg_present, kin_present, method[t], model_status))
        movements[-1]["ml_result"] = _task_prediction(prediction, t)

    result = {
        "subject": {"participant_id": participant_id, "group_collection": group_collection,
                    "arm_label": COLLECTION_TEXT.get(group_collection, group_collection),
                    "n_trials": int(len(subj)),
                    "in_reference_dataset": in_dataset,
                    "excluded_from_healthy_reference": in_reference,
                    "emg_present": emg_present, "kin_present": kin_present,
                    "has_emg_windows": subj_prof is not None},
        "mode": "recorded_dataset_offline",
        "mapping_verified": mv["mapping_verified"],
        "channel_labels_verified": mv["channel_labels_verified"],
        "angle_labels_verified": mv["angle_labels_verified"],
        "movements": movements,
        "ml_model": model_status,
        "model_prediction": prediction,
        "reference_manifest": ref.manifest,
    }
    result["overall"] = _overall(result, mv)
    return result


def _task_prediction(pred, t):
    if pred.get("status") != "ok":
        return {"status": pred.get("status"), "reason": pred.get("message")}
    out = {"status": "ok", "origin": pred["origin"], "modes": {}}
    for mod, r in pred["modes"].items():
        if r.get("status") != "ok":
            out["modes"][mod] = {"status": r.get("status")}
            continue
        out["modes"][mod] = {"status": "ok", "algorithm_label": r["algorithm_label"], "threshold": r["threshold"],
                             **r["per_task"].get(t, {"n": 0, "verdict": None})}
    return out


def _analyse_task(ref, mv, m, t, trials, med_row, pid, in_ref, subj_prof, kin_quality,
                  emg_present, kin_present, method, model_status):
    base = {"task_index": t, "code": m["code"], "name": m["name"], "short": m["short"],
            "n_trials": int(len(trials)), "method_check": method,
            "ml_result": {"status": "not_available",
                          "reason": model_status.get("reason", "No validated model loaded.")}}
    if trials.empty:
        base.update(status="no_data", status_text=STATUS_TEXT["no_data"],
                    explanation="No trials with this TaskIndex were found in the upload.",
                    quality={"warnings": ["No trials uploaded for this movement."]})
        return base

    cal = ref.calibration(t, exclude_pid=pid if in_ref else None)
    x = med_row[ALL_COLS].to_numpy(dtype=float)[0]
    z = zscores(x, cal["centre"], cal["scale"])
    sc = modality_scores(z)
    scores = {}
    for mod in ["emg", "kin", "combined"]:
        d = float(sc[mod][0])
        cut = cal["cutoffs"][mod]
        scores[mod] = {"score": _f(d, 3), "status": classify(d, cut),
                       "cutoff": _f(cut["cutoff"], 3) if cut else None,
                       "borderline": _f(cut["borderline"], 3) if cut else None,
                       "healthy_median": _f(cut["healthy_median"], 3) if cut else None,
                       "healthy_loo_scores": cut["healthy_loo_scores"] if cut else [],
                       "coverage": _f(float(sc[mod + "_coverage"][0]), 3) if mod != "combined" else None}

    if scores["emg"]["status"] != "insufficient" and scores["kin"]["status"] != "insufficient":
        basis, head = "combined", scores["combined"]
    elif scores["kin"]["status"] != "insufficient":
        basis, head = "kin", scores["kin"]
    elif scores["emg"]["status"] != "insufficient":
        basis, head = "emg", scores["emg"]
    else:
        basis, head = None, {"status": "insufficient"}
    status = head["status"]

    # ---- display tables (untransformed values) ----
    raw_pool = ref.healthy_pool(t, exclude_pid=pid if in_ref else None, raw=True)
    raw_subj = trials[ALL_COLS].median()
    def ref_summary(col):
        v = raw_pool[col].dropna().to_numpy()
        if len(v) == 0:
            return {}
        q = np.percentile(v, [0, 25, 50, 75, 100])
        return {"ref_min": _f(q[0]), "ref_q25": _f(q[1]), "ref_median": _f(q[2]),
                "ref_q75": _f(q[3]), "ref_max": _f(q[4])}
    zmap = dict(zip(ALL_COLS, z))

    emg_channels = []
    for ch in range(1, config.N_EMG_CHANNELS + 1):
        row = {"channel": ch, "label": channel_label(ch, mv)}
        for feat in ["RMS", "MAV", "MeanFrequency", "MedianFrequency"]:
            col = f"Ch{ch}_{feat}"
            row[feat] = {"value": _f(raw_subj.get(col)), "z": _f(zmap.get(col), 2), **ref_summary(col)}
        emg_channels.append(row)
    vals = [(r["RMS"]["value"], r["channel"]) for r in emg_channels if r["RMS"]["value"] is not None]
    highest = max(vals)[1] if vals else None
    zs = [(r["RMS"]["z"], r["channel"]) for r in emg_channels if r["RMS"]["z"] is not None]

    angles = []
    for a in range(1, config.N_ANGLES_RETAINED + 1):
        row = {"angle": a, "label": angle_label(a, mv)}
        for feat in ["RangeOfMotion", "Minimum", "Maximum", "Mean", "MeanAbsoluteVelocity"]:
            col = f"Angle{a}_{feat}"
            row[feat] = {"value": _f(raw_subj.get(col)), "z": _f(zmap.get(col), 2), **ref_summary(col)}
        angles.append(row)

    angle_dev = {}
    for a in range(1, config.N_ANGLES_RETAINED + 1):
        zs_a = [abs(zmap[f"Angle{a}_{f}"]) for f in config.KIN_FEATURES if np.isfinite(zmap.get(f"Angle{a}_{f}", np.nan))]
        angle_dev[a] = {"mean_abs_z": _f(float(np.mean(np.clip(zs_a, 0, config.Z_CLIP))), 3) if zs_a else None,
                        "n_features": len(zs_a)}
    chan_dev = {}
    for ch in range(1, config.N_EMG_CHANNELS + 1):
        zs_c = [abs(zmap[f"Ch{ch}_{f}"]) for f in config.EMG_FEATURES if np.isfinite(zmap.get(f"Ch{ch}_{f}", np.nan))]
        chan_dev[ch] = {"mean_abs_z": _f(float(np.mean(np.clip(zs_c, 0, config.Z_CLIP))), 3) if zs_c else None,
                        "n_features": len(zs_c)}

    ranked = sorted([(abs(v), c, v) for c, v in zmap.items() if np.isfinite(v)], reverse=True)
    top = [{"feature": c, "label": feature_label(c, mv), "z": _f(v, 2),
            "direction": "higher" if v > 0 else "lower",
            "modality": "EMG" if c.startswith("Ch") else "Kinematic",
            "value": _f(raw_subj.get(c)), **ref_summary(c)} for _, c, v in ranked[:12]]

    # ---- EMG activation curves ----
    curves = None
    if subj_prof is not None:
        sp = subj_prof[subj_prof["TaskIndex"] == t]
        rp = ref.profiles[(ref.profiles["GroupCollection"] == "DataULdom") & (ref.profiles["TaskIndex"] == t)]
        if in_ref:
            rp = rp[rp["ParticipantID"] != pid]
        curves = []
        for ch in range(1, config.N_EMG_CHANNELS + 1):
            s_row = sp[sp["Channel"] == ch]
            r_rows = rp[rp["Channel"] == ch][emg_profiles.PROFILE_COLS].to_numpy()
            if s_row.empty or len(r_rows) == 0:
                continue
            curves.append({"channel": ch, "label": channel_label(ch, mv),
                           "subject": [_f(v, 5) for v in s_row[emg_profiles.PROFILE_COLS].to_numpy()[0]],
                           "ref_median": [_f(v, 5) for v in np.nanmedian(r_rows, axis=0)],
                           "ref_q25": [_f(v, 5) for v in np.nanpercentile(r_rows, 25, axis=0)],
                           "ref_q75": [_f(v, 5) for v in np.nanpercentile(r_rows, 75, axis=0)]})

    # ---- quality ----
    kq = _kin_quality_table(trials, kin_quality, kin_present)
    warnings = []
    if len(trials) < config.WARN_TRIALS_BELOW:
        warnings.append(f"Only {len(trials)} trial(s) available; the median is less stable.")
    emg_cov, kin_cov = scores["emg"]["coverage"], scores["kin"]["coverage"]
    if emg_present and (emg_cov or 0) < config.MIN_FEATURE_COVERAGE:
        warnings.append("Too few valid EMG features for an EMG assessment.")
    if kin_present and (kin_cov or 0) < config.MIN_FEATURE_COVERAGE:
        warnings.append(f"Too few valid kinematic features (coverage {round((kin_cov or 0)*100)}%) "
                        "for a kinematic assessment.")
    failed_angles = sorted({r["angle"] for r in kq if not r["passes"]})
    if failed_angles:
        n_bad_trials = len({r["TrialID"] for r in kq if not r["passes"]})
        warnings.append(f"Angle(s) {', '.join(map(str, failed_angles))} fell below the "
                        f"{int(config.KIN_VALID_FRACTION_THRESHOLD*100)}% valid-sample threshold in "
                        f"{n_bad_trials} of {len(trials)} trial(s); those angle features are excluded "
                        "for those trials (not filled in).")
    if not emg_present:
        warnings.append("No EMG features in the upload.")
    if not kin_present:
        warnings.append("No kinematic features in the upload.")
    if method.get(basis or "combined", {}).get("verdict") in ("weak", "not_separating"):
        warnings.append("In the reference data this movement's deviation score separated healthy "
                        "and stroke affected-arm participants only weakly; interpret with caution.")

    trial_rows = []
    for _, r in trials.iterrows():
        e = r[[c for c in EMG_COLS]].astype(float)
        k = r[[c for c in KIN_COLS]].astype(float)
        trial_rows.append({"TrialID": int(r["TrialID"]),
                           "emg_valid_features": int(np.isfinite(e).sum()),
                           "kin_valid_features": int(np.isfinite(k).sum())})

    base.update({
        "status": status, "status_text": STATUS_TEXT[status], "basis": basis,
        "scores": scores, "emg_channels": emg_channels,
        "highest_rms_channel": highest,
        "highest_rms_channel_label": channel_label(highest, mv) if highest else None,
        "largest_rms_increase": max(zs)[1] if zs else None,
        "angles": angles, "top_features": top, "emg_curves": curves,
        "angle_deviation": angle_dev, "channel_deviation": chan_dev,
        "quality": {"warnings": warnings, "kin_angle_quality": kq, "trials": trial_rows,
                    "emg_coverage": emg_cov, "kin_coverage": kin_cov,
                    "failed_angles": failed_angles},
        "reference": {"n_healthy_participants": len(cal["pids"]),
                      "excluded_self": bool(in_ref)},
    })
    base["explanation"] = explain_movement(base)
    return base


def _overall(result, mv):
    mvs = result["movements"]
    assessed = [m for m in mvs if m["status"] in ("outside", "borderline", "within")]
    def ratio(m):
        s = m["scores"][m["basis"]]
        return s["score"] / s["cutoff"] if s["cutoff"] else None
    ranking = sorted([(ratio(m), m) for m in assessed if ratio(m) is not None],
                     key=lambda x: -x[0])
    emg_flags, rom_flags = {}, {}
    for m in assessed:
        for ch in m["emg_channels"]:
            z = ch["RMS"]["z"]
            if z is not None and abs(z) >= 2:
                emg_flags.setdefault(ch["label"], []).append({"task": m["name"], "z": z})
        for a in m["angles"]:
            z = a["RangeOfMotion"]["z"]
            if z is not None and abs(z) >= 2:
                rom_flags.setdefault(a["label"], []).append({"task": m["name"], "z": z})
    counts = {s: sum(m["status"] == s for m in mvs) for s in STATUS_TEXT}
    quality = [{"task": m["name"], "warning": w} for m in mvs for w in m.get("quality", {}).get("warnings", [])]
    overall = {
        "status_counts": counts,
        "ranking": [{"task_index": m["task_index"], "name": m["name"], "status": m["status"],
                     "ratio_to_cutoff": round(r, 3)} for r, m in ranking],
        "emg_rms_flags": emg_flags, "rom_flags": rom_flags,
        "quality_warnings": quality,
    }
    overall["explanation"] = explain_overall(result, overall)
    return overall
