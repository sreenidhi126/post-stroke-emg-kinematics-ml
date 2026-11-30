"""Colour-coded activity / deviation / quality maps for the 3D view.

Every colour comes from a computed number with a stated rule. Three separate
modes, never merged into one score:
  A  EMG activation   (RMS per channel)
  B  Kinematic deviation (per joint angle)
  C  Data quality     (valid measurements per angle / channel)
Two sources:
  group      healthy (10) vs post-stroke (10) participants, from group_statistics
  recording  an uploaded recording vs the healthy reference (robust z-scores)
"""

import numpy as np

from app import config

LEVELS = ["green", "yellow", "orange", "red"]
Z_BINS = [1.0, 2.0, 3.0]            # |z|: <1 green, 1-2 yellow, 2-3 orange, >=3 red
DELTA_BINS = [0.147, 0.33, 0.474]   # |Cliff's delta|: negligible / small / medium / large
QUALITY_BINS = [0.95, 0.80, 0.50]   # fraction valid: >=95% green, 80-95 yellow, 50-80 orange, <50 red

RULES = {
    "recording_z": "Mean |robust z| of the joint's (or channel's) features versus the healthy reference for this movement: "
                   "< 1 green, 1–2 yellow, 2–3 orange, ≥ 3 red (|z| capped at 6).",
    "group_delta": "Median |Cliff's δ| between post-stroke and healthy participants over the joint's (or channel's) features: "
                   "< 0.147 green (negligible), < 0.33 yellow (small), < 0.474 orange (medium), ≥ 0.474 red (large).",
    "quality": "Share of trials in which the angle (or channel) had valid features: ≥ 95% green, 80–95% yellow, "
               "50–80% orange, < 50% red, no trials grey.",
}


def level(value, bins, reverse=False):
    if value is None or not np.isfinite(value):
        return "grey"
    if reverse:   # quality: higher is better
        for i, b in enumerate(bins):
            if value >= b:
                return LEVELS[i]
        return LEVELS[-1]
    for i, b in enumerate(bins):
        if value < b:
            return LEVELS[i]
    return LEVELS[-1]


def _angle_meta(mv, a):
    k = str(a)
    return {"angle": a, "name": mv["angle_labels"].get(k, f"Angle{a}"),
            "description": mv.get("angle_descriptions", {}).get(k), "region": mv.get("angle_regions", {}).get(k)}


def group_maps(stats_scope, ref_trials, task, mv):
    rows = {r["feature"]: r for r in stats_scope["table"]}
    angles, channels = [], []
    tt = ref_trials[ref_trials["TaskIndex"] == task]
    for a in range(1, config.N_ANGLES_RETAINED + 1):
        ds = [abs(rows[f"Angle{a}_{f}"]["cliffs_delta"]) for f in config.KIN_FEATURES
              if rows.get(f"Angle{a}_{f}") and rows[f"Angle{a}_{f}"]["cliffs_delta"] is not None]
        md = float(np.median(ds)) if ds else None
        cols = [f"Angle{a}_{f}" for f in config.KIN_FEATURES]
        valid = float(tt[cols].notna().any(axis=1).mean()) if len(tt) else None
        rom = rows.get(f"Angle{a}_RangeOfMotion", {})
        angles.append({**_angle_meta(mv, a),
                       "deviation": md, "deviation_level": level(md, DELTA_BINS),
                       "rom_delta": rom.get("cliffs_delta"), "rom_q": rom.get("q"),
                       "healthy_rom_median": rom.get("healthy_median"), "stroke_rom_median": rom.get("stroke_median"),
                       "valid_fraction": valid, "quality_level": level(valid, QUALITY_BINS, reverse=True)})
    for ch in range(1, config.N_EMG_CHANNELS + 1):
        r = rows.get(f"Ch{ch}_RMS", {})
        ds = [abs(rows[f"Ch{ch}_{f}"]["cliffs_delta"]) for f in config.EMG_FEATURES
              if rows.get(f"Ch{ch}_{f}") and rows[f"Ch{ch}_{f}"]["cliffs_delta"] is not None]
        md = float(np.median(ds)) if ds else None
        valid = float(tt[[f"Ch{ch}_{f}" for f in config.EMG_FEATURES]].notna().all(axis=1).mean()) if len(tt) else None
        channels.append({"channel": ch, "label": f"Channel {ch}",
                         "healthy_rms_median": r.get("healthy_median"), "stroke_rms_median": r.get("stroke_median"),
                         "rms_delta": r.get("cliffs_delta"), "rms_q": r.get("q"),
                         "deviation": md, "deviation_level": level(md, DELTA_BINS),
                         "valid_fraction": valid, "quality_level": level(valid, QUALITY_BINS, reverse=True)})
    # relative activation: each channel's share of the summed median RMS within a group
    for key in ("healthy_rms_median", "stroke_rms_median"):
        tot = sum(c[key] for c in channels if c[key] is not None)
        for c in channels:
            c[key.replace("_median", "_share")] = (c[key] / tot) if (c[key] is not None and tot) else None
    return {"source": "group", "task": task, "angles": angles, "channels": channels,
            "rules": {"deviation": RULES["group_delta"], "quality": RULES["quality"]}}


def recording_maps(movement, mv):
    if movement.get("status") == "no_data":
        return None
    angles, channels = [], []
    q = movement["quality"]["kin_angle_quality"]
    for a in range(1, config.N_ANGLES_RETAINED + 1):
        d = movement["angle_deviation"].get(a) or movement["angle_deviation"].get(str(a)) or {}
        cells = [c for c in q if c["angle"] == a]
        valid = (sum(c["passes"] for c in cells) / len(cells)) if cells else None
        row = next((x for x in movement["angles"] if x["angle"] == a), {})
        angles.append({**_angle_meta(mv, a), "deviation": d.get("mean_abs_z"), "n_features": d.get("n_features"),
                       "deviation_level": level(d.get("mean_abs_z"), Z_BINS),
                       "rom": row.get("RangeOfMotion", {}).get("value"), "rom_z": row.get("RangeOfMotion", {}).get("z"),
                       "healthy_rom_median": row.get("RangeOfMotion", {}).get("ref_median"),
                       "valid_fraction": valid, "quality_level": level(valid, QUALITY_BINS, reverse=True)})
    rms_vals = [c["RMS"]["value"] for c in movement["emg_channels"] if c["RMS"]["value"] is not None]
    tot = sum(rms_vals) if rms_vals else 0
    for c in movement["emg_channels"]:
        d = movement["channel_deviation"].get(c["channel"]) or movement["channel_deviation"].get(str(c["channel"])) or {}
        v = c["RMS"]["value"]
        n_valid = sum(1 for t in movement["quality"]["trials"] if t["emg_valid_features"] > 0)
        channels.append({"channel": c["channel"], "label": c["label"], "rms": v, "rms_z": c["RMS"]["z"],
                         "healthy_rms_median": c["RMS"].get("ref_median"),
                         "share": (v / tot) if (v is not None and tot) else None,
                         "deviation": d.get("mean_abs_z"), "deviation_level": level(d.get("mean_abs_z"), Z_BINS),
                         "valid_fraction": (n_valid / len(movement["quality"]["trials"])) if (movement["quality"]["trials"] and v is not None) else None,
                         "quality_level": level((n_valid / len(movement["quality"]["trials"])) if (movement["quality"]["trials"] and v is not None) else None, QUALITY_BINS, reverse=True)})
    return {"source": "recording", "task": movement["task_index"], "angles": angles, "channels": channels,
            "rules": {"deviation": RULES["recording_z"], "quality": RULES["quality"]}}
