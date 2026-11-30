"""Per-task "working / not working" verdicts for a stroke patient, from the
trained models (see app/research/stroke_test.py for the design).

Rule (same as in training):
  median stroke-probability of the patient's trials for a task
    below the mode's threshold -> working  (keep or progress the task)
    at / above                 -> not working (change the task)
With two sessions the verdict uses the follow-up session, and the change in
probability from the baseline session is shown next to it.
"""

import numpy as np

from app.research import results as research
from app.services.validation import session_sort_key

MOVES = {1: "Ball grasp", 2: "Big-cube grasp", 3: "Small-cube grasp", 4: "Hand-to-mouth",
         5: "Hand-to-head", 6: "Pronation–supination"}
SAME_BAND = 0.05   # probability change smaller than this is reported as "about the same"

DISCLAIMER = ("These verdicts come from a model trained on 10 healthy people and 8 stroke patients. They say whether a "
              "task's movement currently looks healthy-like or stroke-like; they are not a medical decision. Discuss "
              "any change to an exercise programme with the treating therapist.")


def _trend(b, f):
    if b is None or f is None:
        return None
    d = f - b
    if abs(d) < SAME_BAND:
        return "same"
    return "closer" if d < 0 else "further"


def build(features, pid, grp, baseline, followup, thresholds, mode):
    mine = features[(features["ParticipantID"] == pid) & (features["GroupCollection"] == grp)]
    if mine.empty:
        raise ValueError(f"{pid} / {grp} not found in this upload.")
    status, msg = research.origin_of(pid, grp)
    base = {"participant_id": pid, "group_collection": grp, "origin": status, "message": msg,
            "demo": pid.upper().startswith("DEMO_"), "disclaimer": DISCLAIMER, "mode": mode}
    if status not in ("held_out", "external", "demo"):
        return {**base, "available": False}

    if "Session" in mine.columns:
        sessions = sorted(mine["Session"].dropna().unique().tolist(), key=session_sort_key)
    else:
        sessions = []
    two = len(sessions) >= 2
    if two:
        baseline = baseline or sessions[0]
        followup = followup or sessions[-1]
        for v in (baseline, followup):
            if v not in sessions:
                raise ValueError(f"Session '{v}' not found. Available: {sessions}")
        if baseline == followup:
            raise ValueError("Baseline and follow-up must be different sessions.")
        parts = {"baseline": mine[mine["Session"] == baseline], "followup": mine[mine["Session"] == followup]}
    else:
        baseline = None
        followup = sessions[0] if sessions else None
        parts = {"followup": mine}

    per_part = {k: research.task_verdicts(v, thresholds) for k, v in parts.items()}
    modes_out = {}
    for mod in ("emg", "kin", "combined"):
        f = per_part["followup"][mod]
        if f.get("status") != "ok":
            modes_out[mod] = f
            continue
        b = per_part.get("baseline", {}).get(mod)
        tasks = {}
        for t in range(1, 7):
            ft = f["per_task"][t]
            bt = b["per_task"][t] if b else None
            fp = ft.get("median_probability")
            bp = bt.get("median_probability") if bt else None
            tasks[t] = {"followup": ft, "baseline": bt, "verdict": ft.get("verdict"),
                        "change": None if (fp is None or bp is None) else round(fp - bp, 4),
                        "trend": _trend(bp, fp)}
        modes_out[mod] = {"status": "ok", "threshold": f["threshold"], "algorithm_label": f["algorithm_label"],
                          "tasks": tasks}

    main = modes_out.get(mode, {})
    keep, change, none = [], [], []
    cards = []
    if main.get("status") == "ok":
        thr = main["threshold"]
        for t in range(1, 7):
            r = main["tasks"][t]
            v = r["verdict"]
            (keep if v == "working" else change if v == "not_working" else none).append(t)
            if v is None:
                head, detail = "No usable trials for this task", "Not enough feature data to give a verdict."
            elif v == "working":
                head = "Working → keep or progress this task"
                detail = (f"Median stroke-probability {r['followup']['median_probability']:.2f} is below the "
                          f"threshold {thr:.2f}: the movement looks close to healthy.")
            else:
                head = "Not working → change this task"
                detail = (f"Median stroke-probability {r['followup']['median_probability']:.2f} is at or above the "
                          f"threshold {thr:.2f}: the movement still looks stroke-like.")
            if r["trend"] is not None:
                word = {"closer": "moved closer to healthy", "further": "moved further from healthy",
                        "same": "about the same"}[r["trend"]]
                detail += (f" Since {baseline}: {r['baseline']['median_probability']:.2f} → "
                           f"{r['followup']['median_probability']:.2f} ({word}).")
            cards.append({"task": t, "name": MOVES[t], "verdict": v, "headline": head, "detail": detail,
                          "n": r["followup"]["n"], "trend": r["trend"], "change": r["change"],
                          "baseline_probability": r["baseline"]["median_probability"] if r["baseline"] else None,
                          "followup_probability": r["followup"].get("median_probability"),
                          "filled": r["followup"].get("filled")})
    # where the modes disagree for the same task
    disagree = []
    for t in range(1, 7):
        vs = {m: modes_out[m]["tasks"][t]["verdict"] for m in modes_out if modes_out[m].get("status") == "ok"}
        if len({v for v in vs.values() if v}) > 1:
            disagree.append(t)
    return {**base, "available": True, "sessions": sessions, "two_sessions": two,
            "baseline": baseline, "followup": followup,
            "keep": keep, "change": change, "no_verdict": none, "cards": cards,
            "modes": modes_out, "modes_disagree_on": disagree,
            "thresholds_from_training": {m: research.models()["modes"][m]["threshold"] for m in ("emg", "kin", "combined")},
            "thresholds_used": {m: modes_out[m].get("threshold") for m in modes_out},
            "same_band": SAME_BAND}
