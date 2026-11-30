"""Create CSV files for testing the website.

    python scripts/make_test_data.py --results "C:/.../Post_Stroke_ML_Project/results"

Run scripts/run_research.py first: the test patients are read from research_results/model_results.json.

test_data/stroke_test_patients_preprocessed.csv
                  ONE file: every trial of the stroke patients kept aside for testing (affected arm),
                  exactly as produced by the project's preprocessing (missing values left as they are).
test_data/per_patient/  the same patients split per person, plus their EMG window and kinematic
                  quality files (optional extras, used by the muscle/movement view).
                  No healthy files: healthy data is used for training only.
test_data/demo/   SYNTHETIC two-session files for the verdict page. Session 1 = a test patient's real
                  trials (renamed DEMO_...), Session 2 = artificially shifted copies. NOT patient data.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
from app import config  # noqa: E402
from app.services.reference import ALL_COLS, LOG_MASK, Reference  # noqa: E402

KEYS = config.KEY_COLUMNS
OUT = BACKEND.parent / "test_data"
WIN_FEATS = ["RMS", "MeanFrequency", "MedianFrequency"]

# Designed outcome of each synthetic follow-up (alpha: fraction of the gap to the healthy median closed;
# negative = moved away from healthy, 0 = same trials with small noise)
DEMO_ALPHAS = [  # applied to the 3 test patients in order
    {1: 0.0, 2: 0.0, 3: 0.65, 4: 0.0, 5: -0.35, 6: 0.0},
    {1: 0.65, 2: 0.65, 3: 0.65, 4: 0.0, 5: -0.35, 6: 0.0},
    {1: 0.0, 2: 0.0, 3: 0.65, 4: 0.65, 5: 0.0, 6: -0.35},
]


def safe(pid):
    return pid.replace(" ", "_").replace("(", "").replace(")", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    res = Path(ap.parse_args().results)
    feats = pd.read_csv(res / "matched_trials" / "matched_combined_features.csv")
    feats = feats.drop(columns=[c for c in ["GroupLabel"] if c in feats.columns])
    wcols = [f"Ch{c}_{f}" for f in WIN_FEATS for c in range(1, config.N_EMG_CHANNELS + 1)]
    win = pd.read_csv(res / "emg_features" / "emg_window_features.csv",
                      usecols=KEYS + ["WindowID", "WindowStartSample", "WindowEndSample"] + wcols)
    qual = pd.read_csv(res / "threshold" / "threshold_70" / "kinematic_signal_quality.csv")
    qual = qual[[c for c in KEYS + ["AngleSignal", "ValidFraction"] if c in qual.columns]]

    split = json.load(open(BACKEND / "research_results" / "model_results.json"))["split"]
    test_ids = split["test_stroke"]
    demo_design = {f"DEMO_{safe(p)}": {"source": (p, "DataULpleg"), "alpha": a} for p, a in zip(test_ids, DEMO_ALPHAS)}
    # every CSV written here is a complete feature file that can be uploaded on its own
    for oldname in ("real", "per_patient", "demo"):
        olddir = OUT / oldname
        if olddir.exists():
            for f in olddir.glob("*"):
                f.unlink()
            olddir.rmdir()
    for old in OUT.glob("*.csv"):
        old.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    all_feats = feats
    feats = feats[feats["ParticipantID"].isin(test_ids) & (feats["GroupCollection"] == "DataULpleg")]
    feats.to_csv(OUT / "stroke_test_patients_preprocessed.csv", index=False)
    for old in OUT.glob("*_unseen_patient_preprocessed.csv"):
        old.unlink()
    for pid in split.get("set_aside_stroke", []):
        one = all_feats[(all_feats["ParticipantID"] == pid) & (all_feats["GroupCollection"] == "DataULpleg")]
        one.to_csv(OUT / f"{safe(pid)}_unseen_patient_preprocessed.csv", index=False)
        print(f"unseen patient file: {pid} ({len(one)} trials)")
    combos = feats[["ParticipantID", "GroupCollection"]].drop_duplicates().sort_values(["ParticipantID", "GroupCollection"])
    for pid, grp in combos.itertuples(index=False):
        one = feats[(feats["ParticipantID"] == pid) & (feats["GroupCollection"] == grp)]
        one.to_csv(OUT / f"{safe(pid)}_preprocessed.csv", index=False)
    print(f"real: test patients {test_ids} ({len(feats)} trials)")

    # ---- synthetic progress demo ----
    demo = OUT / "synthetic_two_sessions"
    if demo.exists():
        for old in demo.glob("*"):
            old.unlink()
    demo.mkdir(parents=True, exist_ok=True)
    ref = Reference()
    rng = np.random.default_rng(11)
    healthy = ref.medians[ref.medians["GroupCollection"] == "DataULdom"]
    for demo_id, spec in demo_design.items():
        pid, grp = spec["source"]
        base = feats[(feats["ParticipantID"] == pid) & (feats["GroupCollection"] == grp)].copy()
        s1 = base.copy()
        s1["ParticipantID"], s1["Session"] = demo_id, "1"
        rows = []
        for t, alpha in spec["alpha"].items():
            bt = base[base["TaskIndex"] == t]
            X = bt[ALL_COLS].to_numpy(float)
            T = X.copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                T[:, LOG_MASK] = np.where(X[:, LOG_MASK] > 0, np.log10(X[:, LOG_MASK]), np.nan)
            med = np.nanmedian(T, axis=0)
            target = np.nanmedian(healthy[healthy["TaskIndex"] == t][ALL_COLS].to_numpy(float), axis=0)
            sd = np.nanstd(T, axis=0)
            new = T + alpha * (target - med) + rng.normal(0, 1, T.shape) * 0.15 * np.nan_to_num(sd)
            new[np.isnan(T)] = np.nan                                 # keep missing values missing
            out = new.copy()
            out[:, LOG_MASK] = 10 ** new[:, LOG_MASK]
            d = bt.copy()
            d[ALL_COLS] = out
            rows.append(d)
        s2 = pd.concat(rows)
        s2["ParticipantID"], s2["Session"] = demo_id, "2"
        both = pd.concat([s1, s2])
        cols = ["ParticipantID", "GroupCollection", "Session", "TaskIndex", "TrialID"] + [c for c in both.columns if c not in KEYS + ["Session"]]
        both[cols].to_csv(demo / f"{demo_id}_two_sessions_SYNTHETIC.csv", index=False)
        print(f"demo: {demo_id} from {pid} ({len(s1)} + {len(s2)} trials)")
    with open(demo / "demo_design.json", "w") as fh:
        json.dump({k: {"source_participant": v["source"][0], "arm": v["source"][1],
                       "alpha_by_task": v["alpha"],
                       "meaning": "alpha > 0: follow-up moved that fraction of the gap towards the healthy median (designed to improve); "
                                  "0: same trials with small noise (designed: no change); < 0: moved away (designed to worsen)"}
                   for k, v in demo_design.items()}, fh, indent=2)


if __name__ == "__main__":
    main()
