"""Create small example upload files (one participant x arm each) from the
project's existing outputs, for demonstrating and testing the website.

    python scripts/make_sample_uploads.py --results "C:/.../Post_Stroke_ML_Project/results"

These participants ARE in the reference dataset; the website detects this and
removes them from the healthy reference before comparing.
"""

import argparse
from pathlib import Path

import pandas as pd

KEYS = ["ParticipantID", "GroupCollection", "TaskIndex", "TrialID"]
SAMPLES = [("ST01", "DataULpleg"), ("ST06", "DataULpleg"), ("HS02", "DataULdom"), ("ST01", "DataULnonpleg"),
           # ST03 and HS03 are held-out TEST participants of the primary split -> model predictions shown
           ("ST03", "DataULpleg"), ("HS03", "DataULdom")]
OUT = Path(__file__).resolve().parents[2] / "sample_uploads"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    res = Path(ap.parse_args().results)
    feats = pd.read_csv(res / "matched_trials" / "matched_combined_features.csv")
    feats = feats.drop(columns=[c for c in ["GroupLabel"] if c in feats.columns])
    rms = [f"Ch{c}_RMS" for c in range(1, 13)]
    win = pd.read_csv(res / "emg_features" / "emg_window_features.csv",
                      usecols=KEYS + ["WindowID", "WindowStartSample", "WindowEndSample"] + rms)
    qual = pd.read_csv(res / "threshold" / "threshold_70" / "kinematic_signal_quality.csv")
    OUT.mkdir(exist_ok=True)
    for pid, grp in SAMPLES:
        tag = f"{pid}_{grp}"
        sel = lambda d: d[(d["ParticipantID"] == pid) & (d["GroupCollection"] == grp)]
        sel(feats).to_csv(OUT / f"{tag}_features.csv", index=False)
        sel(win).to_csv(OUT / f"{tag}_emg_windows.csv", index=False)
        sel(qual).to_csv(OUT / f"{tag}_kinematic_quality.csv", index=False)
        print(tag, len(sel(feats)), "trials")


if __name__ == "__main__":
    main()
