"""Build the website's healthy/stroke reference files from the project's
already-validated outputs. Source CSVs are only READ, never modified.

Run from the backend/ folder:
    python scripts/build_reference_data.py --results "C:/.../Post_Stroke_ML_Project/results"

Inputs (relative to --results):
    matched_trials/primary_combined_dataset.csv     599 trials, 210 features (70 % threshold)
    emg_features/emg_trial_features.csv             ValidWindows / SkippedWindows
    emg_features/emg_window_features.csv            window RMS for activation curves
    threshold/threshold_70/kinematic_signal_quality.csv   per-angle valid fraction
Outputs (backend/reference_data/):
    reference_trials.csv, emg_trial_quality.csv, kin_signal_quality.csv,
    emg_participant_profiles.csv, reference_manifest.json
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402
from app.services.emg_profiles import trial_profiles, participant_profiles, feature_profiles, TIMECOURSE_FEATURES  # noqa: E402

KEYS = config.KEY_COLUMNS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="Path to the project's results/ folder")
    args = ap.parse_args()
    res = Path(args.results)
    src = {
        "primary": res / "matched_trials" / "primary_combined_dataset.csv",
        "emg_trial": res / "emg_features" / "emg_trial_features.csv",
        "emg_window": res / "emg_features" / "emg_window_features.csv",
        "kin_quality": res / "threshold" / "threshold_70" / "kinematic_signal_quality.csv",
    }
    for name, p in src.items():
        if not p.exists():
            sys.exit(f"Missing input ({name}): {p}")

    out = config.REFERENCE_DIR
    out.mkdir(parents=True, exist_ok=True)
    feats = config.emg_feature_columns() + config.kin_feature_columns()

    # 1. Trial-level reference features (primary dataset only)
    prim = pd.read_csv(src["primary"])
    missing = [c for c in KEYS + ["Target"] + feats if c not in prim.columns]
    if missing:
        sys.exit(f"Primary dataset is missing expected columns: {missing[:10]}")
    prim = prim[KEYS + ["Target"] + feats]
    assert len(prim) == 599, f"Expected 599 primary trials, got {len(prim)}"
    assert not prim.duplicated(KEYS).any(), "Duplicate trial keys in primary dataset"
    prim.to_csv(out / "reference_trials.csv", index=False)
    key_index = prim[KEYS]

    # 2. EMG trial quality
    emg_t = pd.read_csv(src["emg_trial"], usecols=KEYS + ["ValidWindows", "SkippedWindows"])
    emg_t = key_index.merge(emg_t, on=KEYS, how="left")
    emg_t.to_csv(out / "emg_trial_quality.csv", index=False)

    # 3. Kinematic per-angle quality (70 % threshold run)
    kq = pd.read_csv(src["kin_quality"])
    kq = kq.merge(key_index, on=KEYS, how="inner")
    kq = kq[~kq["AngleSignal"].isin(config.EXCLUDED_ANGLES)]
    kq[KEYS + ["AngleSignal", "ValidFraction"]].to_csv(out / "kin_signal_quality.csv", index=False)

    # 4. EMG activation curves (participant-mean, normalised time)
    tc_cols = [f"Ch{c}_{f}" for f in TIMECOURSE_FEATURES for c in range(1, config.N_EMG_CHANNELS + 1)]
    win = pd.read_csv(src["emg_window"], usecols=KEYS + ["WindowID"] + tc_cols)
    win = win.merge(key_index, on=KEYS, how="inner")
    prof = participant_profiles(trial_profiles(win))
    prof.to_csv(out / "emg_participant_profiles.csv", index=False)
    # RMS + mean/median frequency time courses for the movement view
    fprof = feature_profiles(win)
    fprof.to_csv(out / "emg_feature_profiles.csv", index=False)

    manifest = {
        "built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "kinematic_valid_fraction_threshold": config.KIN_VALID_FRACTION_THRESHOLD,
        "excluded_angles": config.EXCLUDED_ANGLES,
        "n_trials": int(len(prim)),
        "n_participants": int(prim["ParticipantID"].nunique()),
        "trials_by_collection": prim["GroupCollection"].value_counts().to_dict(),
        "missing_feature_values": int(prim[feats].isna().sum().sum()),
        "sources": {k: {"file": str(v.relative_to(res)), "sha256": sha256(v)} for k, v in src.items()},
    }
    with open(out / "reference_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))
    print(f"\nProfiles: {len(prof)} rows  ->  {out}")


if __name__ == "__main__":
    main()
