"""Train the EMG-only, kinematics-only and combined models (test = held-out
stroke patients only; healthy data trains only), and
compute the healthy vs post-stroke group statistics. Results are written to
backend/research_results/ and read by the website.

Run from the backend/ folder (takes a few minutes; Random Forest dominates):
    python scripts/run_research.py
Optional: --data path/to/primary_combined_dataset.csv  (default: reference_data/reference_trials.csv,
which is an exact copy of the project's primary_combined_dataset.csv columns)
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402
from app.research import group_stats, ml_pipeline, stroke_test  # noqa: E402

OUT = BACKEND / "research_results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.REFERENCE_DIR / "reference_trials.csv"))
    ap.add_argument("--stats-only", action="store_true", help="recompute group statistics only")
    args = ap.parse_args()

    data_path = Path(args.data)
    df = pd.read_csv(data_path)
    cols = config.emg_feature_columns() + config.kin_feature_columns()
    need = ["ParticipantID", "GroupCollection", "TaskIndex", "TrialID", "Target"] + cols
    missing = [c for c in need if c not in df.columns]
    if missing:
        sys.exit(f"Dataset lacks columns: {missing[:8]}")
    df = df[need]
    # sanity checks against the prepared dataset description
    assert set(df["Target"].unique()) == {0, 1}
    assert (df.loc[df.Target == 0, "GroupCollection"] == "DataULdom").all()
    assert (df.loc[df.Target == 1, "GroupCollection"] == "DataULpleg").all()
    assert df.groupby("ParticipantID")["Target"].nunique().max() == 1, "participant in both groups"
    print(f"Data: {len(df)} trials, {df.ParticipantID.nunique()} participants, "
          f"{len(config.emg_feature_columns())} EMG + {len(config.kin_feature_columns())} kinematic features")

    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    t0 = time.time()

    print("\n[1/2] Group statistics")
    stats, values = group_stats.compute(df)
    stats.to_csv(OUT / "group_statistics.csv", index=False)
    stats_json = {"method": group_stats.__doc__.strip(),
                  "summary": group_stats.movement_summary(stats),
                  "frequency_summary": group_stats.frequency_text(stats),
                  "table": json.loads(stats.to_json(orient="records", double_precision=6)),
                  "participant_values": values}
    with open(OUT / "group_statistics.json", "w", encoding="utf-8") as fh:
        json.dump(stats_json, fh)

    if args.stats_only:
        print("Statistics updated; models not retrained.")
        return
    print("\n[2/2] Models (stroke-only test set; healthy data used for training only)")
    mdir = OUT / "models"
    for old in mdir.glob("*.joblib"):
        old.unlink()
    res, fitted = stroke_test.run(df)
    medians = fitted.pop("task_medians")
    with open(mdir / "task_medians.json", "w", encoding="utf-8") as fh:
        json.dump(medians, fh)
    for mod, pipe in fitted.items():
        joblib.dump(pipe, mdir / f"{mod}.joblib")
    res["run"] = {"finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                  "seconds": round(time.time() - t0, 1),
                  "data_file": data_path.name,
                  "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                  "n_trials": int(len(df)),
                  "sklearn_version": sklearn.__version__, "numpy_version": np.__version__}
    allf = OUT / "all_splits_8_2.json"      # made by scripts/run_all_splits.py (slow, run separately)
    if allf.exists():
        res["all_splits"] = json.loads(allf.read_text(encoding="utf-8"))
    with open(OUT / "model_results.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh)

    print("\nResult:", res["comparison"]["headline"])
    for line in res["comparison"]["text"]:
        print(" -", line)
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
