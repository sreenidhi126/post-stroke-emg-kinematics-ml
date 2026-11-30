"""Export joint-angle TIME SERIES from the original MATLAB files, for the 3D
recorded-movement animation and angle-vs-time graphs. Nothing is interpolated.

Run from backend/ (point --data at the folder holding HS01 (1).mat ... ST10.mat):
    python scripts/extract_angle_timeseries.py --data "C:\\...\\Post_Stroke_ML_Project\\data"
    python scripts/extract_angle_timeseries.py --data "...\\data" --participants ST03 "HS01 (1)"
    python scripts/extract_angle_timeseries.py --data "...\\data" --build-reference

Outputs
  ../timeseries_exports/<ParticipantID>_angle_timeseries.csv   one row per frame, uploadable to the website
  ../timeseries_exports/extraction_issues.csv
  reference_data/angle_profiles.csv     (--build-reference) per-participant mean normalised-time
                                        curves for every collection/task/angle, used as healthy reference
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402
from app.services.angle_series import participant_profiles, read_mat_timeseries  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the participant .mat files")
    ap.add_argument("--participants", nargs="*", help="participant IDs (file stems); default all")
    ap.add_argument("--out", default=str(BACKEND.parent / "timeseries_exports"))
    ap.add_argument("--build-reference", action="store_true",
                    help="also write reference_data/angle_profiles.csv from ALL files")
    args = ap.parse_args(argv)
    data, out = Path(args.data), Path(args.out)
    files = sorted(data.glob("*.mat"))
    if not files:
        sys.exit(f"No .mat files in {data}")
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(args.participants) if args.participants else None
    all_issues, profiles = [], []
    for f in files:
        export = wanted is None or f.stem in wanted
        if not export and not args.build_reference:
            continue
        print("Reading", f.name)
        series, issues = read_mat_timeseries(f)
        all_issues += issues
        if series.empty:
            continue
        if export:
            path = out / f"{f.stem}_angle_timeseries.csv"
            series.to_csv(path, index=False)
            n_trials = series.groupby(["GroupCollection", "TaskIndex", "TrialID"]).ngroups
            print(f"  -> {path.name}: {n_trials} trials, {len(series)} frames")
        if args.build_reference:
            profiles.append(participant_profiles(series))
    pd.DataFrame(all_issues).to_csv(out / "extraction_issues.csv", index=False)
    if args.build_reference and profiles:
        prof = pd.concat(profiles, ignore_index=True)
        prof.to_csv(config.REFERENCE_DIR / "angle_profiles.csv", index=False)
        print(f"Reference profiles: {len(prof)} rows -> reference_data/angle_profiles.csv")
    print(f"Issues logged: {len(all_issues)}")


if __name__ == "__main__":
    main()
