
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent

input_file = (
    ROOT / "results" / "threshold" / "threshold_70"
    / "kinematic_trial_features.csv"
)

output_folder = (
    ROOT / "results" / "threshold" / "missingness_analysis"
)
output_folder.mkdir(parents=True, exist_ok=True)

# Read dataset
df = pd.read_csv(input_file)

# Keep only primary classification collections
df = df[
    df["GroupCollection"].isin(["DataULdom", "DataULpleg"])
].copy()

statistics = [
    "Mean",
    "Std",
    "Minimum",
    "Maximum",
    "RangeOfMotion",
    "MeanAbsoluteVelocity",
    "RMS"
]

results = []

# Inspect each trial
for _, row in df.iterrows():

    missing_angles = []

    for angle in range(1, 19):

        angle_features = [
            f"Angle{angle}_{stat}"
            for stat in statistics
        ]

        # Check whether any feature of this angle is missing
        if row[angle_features].isna().any():
            missing_angles.append(f"Angle{angle}")

    if missing_angles:

        results.append({
            "ParticipantID": row["ParticipantID"],
            "GroupCollection": row["GroupCollection"],
            "TaskIndex": row["TaskIndex"],
            "TrialID": row["TrialID"],
            "MissingAngles": ", ".join(missing_angles),
            "NumberOfMissingAngles": len(missing_angles)
        })

# Create report
result_df = pd.DataFrame(results)

print("\n========== MISSING ANGLES AT 70% ==========\n")

if not result_df.empty:
    print(result_df.to_string(index=False))

    output_file = output_folder / "missing_angles_70_primary.csv"
    result_df.to_csv(output_file, index=False)

    print(f"\nReport saved to: {output_file}")

else:
    print("No incomplete trials found.")

print("\n========== SUMMARY ==========")
print(f"Incomplete trials: {len(result_df)}")
print(
    f"Trials with missing angles: "
    f"{result_df['NumberOfMissingAngles'].sum() if not result_df.empty else 0}"
)
