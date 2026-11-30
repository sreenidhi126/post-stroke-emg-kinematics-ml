
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(
    r"C:\Users\saisr\OneDrive\Desktop\Codes\vscode\Post_Stroke_ML_Project"
)

DATA_DIR = PROJECT_DIR / "results" / "matched_trials"
OUTPUT_DIR = PROJECT_DIR / "results" / "data_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA_DIR / "primary_kinematic_dataset.csv"
)

KEY_COLUMNS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID",
    "Target"
]

feature_columns = [
    col for col in df.columns
    if col not in KEY_COLUMNS
]

# Group the seven features belonging to each angle
angles = sorted({
    col.split("_")[0]
    for col in feature_columns
})

angle_task_rows = []
angle_group_rows = []

for angle in angles:

    angle_features = [
        col for col in feature_columns
        if col.startswith(angle + "_")
    ]

    # Missing values by task and target
    for (target, task), group in df.groupby(
        ["Target", "TaskIndex"]
    ):

        missing = group[angle_features].isna().any(axis=1)

        angle_task_rows.append({
            "Angle": angle,
            "Target": target,
            "TaskIndex": task,
            "TotalTrials": len(group),
            "TrialsWithMissingAngle": int(missing.sum()),
            "MissingFeatureValues": int(
                group[angle_features].isna().sum().sum()
            )
        })

    # Missing values by participant
    for (target, participant), group in df.groupby(
        ["Target", "ParticipantID"]
    ):

        missing = group[angle_features].isna().any(axis=1)

        angle_group_rows.append({
            "Angle": angle,
            "Target": target,
            "ParticipantID": participant,
            "TotalTrials": len(group),
            "TrialsWithMissingAngle": int(missing.sum())
        })

task_report = pd.DataFrame(angle_task_rows)
participant_report = pd.DataFrame(angle_group_rows)

task_report.to_csv(
    OUTPUT_DIR / "angle_missingness_by_task.csv",
    index=False
)

participant_report.to_csv(
    OUTPUT_DIR / "angle_missingness_by_participant.csv",
    index=False
)

print("=" * 70)
print("ANGLE-LEVEL MISSINGNESS ANALYSIS")
print("=" * 70)

print("\nMissing angle measurements by angle:")
print(
    task_report.groupby("Angle").agg(
        TrialsWithMissingAngle=(
            "TrialsWithMissingAngle", "sum"
        ),
        MissingFeatureValues=(
            "MissingFeatureValues", "sum"
        )
    ).to_string()
)

print("\nMissing angle measurements by task and group:")
print(
    task_report[
        task_report["TrialsWithMissingAngle"] > 0
    ].to_string(index=False)
)

print("\nParticipants with the most missing angle measurements:")
print(
    participant_report[
        participant_report["TrialsWithMissingAngle"] > 0
    ].sort_values(
        "TrialsWithMissingAngle",
        ascending=False
    ).head(30).to_string(index=False)
)

print("\nReports saved in:", OUTPUT_DIR)
print("\nANGLE-LEVEL ANALYSIS COMPLETED.")
