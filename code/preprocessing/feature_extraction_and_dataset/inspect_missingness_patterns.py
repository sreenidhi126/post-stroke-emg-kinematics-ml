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
    "TrialID"
]

feature_columns = [
    col for col in df.columns
    if col not in KEY_COLUMNS + ["Target"]
]

# Count missing features per trial without modifying the original data
missing_count = df[feature_columns].isna().sum(axis=1)

trial_report = df[KEY_COLUMNS + ["Target"]].copy()
trial_report["MissingFeatureCount"] = missing_count
trial_report["MissingFeaturePercentage"] = (
    missing_count / len(feature_columns) * 100
)

# Feature-level missingness by task
task_feature_report = (
    df.groupby("TaskIndex")[feature_columns]
    .agg(lambda column: column.isna().sum())
    .T
)

task_feature_report.to_csv(
    OUTPUT_DIR / "missing_features_by_task.csv"
)

# Feature-level missingness by participant
participant_feature_report = (
    df.groupby("ParticipantID")[feature_columns]
    .agg(lambda column: column.isna().sum())
    .T
)

participant_feature_report.to_csv(
    OUTPUT_DIR / "missing_features_by_participant.csv"
)

# Save trial-level missingness
trial_report.to_csv(
    OUTPUT_DIR / "trial_missingness_details.csv",
    index=False
)

print("=" * 70)
print("MISSINGNESS PATTERN INVESTIGATION")
print("=" * 70)

print("\nTask 5 incomplete trials:")
print(
    trial_report[
        (trial_report["TaskIndex"] == 5)
        & (trial_report["MissingFeatureCount"] > 0)
    ].to_string(index=False)
)

print("\nFeatures with most missing values:")
feature_missing = df[feature_columns].isna().sum()
print(
    feature_missing[
        feature_missing > 0
    ].sort_values(ascending=False).head(20)
)

print("\nMissing values by target and task:")
print(
    trial_report.groupby(
        ["Target", "TaskIndex"]
    ).agg(
        TotalTrials=("ParticipantID", "size"),
        IncompleteTrials=(
            "MissingFeatureCount",
            lambda x: (x > 0).sum()
        ),
        MissingFeatureValues=(
            "MissingFeatureCount",
            "sum"
        )
    )
)

print("\nReports saved in:", OUTPUT_DIR)
print("\nMISSINGNESS PATTERN INVESTIGATION COMPLETED.")