
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(
    r"C:\Users\saisr\OneDrive\Desktop\Codes\vscode\Post_Stroke_ML_Project"
)

DATA_DIR = PROJECT_DIR / "results" / "matched_trials"
OUTPUT_DIR = PROJECT_DIR / "results" / "data_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE = DATA_DIR / "primary_kinematic_dataset.csv"

df = pd.read_csv(FILE)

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

# Count missing values in each trial
df["MissingFeatureCount"] = (
    df[feature_columns].isna().sum(axis=1)
)

df["MissingFeaturePercentage"] = (
    df["MissingFeatureCount"] / len(feature_columns) * 100
)

df["HasMissingValues"] = (
    df["MissingFeatureCount"] > 0
)

print("=" * 70)
print("KINEMATIC MISSING-VALUE ANALYSIS")
print("=" * 70)

print("\nOverall trial statistics:")
print("Total trials:", len(df))
print("Complete trials:", (~df["HasMissingValues"]).sum())
print("Trials with missing values:", df["HasMissingValues"].sum())

print("\nMissing values by target:")
print(
    df.groupby("Target").agg(
        TotalTrials=("ParticipantID", "size"),
        CompleteTrials=("HasMissingValues", lambda x: (~x).sum()),
        IncompleteTrials=("HasMissingValues", "sum"),
        TotalMissingValues=("MissingFeatureCount", "sum")
    )
)

print("\nMissing values by participant:")
participant_report = (
    df.groupby(["Target", "ParticipantID"])
    .agg(
        TotalTrials=("ParticipantID", "size"),
        IncompleteTrials=("HasMissingValues", "sum"),
        TotalMissingValues=("MissingFeatureCount", "sum")
    )
    .reset_index()
)

print(participant_report.to_string(index=False))

print("\nMissing values by task:")
task_report = (
    df.groupby("TaskIndex")
    .agg(
        TotalTrials=("ParticipantID", "size"),
        IncompleteTrials=("HasMissingValues", "sum"),
        TotalMissingValues=("MissingFeatureCount", "sum")
    )
    .reset_index()
)

print(task_report.to_string(index=False))

# Save reports
participant_report.to_csv(
    OUTPUT_DIR / "missingness_by_participant.csv",
    index=False
)

task_report.to_csv(
    OUTPUT_DIR / "missingness_by_task.csv",
    index=False
)

df.loc[
    df["HasMissingValues"],
    KEY_COLUMNS + [
        "MissingFeatureCount",
        "MissingFeaturePercentage"
    ]
].to_csv(
    OUTPUT_DIR / "incomplete_kinematic_trials.csv",
    index=False
)

print("\nReports saved in:", OUTPUT_DIR)
print("\nMISSING-VALUE ANALYSIS COMPLETED.")
