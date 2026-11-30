
import pandas as pd
from pathlib import Path

BASE = Path("results/kinematic_features")

df = pd.read_csv(
    BASE / "kinematic_trial_features.csv"
)

# Exclude metadata and quality fields
feature_cols = [
    c for c in df.columns
    if c.startswith("Angle")
]

# Count available and missing feature values per trial
df["MissingValues"] = df[feature_cols].isna().sum(axis=1)

df["AvailableValues"] = (
    len(feature_cols) - df["MissingValues"]
)

df["FeatureCompletenessPercent"] = (
    df["AvailableValues"] / len(feature_cols) * 100
)

# --------------------------------------------------
# 1. Task 5 by participant and collection
# --------------------------------------------------

print("\n========== TASK 5 PARTICIPANT COMPLETENESS ==========")

task5 = df[df["TaskIndex"] == 5].copy()

report = (
    task5.groupby(
        ["GroupCollection", "ParticipantID"]
    )
    .agg(
        Trials=("TrialID", "count"),
        SufficientTrials=(
            "TrialQuality",
            lambda x: (x == "Sufficient").sum()
        ),
        PartialTrials=(
            "TrialQuality",
            lambda x: (x == "Partial").sum()
        ),
        MeanCompleteness=(
            "FeatureCompletenessPercent", "mean"
        ),
        MissingValues=("MissingValues", "sum")
    )
    .reset_index()
)

print(report.to_string(index=False))

# --------------------------------------------------
# 2. Compare all tasks by collection
# --------------------------------------------------

print("\n========== TASK COMPLETENESS BY COLLECTION ==========")

summary = (
    df.groupby(["GroupCollection", "TaskIndex"])
    .agg(
        Trials=("TrialID", "count"),
        SufficientTrials=(
            "TrialQuality",
            lambda x: (x == "Sufficient").sum()
        ),
        PartialTrials=(
            "TrialQuality",
            lambda x: (x == "Partial").sum()
        ),
        MeanCompleteness=(
            "FeatureCompletenessPercent", "mean"
        )
    )
    .reset_index()
)

summary["PartialPercentage"] = (
    summary["PartialTrials"] / summary["Trials"] * 100
)

print(summary.to_string(index=False))

# --------------------------------------------------
# 3. Save results
# --------------------------------------------------

report.to_csv(
    BASE / "task5_participant_completeness.csv",
    index=False
)

summary.to_csv(
    BASE / "task_completeness_by_collection.csv",
    index=False
)

print("\nReports saved successfully.")
