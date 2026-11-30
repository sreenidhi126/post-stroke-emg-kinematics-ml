
from pathlib import Path
import re
import numpy as np
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original 80% extraction, with Angle19 already excluded
FILE_80 = (
    PROJECT_ROOT
    / "results"
    / "kinematic_features"
    / "kinematic_trial_features_no_angle19.csv"
)

# New 60% extraction
FILE_60 = (
    PROJECT_ROOT
    / "results"
    / "threshold"
    / "threshold_60"
    / "kinematic_trial_features.csv"
)

# Separate comparison output folder
OUT = (
    PROJECT_ROOT
    / "results"
    / "threshold"
    / "comparison_60_80"
)

OUT.mkdir(parents=True, exist_ok=True)

# Trial identification columns
KEYS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

print("=" * 60)
print("80% VS 60% KINEMATIC THRESHOLD COMPARISON")
print("=" * 60)

for file_path in [FILE_80, FILE_60]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

print("\nBoth input files found.")

df80 = pd.read_csv(FILE_80)
df60 = pd.read_csv(FILE_60)

print("\nOriginal 80% dataset shape:", df80.shape)
print("New 60% dataset shape:", df60.shape)

# ============================================================
# 3. IDENTIFY COMMON FEATURE COLUMNS
# ============================================================

# Keep the 18 angles and exclude Angle19.
# Each angle should have seven features.

pattern = re.compile(r"^Angle(\d+)_")

def get_angle_features(df):
    return [
        col for col in df.columns
        if pattern.match(col)
        and int(pattern.match(col).group(1)) != 19
    ]

features80 = get_angle_features(df80)
features60 = get_angle_features(df60)

common_features = sorted(
    set(features80).intersection(features60),
    key=lambda x: (
        int(pattern.match(x).group(1)),
        x
    )
)

print("\n80% angle feature columns:", len(features80))
print("60% angle feature columns:", len(features60))
print("Common angle feature columns:", len(common_features))

if len(common_features) != 126:
    raise ValueError(
        "Expected 126 common features "
        "(18 angles x 7 features), but found "
        f"{len(common_features)}."
    )

# ============================================================
# 4. CHECK TRIAL IDENTIFIERS
# ============================================================

for name, df in [("80%", df80), ("60%", df60)]:

    missing_keys = df[KEYS].isna().sum().sum()

    duplicate_keys = df.duplicated(
        subset=KEYS
    ).sum()

    print(f"\n{name} identifier check:")
    print("Missing identifier values:", missing_keys)
    print("Duplicate trial keys:", duplicate_keys)

    if missing_keys > 0 or duplicate_keys > 0:
        raise ValueError(
            f"{name} dataset has invalid trial identifiers."
        )

# ============================================================
# 5. SELECT AND PREPARE DATASETS
# ============================================================

df80 = df80[KEYS + common_features].copy()
df60 = df60[KEYS + common_features].copy()

# Convert feature values to numeric.
for col in common_features:
    df80[col] = pd.to_numeric(
        df80[col], errors="coerce"
    )

    df60[col] = pd.to_numeric(
        df60[col], errors="coerce"
    )

# ============================================================
# 6. MATCH THE SAME TRIALS
# ============================================================

matched = df80.merge(
    df60,
    on=KEYS,
    how="outer",
    suffixes=("_80", "_60"),
    indicator=True,
    validate="one_to_one"
)

print("\nTrial matching results:")
print(matched["_merge"].value_counts().to_string())

if not (matched["_merge"] == "both").all():
    raise ValueError(
        "The 80% and 60% datasets do not contain "
        "exactly the same trial keys."
    )

matched = matched.drop(columns=["_merge"])

# ============================================================
# 7. CALCULATE MISSINGNESS FOR EACH TRIAL
# ============================================================

feature_columns_80 = [
    f"{col}_80" for col in common_features
]

feature_columns_60 = [
    f"{col}_60" for col in common_features
]

matched["MissingFeatures_80"] = (
    matched[feature_columns_80].isna().sum(axis=1)
)

matched["MissingFeatures_60"] = (
    matched[feature_columns_60].isna().sum(axis=1)
)

matched["Complete_80"] = (
    matched["MissingFeatures_80"] == 0
)

matched["Complete_60"] = (
    matched["MissingFeatures_60"] == 0
)

matched["NewlyAvailableFeatures"] = (
    matched["MissingFeatures_80"]
    - matched["MissingFeatures_60"]
)

# ============================================================
# 8. OVERALL COMPARISON
# ============================================================

def calculate_summary(df, feature_columns, threshold):

    missing_values = (
        df[feature_columns].isna().sum().sum()
    )

    total_values = (
        len(df) * len(feature_columns)
    )

    complete_trials = (
        df[feature_columns].notna().all(axis=1).sum()
    )

    partial_trials = len(df) - complete_trials

    return {
        "Threshold": threshold,
        "TotalTrials": len(df),
        "CompleteTrials": complete_trials,
        "PartialTrials": partial_trials,
        "MissingFeatureValues": missing_values,
        "TotalFeatureValues": total_values,
        "MissingPercentage": (
            missing_values / total_values * 100
            if total_values else 0
        ),
        "CompleteTrialPercentage": (
            complete_trials / len(df) * 100
            if len(df) else 0
        )
    }


summary80 = calculate_summary(
    matched,
    feature_columns_80,
    "80%"
)

summary60 = calculate_summary(
    matched,
    feature_columns_60,
    "60%"
)

overall = pd.DataFrame([
    summary80,
    summary60
])

overall.to_csv(
    OUT / "overall_threshold_comparison.csv",
    index=False
)

print("\n========== OVERALL COMPARISON ==========")
print(overall.to_string(index=False))

# ============================================================
# 9. COMPARISON BY COLLECTION
# ============================================================

def grouped_comparison(group_columns):

    rows = []

    for group_values, group_df in matched.groupby(
        group_columns,
        dropna=False
    ):

        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row = dict(zip(group_columns, group_values))

        for threshold, feature_columns in [
            ("80", feature_columns_80),
            ("60", feature_columns_60)
        ]:

            missing = (
                group_df[feature_columns].isna().sum().sum()
            )

            total = len(group_df) * len(feature_columns)

            complete = (
                group_df[feature_columns]
                .notna()
                .all(axis=1)
                .sum()
            )

            row[f"Trials_{threshold}"] = len(group_df)
            row[f"CompleteTrials_{threshold}"] = complete
            row[f"PartialTrials_{threshold}"] = (
                len(group_df) - complete
            )

            row[f"MissingValues_{threshold}"] = missing

            row[f"MissingPercentage_{threshold}"] = (
                missing / total * 100 if total else 0
            )

        rows.append(row)

    return pd.DataFrame(rows)


collection_summary = grouped_comparison(
    ["GroupCollection"]
)

task_summary = grouped_comparison(
    ["TaskIndex"]
)

participant_summary = grouped_comparison(
    ["ParticipantID", "GroupCollection"]
)

collection_summary.to_csv(
    OUT / "comparison_by_collection.csv",
    index=False
)

task_summary.to_csv(
    OUT / "comparison_by_task.csv",
    index=False
)

participant_summary.to_csv(
    OUT / "comparison_by_participant.csv",
    index=False
)

# ============================================================
# 10. FEATURE-LEVEL MISSINGNESS COMPARISON
# ============================================================

feature_rows = []

for feature in common_features:

    missing80 = matched[f"{feature}_80"].isna().sum()
    missing60 = matched[f"{feature}_60"].isna().sum()

    newly_available = (
        matched[f"{feature}_80"].isna()
        & matched[f"{feature}_60"].notna()
    ).sum()

    feature_rows.append({
        "Feature": feature,
        "Missing_80": missing80,
        "Missing_60": missing60,
        "NewlyAvailableAt60": newly_available
    })

feature_summary = pd.DataFrame(feature_rows)

feature_summary.to_csv(
    OUT / "comparison_by_feature.csv",
    index=False
)

# ============================================================
# 11. SAVE TRIAL-LEVEL COMPARISON
# ============================================================

trial_columns = (
    KEYS
    + [
        "MissingFeatures_80",
        "MissingFeatures_60",
        "Complete_80",
        "Complete_60",
        "NewlyAvailableFeatures"
    ]
)

matched[trial_columns].to_csv(
    OUT / "comparison_by_trial.csv",
    index=False
)

# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n========== COLLECTION COMPARISON ==========")
print(collection_summary.to_string(index=False))

print("\n========== TASK COMPARISON ==========")
print(task_summary.to_string(index=False))

print("\n========== FEATURE COMPARISON ==========")
print(feature_summary.to_string(index=False))

print("\n========== FINAL OBSERVATIONS ==========")

print(
    "\nAdditional feature values available at 60%:",
    matched["NewlyAvailableFeatures"].sum()
)

print(
    "Trials complete at 80%:",
    matched["Complete_80"].sum()
)

print(
    "Trials complete at 60%:",
    matched["Complete_60"].sum()
)

print(
    "Trials changing from partial to complete:",
    (
        (~matched["Complete_80"])
        & matched["Complete_60"]
    ).sum()
)

print("\nComparison files saved in:")
print(OUT)

print("\n60% VS 80% COMPARISON COMPLETED")
