
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(
    r"C:\Users\saisr\OneDrive\Desktop\Codes\vscode\Post_Stroke_ML_Project"
)

EMG_FILE = (
    PROJECT_DIR / "results" / "emg_features"
    / "emg_trial_features.csv"
)

KIN_FILE = (
    PROJECT_DIR / "results" / "kinematic_features"
    / "kinematic_trial_features_no_angle19.csv"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "data_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEY_COLUMNS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

# Load datasets
emg = pd.read_csv(EMG_FILE)
kin = pd.read_csv(KIN_FILE)

# Clean whitespace in participant and collection identifiers
for df in [emg, kin]:
    df["ParticipantID"] = df["ParticipantID"].astype(str).str.strip()
    df["GroupCollection"] = df["GroupCollection"].astype(str).str.strip()

print("=" * 70)
print("TRIAL MATCHING VALIDATION")
print("=" * 70)

# Check required columns
for name, df in [("EMG", emg), ("KINEMATIC", kin)]:
    missing_columns = [c for c in KEY_COLUMNS if c not in df.columns]

    if missing_columns:
        raise ValueError(f"{name} is missing columns: {missing_columns}")

# Check missing identifiers
print("\nMissing identifier values:")
for name, df in [("EMG", emg), ("KINEMATIC", kin)]:
    print(name, df[KEY_COLUMNS].isna().sum().to_dict())

# Check duplicate trial keys
print("\nDuplicate trial keys:")
print("EMG:", emg.duplicated(subset=KEY_COLUMNS).sum())
print("Kinematic:", kin.duplicated(subset=KEY_COLUMNS).sum())

# Check participant and collection counts
print("\nParticipant counts:")
print("EMG:", emg["ParticipantID"].nunique())
print("Kinematic:", kin["ParticipantID"].nunique())

print("\nCollection counts:")
print("EMG:\n", emg["GroupCollection"].value_counts())
print("Kinematic:\n", kin["GroupCollection"].value_counts())

# Compare exact trial keys
emg_keys = emg[KEY_COLUMNS].drop_duplicates()
kin_keys = kin[KEY_COLUMNS].drop_duplicates()

comparison = emg_keys.merge(
    kin_keys,
    on=KEY_COLUMNS,
    how="outer",
    indicator=True
)

print("\nTrial matching results:")
print(comparison["_merge"].value_counts())

matched = comparison[comparison["_merge"] == "both"]
emg_only = comparison[comparison["_merge"] == "left_only"]
kin_only = comparison[comparison["_merge"] == "right_only"]

print("\nMatched trials:", len(matched))
print("EMG-only trials:", len(emg_only))
print("Kinematic-only trials:", len(kin_only))

# Save detailed reports
comparison.to_csv(
    OUTPUT_DIR / "trial_matching_report.csv",
    index=False
)

emg_only.to_csv(
    OUTPUT_DIR / "emg_only_unmatched_trials.csv",
    index=False
)

kin_only.to_csv(
    OUTPUT_DIR / "kinematic_only_unmatched_trials.csv",
    index=False
)

# Compare task indices
print("\nTask index counts:")
print("EMG:\n", emg["TaskIndex"].value_counts().sort_index())
print("Kinematic:\n", kin["TaskIndex"].value_counts().sort_index())

# Compare collection-task trial counts
print("\nCollection and task counts:")

emg_counts = (
    emg.groupby(["GroupCollection", "TaskIndex"])
    .size()
    .rename("EMG_Count")
)

kin_counts = (
    kin.groupby(["GroupCollection", "TaskIndex"])
    .size()
    .rename("Kinematic_Count")
)

count_comparison = pd.concat(
    [emg_counts, kin_counts],
    axis=1
).fillna(0).astype(int)

count_comparison["Counts_Match"] = (
    count_comparison["EMG_Count"]
    == count_comparison["Kinematic_Count"]
)

print(count_comparison)

count_comparison.to_csv(
    OUTPUT_DIR / "collection_task_trial_counts.csv"
)

print("\nReports saved in:", OUTPUT_DIR)

print("\nTRIAL MATCHING CHECK COMPLETED.")
