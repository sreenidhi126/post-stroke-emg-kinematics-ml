
import pandas as pd
import numpy as np
import re
from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\saisr\OneDrive\Desktop\Codes\vscode\Post_Stroke_ML_Project"
)

EMG_FILE = (
    PROJECT_DIR / "results" / "emg_features"
    / "emg_trial_features.csv"
)

# Use the 70% threshold kinematic features
KIN_FILE = (
    PROJECT_DIR / "results" / "threshold" / "threshold_70"
    / "kinematic_trial_features.csv"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "matched_trials"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEY_COLUMNS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("=" * 70)
print("LOADING EMG AND KINEMATIC DATASETS")
print("=" * 70)

if not EMG_FILE.exists():
    raise FileNotFoundError(f"EMG file not found: {EMG_FILE}")

if not KIN_FILE.exists():
    raise FileNotFoundError(f"Kinematic file not found: {KIN_FILE}")

emg = pd.read_csv(EMG_FILE)
kin = pd.read_csv(KIN_FILE)

print("EMG shape:", emg.shape)
print("Kinematic shape:", kin.shape)

# ============================================================
# 3. CLEAN IDENTIFIERS
# ============================================================

for df in [emg, kin]:

    for col in ["ParticipantID", "GroupCollection"]:
        df[col] = df[col].astype(str).str.strip()

# Check required columns
for name, df in [("EMG", emg), ("Kinematic", kin)]:

    missing_columns = [
        col for col in KEY_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )

# ============================================================
# 4. IDENTIFY EMG FEATURES
# ============================================================

emg_metadata = KEY_COLUMNS + [
    "Task",
    "ValidWindows",
    "SkippedWindows"
]

emg_feature_columns = [
    col for col in emg.columns
    if col not in emg_metadata
]

if len(emg_feature_columns) != 84:
    raise ValueError(
        f"Expected 84 EMG features, "
        f"found {len(emg_feature_columns)}"
    )

# ============================================================
# 5. IDENTIFY KINEMATIC FEATURES
# ============================================================

# Exactly 18 angles × 7 statistics.
# Angle19 and all metadata/quality columns are excluded.

angle_pattern = re.compile(
    r"^Angle(1[0-8]|[1-9])_"
    r"(Mean|Std|Minimum|Maximum|RangeOfMotion|MeanAbsoluteVelocity|RMS)$"
)

kin_feature_columns = [
    col for col in kin.columns
    if angle_pattern.fullmatch(col)
]

if len(kin_feature_columns) != 126:
    raise ValueError(
        f"Expected 126 kinematic features, "
        f"found {len(kin_feature_columns)}"
    )

if any(col.startswith("Angle19_") for col in kin_feature_columns):
    raise ValueError("Angle19 must not be included.")

# ============================================================
# 6. CHECK DUPLICATE TRIAL IDENTIFIERS
# ============================================================

if emg.duplicated(subset=KEY_COLUMNS).any():
    raise ValueError("Duplicate EMG trial keys detected.")

if kin.duplicated(subset=KEY_COLUMNS).any():
    raise ValueError("Duplicate kinematic trial keys detected.")

# ============================================================
# 7. MATCH EMG AND KINEMATIC TRIALS
# ============================================================

print("\nMatching EMG and kinematic trials...")

merged = emg[
    KEY_COLUMNS + emg_feature_columns
].merge(
    kin[KEY_COLUMNS + kin_feature_columns],
    on=KEY_COLUMNS,
    how="inner",
    validate="one_to_one"
)

if len(merged) != 897:
    raise ValueError(
        f"Expected 897 matched trials, found {len(merged)}"
    )

# ============================================================
# 8. HANDLE INFINITE VALUES
# ============================================================

# Convert infinite values to NaN.
# Missing values will be imputed inside training folds later.

all_feature_columns = (
    emg_feature_columns + kin_feature_columns
)

merged[all_feature_columns] = (
    merged[all_feature_columns]
    .replace([np.inf, -np.inf], np.nan)
)

# ============================================================
# 9. ADD GROUP LABELS
# ============================================================

merged["GroupLabel"] = merged["GroupCollection"].map({
    "DataULdom": "Healthy",
    "DataULpleg": "Stroke_Affected",
    "DataULnonpleg": "Stroke_NonAffected"
})

if merged["GroupLabel"].isna().any():
    raise ValueError("Unknown GroupCollection values detected.")

# ============================================================
# 10. SAVE ALL MATCHED DATASETS
# ============================================================

emg_output = merged[
    KEY_COLUMNS + ["GroupLabel"] + emg_feature_columns
]

kin_output = merged[
    KEY_COLUMNS + ["GroupLabel"] + kin_feature_columns
]

combined_output = merged[
    KEY_COLUMNS + ["GroupLabel"]
    + emg_feature_columns
    + kin_feature_columns
]

emg_output.to_csv(
    OUTPUT_DIR / "matched_emg_features.csv",
    index=False
)

kin_output.to_csv(
    OUTPUT_DIR / "matched_kinematic_features.csv",
    index=False
)

combined_output.to_csv(
    OUTPUT_DIR / "matched_combined_features.csv",
    index=False
)

# ============================================================
# 11. PRIMARY CLASSIFICATION DATASET
# Healthy vs Stroke-Affected
# ============================================================

primary = merged[
    merged["GroupCollection"].isin([
        "DataULdom",
        "DataULpleg"
    ])
].copy()

primary["Target"] = primary["GroupCollection"].map({
    "DataULdom": 0,
    "DataULpleg": 1
})

primary_emg = primary[
    KEY_COLUMNS + ["Target"] + emg_feature_columns
]

primary_kin = primary[
    KEY_COLUMNS + ["Target"] + kin_feature_columns
]

primary_combined = primary[
    KEY_COLUMNS + ["Target"]
    + emg_feature_columns
    + kin_feature_columns
]

# Save primary datasets

primary_emg.to_csv(
    OUTPUT_DIR / "primary_emg_dataset.csv",
    index=False
)

primary_kin.to_csv(
    OUTPUT_DIR / "primary_kinematic_dataset.csv",
    index=False
)

primary_combined.to_csv(
    OUTPUT_DIR / "primary_combined_dataset.csv",
    index=False
)

# ============================================================
# 12. SECONDARY NON-AFFECTED STROKE DATASET
# ============================================================

secondary = merged[
    merged["GroupCollection"] == "DataULnonpleg"
].copy()

secondary.to_csv(
    OUTPUT_DIR / "secondary_nonaffected_trials.csv",
    index=False
)

# ============================================================
# 13. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL DATASET VALIDATION")
print("=" * 70)

# Check primary class counts
class_counts = primary["Target"].value_counts().sort_index()

if len(primary) != 599:
    raise ValueError("Primary dataset should contain 599 trials.")

if class_counts.get(0, 0) != 299:
    raise ValueError("Expected 299 healthy trials.")

if class_counts.get(1, 0) != 300:
    raise ValueError("Expected 300 stroke-affected trials.")

if primary["ParticipantID"].nunique() != 20:
    raise ValueError("Expected 20 participants in primary dataset.")

# Check feature counts
assert len(emg_feature_columns) == 84
assert len(kin_feature_columns) == 126
assert len(all_feature_columns) == 210

# Check trial keys across primary datasets
for name, df in [
    ("Primary EMG", primary_emg),
    ("Primary kinematic", primary_kin),
    ("Primary combined", primary_combined)
]:

    if df.duplicated(subset=KEY_COLUMNS).any():
        raise ValueError(f"Duplicate trial keys in {name}.")

    if len(df) != 599:
        raise ValueError(f"Incorrect row count in {name}.")

# ============================================================
# 14. PRINT SUMMARY
# ============================================================

print("\nFEATURE COUNTS")
print("-" * 45)

print("EMG features:", len(emg_feature_columns))
print("Kinematic features:", len(kin_feature_columns))
print("Combined features:", len(all_feature_columns))

print("\nMATCHED TRIAL COUNTS")
print("-" * 45)

print("All matched trials:", len(merged))
print("Primary classification trials:", len(primary))
print("Secondary non-affected trials:", len(secondary))

print("\nPRIMARY CLASSIFICATION LABELS")
print("-" * 45)

print("0 = Healthy")
print("1 = Stroke affected")

print(class_counts)

print("\nPARTICIPANTS PER CLASS")
print("-" * 45)

print(
    primary.groupby("Target")["ParticipantID"].nunique()
)

print("\nMISSING FEATURE VALUES")
print("-" * 45)

print("Primary EMG:", int(primary_emg[emg_feature_columns].isna().sum().sum()))
print("Primary kinematic:", int(primary_kin[kin_feature_columns].isna().sum().sum()))
print("Primary combined:", int(primary_combined[all_feature_columns].isna().sum().sum()))

print("\nSAVED FILES")
print("-" * 45)

print(OUTPUT_DIR)

print("\n" + "=" * 70)
print("DATASET PREPARATION COMPLETED SUCCESSFULLY")
print("=" * 70)
