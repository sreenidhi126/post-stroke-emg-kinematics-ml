
from pathlib import Path
import pandas as pd
import re

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"

OUTPUT = RESULTS / "data_quality" / "duplicate_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

KEY_COLUMNS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

# Columns that identify or describe a trial,
# rather than representing extracted signal features.
METADATA_COLUMNS = {
    "ParticipantID",
    "GroupCollection",
    "Task",
    "TaskIndex",
    "TrialID",
    "Target",
    "GroupLabel",
    "ValidWindows",
    "SkippedWindows",
    "TrialQuality",
    "KinFreq",
    "EMGFreq",
    "Age",
    "Gender",
    "BMI",
    "DomSide",
    "L_CA"
}

# --------------------------------------------------
# 2. DATASETS TO AUDIT
# --------------------------------------------------

DATASETS = {
    "emg_original": (
        RESULTS / "emg_features" /
        "emg_trial_features.csv"
    ),

    "kinematic_original": (
        RESULTS / "kinematic_features" /
        "kinematic_trial_features_no_angle19.csv"
    ),

    "primary_emg": (
        RESULTS / "matched_trials" /
        "primary_emg_dataset.csv"
    ),

    "primary_kinematic": (
        RESULTS / "matched_trials" /
        "primary_kinematic_dataset.csv"
    ),

    "primary_combined": (
        RESULTS / "matched_trials" /
        "primary_combined_dataset.csv"
    )
}

# --------------------------------------------------
# 3. AUDIT FUNCTION
# --------------------------------------------------

def audit_dataset(dataset_name, file_path):

    print("\n" + "=" * 65)
    print(f"AUDITING: {dataset_name}")
    print("=" * 65)

    if not file_path.exists():
        print(f"FILE NOT FOUND: {file_path}")
        return None

    df = pd.read_csv(file_path)

    print("File:", file_path.name)
    print("Dataset shape:", df.shape)

    missing_key_columns = [
        col for col in KEY_COLUMNS if col not in df.columns
    ]

    if missing_key_columns:
        print("Missing key columns:", missing_key_columns)
        return None

    # ----------------------------------------------
    # A. EXACT DUPLICATE ROWS
    # ----------------------------------------------

    exact_mask = df.duplicated(keep=False)
    exact_rows = df.loc[exact_mask].copy()

    exact_count = int(df.duplicated().sum())

    exact_rows.to_csv(
        OUTPUT / f"{dataset_name}_exact_duplicate_rows.csv",
        index=False
    )

    # ----------------------------------------------
    # B. DUPLICATE TRIAL IDENTIFIERS
    # ----------------------------------------------

    key_mask = df.duplicated(
        subset=KEY_COLUMNS,
        keep=False
    )

    duplicate_keys = df.loc[key_mask].copy()

    duplicate_key_count = int(
        df.duplicated(
            subset=KEY_COLUMNS,
            keep="first"
        ).sum()
    )

    duplicate_keys.to_csv(
        OUTPUT / f"{dataset_name}_duplicate_trial_keys.csv",
        index=False
    )

       # ----------------------------------------------
    # C. IDENTICAL FEATURE VECTORS
    # ----------------------------------------------

    # Actual kinematic features: 7 statistics per angle.
    # Angle19 is excluded.
    angle_pattern = re.compile(
        r"^Angle\d+_(Mean|Std|Minimum|Maximum|RangeOfMotion|MeanAbsoluteVelocity|RMS)$"
    )

    numeric_columns = list(
        df.select_dtypes(include="number").columns
    )

    angle_feature_columns = [
        col for col in numeric_columns
        if angle_pattern.fullmatch(col)
        and not col.startswith("Angle19_")
    ]

    if dataset_name in ["kinematic_original", "primary_kinematic"]:

        # Exactly 18 angles × 7 features = 126.
        feature_columns = angle_feature_columns

    elif dataset_name == "primary_combined":

        # 84 EMG + 126 kinematic = 210.
        emg_feature_columns = [
            col for col in numeric_columns
            if col not in METADATA_COLUMNS
            and not angle_pattern.fullmatch(col)
        ]

        feature_columns = (
            emg_feature_columns + angle_feature_columns
        )

    else:

        # EMG-only datasets.
        feature_columns = [
            col for col in numeric_columns
            if col not in METADATA_COLUMNS
        ]

    print("Identified feature columns:", len(feature_columns))

    if dataset_name in ["kinematic_original", "primary_kinematic"]:
        if len(feature_columns) != 126:
            raise ValueError(
                f"Expected 126 kinematic features, "
                f"found {len(feature_columns)}"
            )

    elif dataset_name == "primary_combined":
        if len(feature_columns) != 210:
            raise ValueError(
                f"Expected 210 combined features, "
                f"found {len(feature_columns)}"
            )

    elif dataset_name in ["emg_original", "primary_emg"]:
        if len(feature_columns) != 84:
            raise ValueError(
                f"Expected 84 EMG features, "
                f"found {len(feature_columns)}"
            )

    if not feature_columns:
        print("No numeric feature columns identified.")
        vector_rows = pd.DataFrame(columns=df.columns)
        vector_group_count = 0
        vector_extra_rows = 0

    else:
        vector_mask = df.duplicated(
            subset=feature_columns,
            keep=False
        )

        possible_vectors = df.loc[vector_mask].copy()

        if not possible_vectors.empty:

            distinct_keys = possible_vectors[
                KEY_COLUMNS
            ].drop_duplicates()

            vector_key_counts = (
                distinct_keys.groupby(
                    feature_columns,
                    dropna=False
                )
                .size()
                .reset_index(name="DistinctTrialKeys")
            )

            suspicious_vectors = vector_key_counts[
                vector_key_counts["DistinctTrialKeys"] > 1
            ]

            if not suspicious_vectors.empty:

                vector_rows = possible_vectors.merge(
                    suspicious_vectors[feature_columns],
                    on=feature_columns,
                    how="inner"
                )

            else:
                vector_rows = pd.DataFrame(
                    columns=df.columns
                )

        else:
            vector_rows = pd.DataFrame(
                columns=df.columns
            )

        vector_group_count = (
            len(suspicious_vectors)
            if not possible_vectors.empty
            else 0
        )

        vector_extra_rows = (
            len(vector_rows) - vector_group_count
            if vector_group_count > 0
            else 0
        )

    vector_rows.to_csv(
        OUTPUT / f"{dataset_name}_identical_feature_vectors.csv",
        index=False
    )

        # ----------------------------------------------
    # D. BASIC DATASET INFORMATION
    # ----------------------------------------------

    participant_count = df["ParticipantID"].nunique()

    missing_keys = int(
        df[KEY_COLUMNS].isna().any(axis=1).sum()
    )

    # ----------------------------------------------
    # E. SUMMARY
    # ----------------------------------------------

    summary = {
        "Dataset": dataset_name,
        "Rows": len(df),
        "Columns": len(df.columns),
        "Participants": participant_count,
        "FeatureColumns": len(feature_columns),
        "MissingKeyRows": missing_keys,
        "ExactDuplicateRows": exact_count,
        "RowsInExactDuplicateGroups": len(exact_rows),
        "DuplicateTrialKeys": duplicate_key_count,
        "RowsInDuplicateKeyGroups": len(duplicate_keys),
        "IdenticalFeatureVectorGroups": vector_group_count,
        "RowsInIdenticalVectorGroups": len(vector_rows)
    }

    print("\nAUDIT RESULTS")
    print("-" * 45)

    for name, value in summary.items():
        print(f"{name}: {value}")

    print("\nReports saved for:", dataset_name)

    return summary


# --------------------------------------------------
# 4. RUN ALL DATASETS
# --------------------------------------------------

all_summaries = []

for dataset_name, file_path in DATASETS.items():

    result = audit_dataset(dataset_name, file_path)

    if result is not None:
        all_summaries.append(result)


# --------------------------------------------------
# 5. SAVE OVERALL SUMMARY
# --------------------------------------------------

if all_summaries:

    summary_df = pd.DataFrame(all_summaries)

    summary_df.to_csv(
        OUTPUT / "duplicate_audit_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL DUPLICATE AUDIT SUMMARY")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print("\nAll reports saved in:")
    print(OUTPUT)

else:
    print("\nNo datasets were successfully audited.")
