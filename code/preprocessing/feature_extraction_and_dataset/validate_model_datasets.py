import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(
    r"C:\Users\saisr\OneDrive\Desktop\Codes\vscode\Post_Stroke_ML_Project"
)

DATA_DIR = PROJECT_DIR / "results" / "matched_trials"
OUTPUT_DIR = PROJECT_DIR / "results" / "data_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "EMG": "primary_emg_dataset.csv",
    "Kinematic": "primary_kinematic_dataset.csv",
    "Combined": "primary_combined_dataset.csv"
}

KEY_COLUMNS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

all_missing_reports = []

print("=" * 70)
print("MODEL DATASET VALIDATION")
print("=" * 70)

for dataset_name, filename in FILES.items():

    file_path = DATA_DIR / filename
    df = pd.read_csv(file_path)

    print(f"\n{'-' * 60}")
    print(f"{dataset_name.upper()} DATASET")
    print(f"{'-' * 60}")

    print("Shape:", df.shape)
    print("Participants:", df["ParticipantID"].nunique())
    print("Trials:", len(df))

    print("\nTarget distribution:")
    print(df["Target"].value_counts().sort_index())

    print("\nParticipant distribution:")
    print(
        df.groupby("Target")["ParticipantID"].nunique()
    )

    # Identify feature columns
    excluded_columns = KEY_COLUMNS + ["Target"]

    feature_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    # Check feature data types
    non_numeric = [
        col for col in feature_columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    print("\nFeature count:", len(feature_columns))
    print("Non-numeric feature columns:", len(non_numeric))

    if non_numeric:
        print("Non-numeric columns:", non_numeric)

    # Missing values
    missing_counts = df[feature_columns].isna().sum()

    # Infinite values in numeric features
    numeric_features = df[feature_columns].select_dtypes(
        include=[np.number]
    )

    infinite_counts = pd.Series(
        np.isinf(numeric_features).sum(),
        index=numeric_features.columns
    )

    missing_report = pd.DataFrame({
        "Dataset": dataset_name,
        "Feature": feature_columns,
        "Missing_Count": [
            int(missing_counts[col]) for col in feature_columns
        ],
        "Missing_Percentage": [
            float(missing_counts[col] / len(df) * 100)
            for col in feature_columns
        ],
        "Infinite_Count": [
            int(infinite_counts.get(col, 0))
            for col in feature_columns
        ]
    })

    all_missing_reports.append(missing_report)

    print("\nTotal missing feature values:",
          int(missing_counts.sum()))

    print("Features with missing values:",
          int((missing_counts > 0).sum()))

    print("Total infinite feature values:",
          int(infinite_counts.sum()))

    print("\nTop 10 features with missing values:")
    print(
        missing_report.sort_values(
            "Missing_Count",
            ascending=False
        ).head(10).to_string(index=False)
    )

    # Check duplicate trial identifiers
    duplicate_count = df.duplicated(
        subset=KEY_COLUMNS
    ).sum()

    print("\nDuplicate trial keys:", duplicate_count)

    # Save a copy of each dataset's missingness report
    missing_report.to_csv(
        OUTPUT_DIR / f"{dataset_name.lower()}_missingness_report.csv",
        index=False
    )

# Combine all feature-level reports
combined_report = pd.concat(
    all_missing_reports,
    ignore_index=True
)

combined_report.to_csv(
    OUTPUT_DIR / "all_model_missingness_report.csv",
    index=False
)

# Verify that the three datasets contain identical trial keys
print("\n" + "=" * 70)
print("CROSS-DATASET TRIAL CONSISTENCY")
print("=" * 70)

datasets = {
    name: pd.read_csv(DATA_DIR / filename)
    for name, filename in FILES.items()
}

reference_keys = (
    datasets["EMG"][KEY_COLUMNS]
    .sort_values(KEY_COLUMNS)
    .reset_index(drop=True)
)

for name in ["Kinematic", "Combined"]:

    current_keys = (
        datasets[name][KEY_COLUMNS]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    print(
        f"{name} keys match EMG:",
        reference_keys.equals(current_keys)
    )

print("\nReports saved in:", OUTPUT_DIR)
print("\nMODEL DATASET VALIDATION COMPLETED.")