
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

KEYS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

FILES = {
    "60": ROOT / "results/threshold/threshold_60/kinematic_trial_features.csv",
    "70": ROOT / "results/threshold/threshold_70/kinematic_trial_features.csv",
    "80": ROOT / "results/kinematic_features/kinematic_trial_features_no_angle19.csv",
    "90": ROOT / "results/threshold/threshold_90/kinematic_trial_features.csv",
}

OUT = ROOT / "results/threshold/comparison_60_70_80_90"
OUT.mkdir(parents=True, exist_ok=True)

pattern = re.compile(
    r"^Angle(\d+)_(Mean|Std|Minimum|Maximum|RangeOfMotion|MeanAbsoluteVelocity|RMS)$"
)

datasets = {}
feature_sets = {}

for threshold, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")

    df = pd.read_csv(path)

    if df[KEYS].isna().any().any():
        raise ValueError(f"Missing trial identifiers in {threshold}%")

    if df.duplicated(subset=KEYS).any():
        raise ValueError(f"Duplicate trial identifiers in {threshold}%")

    features = [
        c for c in df.columns
        if pattern.match(c) and int(pattern.match(c).group(1)) != 19
    ]

    datasets[threshold] = df[KEYS + features].copy()
    feature_sets[threshold] = set(features)

    print(
        f"{threshold}%: rows={len(df)}, "
        f"18-angle features={len(features)}"
    )

common_features = sorted(
    set.intersection(*feature_sets.values()),
    key=lambda c: (
        int(pattern.match(c).group(1)),
        pattern.match(c).group(2)
    )
)

if len(common_features) != 126:
    raise ValueError(
        f"Expected 126 common features, found {len(common_features)}"
    )

print("\nAll four thresholds contain the same 126 features.")

# Check that every threshold contains exactly the same trial keys.
reference = datasets["80"][KEYS].sort_values(KEYS).reset_index(drop=True)

for threshold, df in datasets.items():
    current = df[KEYS].sort_values(KEYS).reset_index(drop=True)

    if not reference.equals(current):
        raise ValueError(
            f"Trial identifiers differ in {threshold}% dataset."
        )

print("All four datasets contain identical trial identifiers.")

# Convert features to numeric and calculate missingness.
for threshold, df in datasets.items():
    for col in common_features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    datasets[threshold] = df

overall_rows = []

for threshold, df in datasets.items():
    missing = int(df[common_features].isna().sum().sum())
    total = len(df) * len(common_features)
    complete = int(df[common_features].notna().all(axis=1).sum())

    overall_rows.append({
        "Threshold": int(threshold),
        "TotalTrials": len(df),
        "CompleteTrials": complete,
        "PartialTrials": len(df) - complete,
        "MissingFeatureValues": missing,
        "TotalFeatureValues": total,
        "MissingPercentage": missing / total * 100,
        "CompleteTrialPercentage": complete / len(df) * 100
    })

overall = pd.DataFrame(overall_rows).sort_values("Threshold")
overall.to_csv(OUT / "overall_comparison.csv", index=False)

print("\n========== OVERALL COMPARISON ==========")
print(overall.to_string(index=False))

# Grouped comparisons.
for group_col, filename in [
    ("GroupCollection", "by_collection.csv"),
    ("TaskIndex", "by_task.csv"),
    ("ParticipantID", "by_participant.csv")
]:
    rows = []

    for group_value in sorted(
        datasets["80"][group_col].dropna().unique()
    ):
        row = {group_col: group_value}

        for threshold, df in datasets.items():
            subset = df[df[group_col] == group_value]
            complete = int(
                subset[common_features].notna().all(axis=1).sum()
            )
            missing = int(
                subset[common_features].isna().sum().sum()
            )

            row[f"Trials_{threshold}"] = len(subset)
            row[f"Complete_{threshold}"] = complete
            row[f"Partial_{threshold}"] = len(subset) - complete
            row[f"MissingValues_{threshold}"] = missing

        rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(OUT / filename, index=False)

# Feature-level missingness.
feature_rows = []

for feature in common_features:
    row = {"Feature": feature}

    for threshold, df in datasets.items():
        row[f"Missing_{threshold}"] = int(df[feature].isna().sum())

    feature_rows.append(row)

feature_summary = pd.DataFrame(feature_rows)
feature_summary.to_csv(OUT / "by_feature.csv", index=False)

# Trial-level completeness.
trial_summary = datasets["80"][KEYS].copy()

for threshold, df in datasets.items():
    missing_counts = df[common_features].isna().sum(axis=1)

    status = df[KEYS].copy()
    status[f"MissingFeatures_{threshold}"] = missing_counts.values
    status[f"Complete_{threshold}"] = (missing_counts == 0).values

    trial_summary = trial_summary.merge(
        status,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

trial_summary.to_csv(OUT / "by_trial.csv", index=False)

print("\n========== FEATURE-LEVEL MISSINGNESS ==========")
print(feature_summary.to_string(index=False))

print("\nAll comparison files saved to:")
print(OUT)
