
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE / "results" / "kinematic_features"
    / "kinematic_trial_features.csv"
)

QUALITY_FILE = (
    BASE / "results" / "kinematic_features"
    / "kinematic_signal_quality.csv"
)

features = pd.read_csv(FEATURE_FILE)
quality = pd.read_csv(QUALITY_FILE)

print("\n========== KINEMATIC QUALITY INVESTIGATION ==========")

# 1. Overall feature missingness
feature_cols = [
    c for c in features.columns
    if c.startswith("Angle")
]

print("\nTotal trials:", len(features))
print("Feature columns:", len(feature_cols))

print(
    "Total missing feature values:",
    features[feature_cols].isna().sum().sum()
)

print(
    "Overall missing percentage:",
    round(
        100 * features[feature_cols].isna().sum().sum()
        / (len(features) * len(feature_cols)),
        3
    ),
    "%"
)

# 2. Missingness by collection
print("\nMISSING VALUES BY COLLECTION")

for group, part in features.groupby("GroupCollection"):
    missing = part[feature_cols].isna().sum().sum()
    total = len(part) * len(feature_cols)

    print(
        group,
        "| Trials:", len(part),
        "| Missing:", missing,
        "| Percentage:", round(100 * missing / total, 3)
    )

# 3. Missingness by feature
print("\nTOP 20 FEATURES WITH MOST MISSING VALUES")

missing_by_feature = (
    features[feature_cols]
    .isna()
    .sum()
    .sort_values(ascending=False)
)

print(missing_by_feature.head(20).to_string())

# 4. Partial trials by collection
print("\nTRIAL QUALITY BY COLLECTION")

print(
    pd.crosstab(
        features["GroupCollection"],
        features["TrialQuality"]
    ).to_string()
)

# 5. Signal quality summary
print("\nSIGNAL VALIDITY SUMMARY")

print(
    quality["ValidFraction"].describe().to_string()
)

# 6. Signals most frequently below threshold
print("\nANGLE SIGNALS WITH LOW VALIDITY MOST OFTEN")

low_quality = quality[
    ~quality["FeatureCalculationValid"]
]

print(
    low_quality["AngleSignal"]
    .value_counts()
    .head(19)
    .to_string()
)

# 7. Save diagnostic reports
report_dir = BASE / "results" / "kinematic_features"

missing_by_feature.to_csv(
    report_dir / "missingness_by_feature.csv"
)

low_quality.to_csv(
    report_dir / "low_quality_angle_signals.csv",
    index=False
)

print("\nDiagnostic reports saved successfully.")
