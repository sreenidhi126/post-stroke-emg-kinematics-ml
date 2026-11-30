
from pathlib import Path
import re
import numpy as np
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "60": ROOT / "results/threshold/threshold_60/kinematic_trial_features.csv",
    "70": ROOT / "results/threshold/threshold_70/kinematic_trial_features.csv",
    "80": ROOT / "results/kinematic_features/kinematic_trial_features_no_angle19.csv",
    "90": ROOT / "results/threshold/threshold_90/kinematic_trial_features.csv",
}

OUTPUT = ROOT / "results/threshold/feature_stability"
OUTPUT.mkdir(parents=True, exist_ok=True)

KEYS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID",
]

FEATURE_PATTERN = re.compile(
    r"^Angle\d+_(Mean|Std|Minimum|Maximum|RangeOfMotion|MeanAbsoluteVelocity|RMS)$"
)

# --------------------------------------------------
# LOAD AND VALIDATE DATASETS
# --------------------------------------------------

datasets = {}

for threshold, path in FILES.items():

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    missing_keys = [c for c in KEYS if c not in df.columns]
    if missing_keys:
        raise ValueError(
            f"Threshold {threshold}: missing keys {missing_keys}"
        )

    if df[KEYS].isnull().any().any():
        raise ValueError(
            f"Threshold {threshold}: missing trial identifiers"
        )

    if df.duplicated(KEYS).any():
        raise ValueError(
            f"Threshold {threshold}: duplicate trial keys found"
        )

    features = [
        c for c in df.columns
        if FEATURE_PATTERN.fullmatch(c)
        and not c.startswith("Angle19_")
    ]

    if len(features) != 126:
        raise ValueError(
            f"Threshold {threshold}: expected 126 features, "
            f"found {len(features)}"
        )

    df = df[KEYS + features].copy()

    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    datasets[threshold] = df

    print(
        f"Threshold {threshold}%: "
        f"{len(df)} trials, {len(features)} features"
    )

# --------------------------------------------------
# VERIFY SAME TRIALS AND FEATURES
# --------------------------------------------------

reference_keys = set(
    map(tuple, datasets["60"][KEYS].to_numpy())
)

for threshold, df in datasets.items():

    current_keys = set(map(tuple, df[KEYS].to_numpy()))

    if current_keys != reference_keys:
        raise ValueError(
            f"Trial keys differ for threshold {threshold}%"
        )

print("\nAll four datasets have identical trial keys.")

features = [
    c for c in datasets["60"].columns
    if FEATURE_PATTERN.fullmatch(c)
    and not c.startswith("Angle19_")
]

# --------------------------------------------------
# PAIRWISE FEATURE STABILITY
# --------------------------------------------------

pairs = [
    ("60", "70"),
    ("60", "80"),
    ("60", "90"),
    ("70", "80"),
    ("70", "90"),
    ("80", "90"),
]

overall_results = []
feature_results = []
collection_results = []

for low, high in pairs:

    left = datasets[low]
    right = datasets[high]

    merged = left.merge(
        right,
        on=KEYS,
        suffixes=("_low", "_high"),
        validate="one_to_one"
    )

    all_differences = []
    all_squared_differences = []
    total_possible = 0
    total_compared = 0

    for feature in features:

        a = merged[f"{feature}_low"].to_numpy(dtype=float)
        b = merged[f"{feature}_high"].to_numpy(dtype=float)

        valid = np.isfinite(a) & np.isfinite(b)

        differences = np.abs(a[valid] - b[valid])

        count = len(differences)
        total_possible += len(a)
        total_compared += count

        if count > 0:
            mae = float(np.mean(differences))
            median_abs = float(np.median(differences))
            rmse = float(np.sqrt(np.mean(differences ** 2)))

            pooled = np.concatenate([a[valid], b[valid]])
            q25, q75 = np.percentile(pooled, [25, 75])
            iqr = float(q75 - q25)

            normalized_mae = (
                mae / iqr if iqr > 0 else np.nan
            )

            all_differences.extend(differences.tolist())
            all_squared_differences.extend(
                (differences ** 2).tolist()
            )

        else:
            mae = median_abs = rmse = normalized_mae = np.nan

        feature_results.append({
            "ThresholdPair": f"{low}_vs_{high}",
            "Feature": feature,
            "ComparedValues": count,
            "PossibleValues": len(a),
            "CoveragePercent": (
                count / len(a) * 100 if len(a) else np.nan
            ),
            "MAE": mae,
            "MedianAbsoluteDifference": median_abs,
            "RMSE": rmse,
            "NormalizedMAE_by_IQR": normalized_mae,
        })

    if all_differences:
        overall_mae = float(np.mean(all_differences))
        overall_median = float(np.median(all_differences))
        overall_rmse = float(
            np.sqrt(np.mean(all_squared_differences))
        )
    else:
        overall_mae = overall_median = overall_rmse = np.nan

    overall_results.append({
        "ThresholdPair": f"{low}_vs_{high}",
        "ComparedValues": total_compared,
        "PossibleValues": total_possible,
        "CoveragePercent": (
            total_compared / total_possible * 100
        ),
        "MAE": overall_mae,
        "MedianAbsoluteDifference": overall_median,
        "RMSE": overall_rmse,
    })

    # ----------------------------------------------
    # COLLECTION-WISE DIFFERENCES
    # ----------------------------------------------

    for collection in sorted(merged["GroupCollection"].unique()):

        subset = merged[
            merged["GroupCollection"] == collection
        ]

        differences = []

        for feature in features:

            a = subset[f"{feature}_low"].to_numpy(dtype=float)
            b = subset[f"{feature}_high"].to_numpy(dtype=float)

            valid = np.isfinite(a) & np.isfinite(b)

            differences.extend(
                np.abs(a[valid] - b[valid]).tolist()
            )

        collection_results.append({
            "ThresholdPair": f"{low}_vs_{high}",
            "GroupCollection": collection,
            "ComparedValues": len(differences),
            "MAE": (
                float(np.mean(differences))
                if differences else np.nan
            ),
            "MedianAbsoluteDifference": (
                float(np.median(differences))
                if differences else np.nan
            ),
        })

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

overall_df = pd.DataFrame(overall_results)
feature_df = pd.DataFrame(feature_results)
collection_df = pd.DataFrame(collection_results)

overall_df.to_csv(
    OUTPUT / "stability_overall.csv", index=False
)

feature_df.to_csv(
    OUTPUT / "stability_by_feature.csv", index=False
)

collection_df.to_csv(
    OUTPUT / "stability_by_collection.csv", index=False
)

print("\n========== OVERALL FEATURE STABILITY ==========")
print(overall_df.to_string(index=False))

print("\n========== COLLECTION-WISE STABILITY ==========")
print(collection_df.to_string(index=False))

print("\n========== LARGEST FEATURE DIFFERENCES ==========")

print(
    feature_df.sort_values(
        ["ThresholdPair", "NormalizedMAE_by_IQR"],
        ascending=[True, False],
        na_position="last"
    ).groupby("ThresholdPair").head(10).to_string(index=False)
)

print("\n==============================================")
print("FEATURE STABILITY ANALYSIS COMPLETED")
print(f"Results saved in: {OUTPUT}")
print("==============================================")
