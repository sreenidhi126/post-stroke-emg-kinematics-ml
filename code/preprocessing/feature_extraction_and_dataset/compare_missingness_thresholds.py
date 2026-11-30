
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "60": ROOT / "results/threshold/threshold_60/kinematic_trial_features.csv",
    "70": ROOT / "results/threshold/threshold_70/kinematic_trial_features.csv",
    "80": ROOT / "results/kinematic_features/kinematic_trial_features_no_angle19.csv",
    "90": ROOT / "results/threshold/threshold_90/kinematic_trial_features.csv",
}

OUT = ROOT / "results/threshold/missingness_analysis"
OUT.mkdir(parents=True, exist_ok=True)

KEYS = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID",
]

PATTERN = re.compile(
    r"^Angle\d+_(Mean|Std|Minimum|Maximum|RangeOfMotion|MeanAbsoluteVelocity|RMS)$"
)

overall = []
by_collection = []
by_task = []
by_participant = []
by_feature = []
by_trial = []

for threshold, path in FILES.items():

    df = pd.read_csv(path)

    features = [
        c for c in df.columns
        if PATTERN.fullmatch(c)
        and not c.startswith("Angle19_")
    ]

    if len(features) != 126:
        raise ValueError(
            f"{threshold}%: Expected 126 features, found {len(features)}"
        )

    missing = df[features].isna()

    total = len(df) * len(features)
    missing_count = int(missing.sum().sum())

    row_missing = missing.sum(axis=1)

    overall.append({
        "Threshold": threshold,
        "Trials": len(df),
        "Features": len(features),
        "TotalPossibleValues": total,
        "MissingValues": missing_count,
        "MissingPercentage": missing_count / total * 100,
        "CompleteTrials": int((row_missing == 0).sum()),
        "PartialTrials": int((row_missing > 0).sum()),
    })

    # Collection-wise
    for name, indices in df.groupby("GroupCollection").groups.items():
        idx = list(indices)
        count = int(missing.loc[idx].sum().sum())
        n = len(idx) * len(features)

        by_collection.append({
            "Threshold": threshold,
            "GroupCollection": name,
            "Trials": len(idx),
            "MissingValues": count,
            "MissingPercentage": count / n * 100,
        })

    # Task-wise
    for name, indices in df.groupby("TaskIndex").groups.items():
        idx = list(indices)
        count = int(missing.loc[idx].sum().sum())
        n = len(idx) * len(features)

        by_task.append({
            "Threshold": threshold,
            "TaskIndex": name,
            "Trials": len(idx),
            "MissingValues": count,
            "MissingPercentage": count / n * 100,
        })

    # Participant-wise
    for name, indices in df.groupby("ParticipantID").groups.items():
        idx = list(indices)
        count = int(missing.loc[idx].sum().sum())
        n = len(idx) * len(features)

        by_participant.append({
            "Threshold": threshold,
            "ParticipantID": name,
            "Trials": len(idx),
            "MissingValues": count,
            "MissingPercentage": count / n * 100,
        })

    # Feature-wise
    for feature in features:
        count = int(missing[feature].sum())

        by_feature.append({
            "Threshold": threshold,
            "Feature": feature,
            "MissingTrials": count,
            "MissingPercentage": count / len(df) * 100,
        })

    # Trial-wise
    for i, row in df.iterrows():
        by_trial.append({
            **{key: row[key] for key in KEYS},
            "Threshold": threshold,
            "MissingFeatureCount": int(row_missing.iloc[i]),
            "Complete": bool(row_missing.iloc[i] == 0),
        })


outputs = {
    "missingness_overall.csv": overall,
    "missingness_by_collection.csv": by_collection,
    "missingness_by_task.csv": by_task,
    "missingness_by_participant.csv": by_participant,
    "missingness_by_feature.csv": by_feature,
    "missingness_by_trial.csv": by_trial,
}

for filename, rows in outputs.items():
    pd.DataFrame(rows).to_csv(OUT / filename, index=False)

print("\n========== OVERALL MISSINGNESS ==========")
print(pd.DataFrame(overall).to_string(index=False))

print("\n========== COLLECTION-WISE MISSINGNESS ==========")
print(pd.DataFrame(by_collection).to_string(index=False))

print("\n========== TASK-WISE MISSINGNESS ==========")
print(pd.DataFrame(by_task).to_string(index=False))

print("\n========== PARTICIPANT-WISE MISSINGNESS ==========")
print(pd.DataFrame(by_participant).to_string(index=False))

print("\nMissingness reports saved to:", OUT)
