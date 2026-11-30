
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

FEATURES = (
    BASE / "results" / "emg_features"
    / "emg_trial_features.csv"
)

ISSUES = (
    BASE / "results" / "emg_features"
    / "emg_feature_extraction_issues.csv"
)

GROUPS = [
    "DataULdom",
    "DataULpleg",
    "DataULnonpleg"
]

def task_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return list(value.ravel())
    return [value]


print("MISSING TRIAL INVESTIGATION")

features = pd.read_csv(FEATURES)

expected_rows = []

for mat_path in sorted(DATA.glob("*.mat")):

    mat = loadmat(mat_path, simplify_cells=True)
    s = mat.get("s", {})

    if not isinstance(s, dict):
        continue

    participant = mat_path.stem

    for group in GROUPS:

        if group not in s:
            continue

        for task_idx, task in enumerate(
            task_list(s[group]), start=1
        ):

            if not isinstance(task, dict):
                continue

            events = task.get("Events", {})

            if not isinstance(events, dict):
                continue

            starts = np.asarray(
                events.get("Start", [])
            ).ravel()

            ends = np.asarray(
                events.get("End", [])
            ).ravel()

            for trial_id, (start, end) in enumerate(
                zip(starts, ends), start=1
            ):

                expected_rows.append({
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "TaskIndex": task_idx,
                    "TrialID": trial_id
                })


expected = pd.DataFrame(expected_rows)

keys = [
    "ParticipantID",
    "GroupCollection",
    "TaskIndex",
    "TrialID"
]

actual = features[keys].drop_duplicates()

comparison = expected.merge(
    actual,
    on=keys,
    how="left",
    indicator=True
)

missing = comparison[
    comparison["_merge"] == "left_only"
].drop(columns="_merge")

print("\nExpected trials:", len(expected))
print("Extracted trials:", len(actual))
print("Missing trials:", len(missing))

print("\nMISSING TRIAL DETAILS")

if missing.empty:
    print("No missing trial records.")
else:
    print(missing.to_string(index=False))

missing.to_csv(
    BASE / "results" / "missing_emg_trials.csv",
    index=False
)

print("\nEXTRACTION ISSUE FILE")

try:
    issues = pd.read_csv(ISSUES)
    print(issues.to_string(index=False))
except (pd.errors.EmptyDataError, FileNotFoundError):
    print("No issue rows available; the issue file is empty or absent.")

print("\nFEATURE VALUE CHECK")

feature_columns = [
    c for c in features.columns if c.startswith("Ch")
]

print("Feature columns:", len(feature_columns))
print(
    "Missing feature values:",
    features[feature_columns].isna().sum().sum()
)

print("\nSaved missing trial report:")
print(BASE / "results" / "missing_emg_trials.csv")
