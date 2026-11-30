
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

# Project structure:
# Post_Stroke_ML_Project/
#     data/
#     notebook/
#         extract_kinematic_features_60.py
#     results/

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA = PROJECT_ROOT / "data"

# Separate output folder for the 70% threshold experiment.
OUT = PROJECT_ROOT / "results" / "threshold" / "threshold_70"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "DataULdom",
    "DataULpleg",
    "DataULnonpleg"
]

EXPECTED_ANGLES = 19

# EXPERIMENTAL THRESHOLD: 60%
MIN_VALID_FRACTION = 0.70


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def task_list(value):
    """Convert MATLAB task collections into a Python list."""
    if isinstance(value, list):
        return value

    if isinstance(value, np.ndarray):
        return list(value.ravel())

    return [value]


def get_sampling_frequency(metadata, default=125):
    """Read kinematic sampling frequency from participant metadata."""
    try:
        fs = float(np.asarray(metadata).squeeze())

        if np.isfinite(fs) and fs > 0:
            return fs

    except (TypeError, ValueError):
        pass

    return default


def calculate_angle_features(signal, fs):
    """
    Calculate seven features for one joint-angle signal.

    NaN values are excluded, not replaced with zero.
    Features are calculated only when the valid-data
    fraction reaches the specified threshold.
    """

    x = np.asarray(signal, dtype=float).ravel()

    finite_mask = np.isfinite(x)
    valid_values = x[finite_mask]

    valid_count = len(valid_values)
    total_count = len(x)

    valid_fraction = (
        valid_count / total_count if total_count else 0
    )

    result = {
        "ValidFraction": valid_fraction,
        "ValidSamples": valid_count,
        "TotalSamples": total_count
    }

    if (
        total_count == 0
        or valid_fraction < MIN_VALID_FRACTION
        or valid_count == 0
    ):
        return result

    # Basic angle features
    mean_angle = np.mean(valid_values)
    std_angle = np.std(valid_values)
    min_angle = np.min(valid_values)
    max_angle = np.max(valid_values)
    range_angle = max_angle - min_angle
    rms_angle = np.sqrt(np.mean(valid_values ** 2))

    # Calculate velocity only between adjacent valid samples.
    # This avoids calculating velocity across missing-data gaps.

    adjacent_valid = finite_mask[:-1] & finite_mask[1:]

    differences = np.diff(x)

    valid_differences = differences[adjacent_valid]

    if len(valid_differences) > 0:
        velocity = valid_differences * fs
        mean_abs_velocity = np.mean(np.abs(velocity))
    else:
        mean_abs_velocity = np.nan

    result.update({
        "Mean": mean_angle,
        "Std": std_angle,
        "Minimum": min_angle,
        "Maximum": max_angle,
        "RangeOfMotion": range_angle,
        "MeanAbsoluteVelocity": mean_abs_velocity,
        "RMS": rms_angle
    })

    return result


# ============================================================
# 3. MAIN EXTRACTION
# ============================================================

trial_rows = []
quality_rows = []
issues = []

mat_files = sorted(DATA.glob("*.mat"))

print("KINEMATIC FEATURE EXTRACTION - 70% THRESHOLD")
print("MAT files found:", len(mat_files))
print("Valid-data threshold:", MIN_VALID_FRACTION)

if len(mat_files) == 0:
    raise FileNotFoundError(
        f"No MATLAB files found in: {DATA}"
    )


for mat_path in mat_files:

    participant = mat_path.stem

    print("\nProcessing:", participant)

    try:
        mat = loadmat(
            mat_path,
            simplify_cells=True
        )

    except Exception as exc:
        issues.append({
            "ParticipantID": participant,
            "Issue": f"MAT loading failed: {exc}"
        })
        continue

    s = mat.get("s", {})

    if not isinstance(s, dict):
        issues.append({
            "ParticipantID": participant,
            "Issue": "Invalid participant structure"
        })
        continue

    kin_fs = get_sampling_frequency(
        s.get("KinFreq", 125)
    )

    for group in GROUPS:

        if group not in s:
            continue

        tasks = task_list(s[group])

        for task_idx, task in enumerate(tasks, start=1):

            if not isinstance(task, dict):
                issues.append({
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "TaskIndex": task_idx,
                    "Issue": "Invalid task structure"
                })
                continue

            # --------------------------------------------
            # Read angle data
            # --------------------------------------------

            angles = np.asarray(
                task.get("Angles", []),
                dtype=float
            )

            if angles.ndim != 2:
                issues.append({
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "TaskIndex": task_idx,
                    "Issue": "Angles are not a 2D array"
                })
                continue

            # Ensure 19 signals are stored in rows.
            if angles.shape[0] != EXPECTED_ANGLES:

                if angles.shape[1] == EXPECTED_ANGLES:
                    angles = angles.T

                else:
                    issues.append({
                        "ParticipantID": participant,
                        "GroupCollection": group,
                        "TaskIndex": task_idx,
                        "Issue": (
                            f"Unexpected angle shape: {angles.shape}"
                        )
                    })
                    continue

            # --------------------------------------------
            # Read trial events
            # --------------------------------------------

            events = task.get("Events", {})

            if not isinstance(events, dict):
                issues.append({
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "TaskIndex": task_idx,
                    "Issue": "Events structure missing or invalid"
                })
                continue

            starts = np.asarray(
                events.get("Start", [])
            ).ravel()

            ends = np.asarray(
                events.get("End", [])
            ).ravel()

            if len(starts) != len(ends):
                issues.append({
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "TaskIndex": task_idx,
                    "Issue": "Start/end count mismatch"
                })
                continue

            # --------------------------------------------
            # Process each trial
            # --------------------------------------------

            for trial_id, (start, end) in enumerate(
                zip(starts, ends),
                start=1
            ):

                start = int(start)
                end = int(end)

                # MATLAB events use one-based inclusive indices.
                # Python slicing uses zero-based start,
                # exclusive end.

                if (
                    start < 1
                    or end < start
                    or end > angles.shape[1]
                ):
                    issues.append({
                        "ParticipantID": participant,
                        "GroupCollection": group,
                        "TaskIndex": task_idx,
                        "TrialID": trial_id,
                        "Issue": "Invalid kinematic event boundaries"
                    })
                    continue

                trial_angles = angles[:, start - 1:end]

                # ----------------------------------------
                # Trial metadata
                # ----------------------------------------

                trial_row = {
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "Task": f"Task{task_idx}",
                    "TaskIndex": task_idx,
                    "TrialID": trial_id,
                    "KinSamplingFrequency": kin_fs,
                    "TrialFrames": trial_angles.shape[1]
                }

                total_valid_angles = 0
                valid_angle_signals = 0

                # ----------------------------------------
                # Extract seven features per angle signal
                # ----------------------------------------

                for angle_idx in range(EXPECTED_ANGLES):

                    signal = trial_angles[angle_idx, :]

                    features = calculate_angle_features(
                        signal,
                        kin_fs
                    )

                    valid_fraction = features["ValidFraction"]

                    total_valid_angles += valid_fraction

                    if valid_fraction >= MIN_VALID_FRACTION:
                        valid_angle_signals += 1

                    # Store quality information.
                    quality_rows.append({
                        "ParticipantID": participant,
                        "GroupCollection": group,
                        "TaskIndex": task_idx,
                        "TrialID": trial_id,
                        "AngleSignal": angle_idx + 1,
                        "ValidSamples": features["ValidSamples"],
                        "TotalSamples": features["TotalSamples"],
                        "ValidFraction": valid_fraction,
                        "FeatureCalculationValid": (
                            valid_fraction >= MIN_VALID_FRACTION
                        )
                    })

                    # Store seven features.
                    feature_names = [
                        "Mean",
                        "Std",
                        "Minimum",
                        "Maximum",
                        "RangeOfMotion",
                        "MeanAbsoluteVelocity",
                        "RMS"
                    ]

                    for feature_name in feature_names:

                        column = (
                            f"Angle{angle_idx + 1}_"
                            f"{feature_name}"
                        )

                        trial_row[column] = features.get(
                            feature_name,
                            np.nan
                        )

                # ----------------------------------------
                # Overall trial quality
                # ----------------------------------------

                trial_row["ValidAngleSignals"] = (
                    valid_angle_signals
                )

                trial_row["TotalAngleSignals"] = (
                    EXPECTED_ANGLES
                )

                trial_row["MeanAngleValidFraction"] = (
                    total_valid_angles / EXPECTED_ANGLES
                )

                trial_row["TrialQuality"] = (
                    "Sufficient"
                    if valid_angle_signals == EXPECTED_ANGLES
                    else "Partial"
                )

                trial_rows.append(trial_row)


# ============================================================
# 4. SAVE OUTPUT FILES
# ============================================================

trial_df = pd.DataFrame(trial_rows)
quality_df = pd.DataFrame(quality_rows)
issues_df = pd.DataFrame(issues)

trial_output = OUT / "kinematic_trial_features.csv"
quality_output = OUT / "kinematic_signal_quality.csv"
issues_output = OUT / "kinematic_extraction_issues.csv"

trial_df.to_csv(trial_output, index=False)
quality_df.to_csv(quality_output, index=False)
issues_df.to_csv(issues_output, index=False)


# ============================================================
# 5. EXTRACTION SUMMARY
# ============================================================

print("\n========== EXTRACTION SUMMARY ==========")

print("Threshold used:", MIN_VALID_FRACTION)
print("MAT files found:", len(mat_files))
print("Trial feature rows:", len(trial_df))

print(
    "Kinematic feature columns:",
    sum(c.startswith("Angle") for c in trial_df.columns)
)

print("Quality records:", len(quality_df))
print("Extraction issues:", len(issues_df))

if not trial_df.empty:

    print("\nRecords by collection:")
    print(
        trial_df["GroupCollection"]
        .value_counts()
        .to_string()
    )

    print("\nRecords by participant:")
    print(
        trial_df.groupby("GroupCollection")[
            "ParticipantID"
        ].nunique().to_string()
    )

    print("\nTrial quality:")
    print(
        trial_df["TrialQuality"]
        .value_counts()
        .to_string()
    )

    feature_columns = [
        c for c in trial_df.columns
        if c.startswith("Angle")
    ]

    print(
        "\nMissing kinematic feature values:",
        trial_df[feature_columns].isna().sum().sum()
    )

print("\nSaved outputs:")
print(trial_output)
print(quality_output)
print(issues_output)

print("\n60% KINEMATIC EXTRACTION FINISHED")
