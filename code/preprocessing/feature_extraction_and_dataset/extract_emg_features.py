
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
FILTERED = BASE / "results" / "filtered_emg"

OUT = BASE / "results" / "emg_features"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "DataULdom",
    "DataULpleg",
    "DataULnonpleg"
]

FS = 1000
WINDOW_MS = 250
OVERLAP = 0.50

WINDOW = int(FS * WINDOW_MS / 1000)
STEP = int(WINDOW * (1 - OVERLAP))

RATIO = 8

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def task_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return list(value.ravel())
    return [value]


def calculate_features(signal):
    """
    Calculate seven features from one EMG channel window.
    """

    x = np.asarray(signal, dtype=float)

    if len(x) < 2 or not np.all(np.isfinite(x)):
        return None

    rms = np.sqrt(np.mean(x ** 2))
    mav = np.mean(np.abs(x))
    variance = np.var(x)

    waveform_length = np.sum(np.abs(np.diff(x)))

    zero_crossings = np.sum(
        (x[:-1] * x[1:]) < 0
    )

    frequencies, power = welch(
        x,
        fs=FS,
        nperseg=min(256, len(x))
    )

    total_power = np.sum(power)

    if total_power <= 0:
        mean_frequency = np.nan
        median_frequency = np.nan
    else:
        mean_frequency = (
            np.sum(frequencies * power) / total_power
        )

        cumulative_power = np.cumsum(power)
        median_index = np.searchsorted(
            cumulative_power,
            total_power / 2
        )

        median_index = min(
            median_index,
            len(frequencies) - 1
        )

        median_frequency = frequencies[median_index]

    return {
        "RMS": rms,
        "MAV": mav,
        "Variance": variance,
        "WaveformLength": waveform_length,
        "ZeroCrossings": zero_crossings,
        "MeanFrequency": mean_frequency,
        "MedianFrequency": median_frequency
    }


# --------------------------------------------------
# MAIN EXTRACTION
# --------------------------------------------------

window_rows = []
trial_rows = []
issues = []

for mat_path in sorted(DATA.glob("*.mat")):

    print("Processing:", mat_path.name)

    try:
        mat = loadmat(
            mat_path,
            simplify_cells=True
        )
    except Exception as exc:
        issues.append({
            "participant": mat_path.stem,
            "issue": f"MAT loading failed: {exc}"
        })
        continue

    s = mat.get("s", {})

    if not isinstance(s, dict):
        continue

    participant = mat_path.stem

    for group in GROUPS:

        if group not in s:
            continue

        tasks = task_list(s[group])

        for task_idx, task in enumerate(tasks, start=1):

            if not isinstance(task, dict):
                continue

            task_code = str(
                task.get("TaskCode", f"Task{task_idx}")
            )

            events = task.get("Events", {})

            if not isinstance(events, dict):
                continue

            starts = np.asarray(
                events.get("Start", [])
            ).ravel()

            ends = np.asarray(
                events.get("End", [])
            ).ravel()

            if len(starts) != len(ends):
                issues.append({
                    "participant": participant,
                    "group": group,
                    "task": task_code,
                    "issue": "Start/end event count mismatch"
                })
                continue

            filtered_path = (
                FILTERED /
                f"{participant}_{group}_task{task_idx}.npz"
            )

            if not filtered_path.exists():
                issues.append({
                    "participant": participant,
                    "group": group,
                    "task": task_code,
                    "issue": "Filtered EMG file missing"
                })
                continue

            with np.load(filtered_path) as saved:
                emg = saved["filtered_emg"].astype(float)

            if emg.ndim != 2 or emg.shape[0] != 12:
                issues.append({
                    "participant": participant,
                    "group": group,
                    "task": task_code,
                    "issue": "Unexpected EMG shape"
                })
                continue

            for trial_id, (start, end) in enumerate(
                zip(starts, ends), start=1
            ):

                start = int(start)
                end = int(end)

                # Dataset events are one-based inclusive
                emg_start = (start - 1) * RATIO
                emg_end = end * RATIO

                if (
                    start < 1
                    or end < start
                    or emg_end > emg.shape[1]
                ):
                    issues.append({
                        "participant": participant,
                        "group": group,
                        "task": task_code,
                        "trial": trial_id,
                        "issue": "Invalid event boundaries"
                    })
                    continue

                trial_signal = emg[
                    :, emg_start:emg_end
                ]

                trial_window_features = []

                n_samples = trial_signal.shape[1]

                for window_id, win_start in enumerate(
                    range(0, n_samples - WINDOW + 1, STEP),
                    start=1
                ):

                    win_end = win_start + WINDOW

                    window_signal = trial_signal[
                        :, win_start:win_end
                    ]

                    # Do not replace missing values with zeros.
                    if not np.all(np.isfinite(window_signal)):
                        continue

                    row = {
                        "ParticipantID": participant,
                        "GroupCollection": group,
                        "Task": task_code,
                        "TaskIndex": task_idx,
                        "TrialID": trial_id,
                        "WindowID": window_id,
                        "WindowStartSample": win_start,
                        "WindowEndSample": win_end
                    }

                    for channel in range(12):

                        features = calculate_features(
                            window_signal[channel]
                        )

                        if features is None:
                            continue

                        for name, value in features.items():
                            row[
                                f"Ch{channel + 1}_{name}"
                            ] = value

                    # Keep only complete feature rows.
                    expected = 12 * 7

                    if len(row) != 8 + expected:
                        continue

                    window_rows.append(row)
                    trial_window_features.append(row)

                # Aggregate valid windows into one trial row.
                if not trial_window_features:
                    issues.append({
                        "participant": participant,
                        "group": group,
                        "task": task_code,
                        "trial": trial_id,
                        "issue": "No valid feature windows"
                    })
                    continue

                window_df = pd.DataFrame(
                    trial_window_features
                )

                feature_columns = [
                    c for c in window_df.columns
                    if c.startswith("Ch")
                ]

                trial_row = {
                    "ParticipantID": participant,
                    "GroupCollection": group,
                    "Task": task_code,
                    "TaskIndex": task_idx,
                    "TrialID": trial_id,
                    "ValidWindows": len(window_df),
                    "SkippedWindows": (
                        int(np.ceil(
                            max(0, n_samples - WINDOW) / STEP
                        )) + 1 - len(window_df)
                    )
                }

                for col in feature_columns:
                    trial_row[col] = window_df[col].mean()

                trial_rows.append(trial_row)


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

window_df = pd.DataFrame(window_rows)
trial_df = pd.DataFrame(trial_rows)
issues_df = pd.DataFrame(issues)

window_df.to_csv(
    OUT / "emg_window_features.csv",
    index=False
)

trial_df.to_csv(
    OUT / "emg_trial_features.csv",
    index=False
)

issues_df.to_csv(
    OUT / "emg_feature_extraction_issues.csv",
    index=False
)

print("\n========== EXTRACTION SUMMARY ==========")

print("Window rows:", len(window_df))
print("Trial rows:", len(trial_df))
print("Issues:", len(issues_df))

if not trial_df.empty:
    print("\nRecordings by task:")
    print(trial_df["Task"].value_counts())

    print("\nRecordings by collection:")
    print(trial_df["GroupCollection"].value_counts())

print("\nSaved files in:", OUT)
