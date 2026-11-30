
from scipy.io import loadmat
from pathlib import Path
import numpy as np
import pandas as pd

# Read original ST01 data without modifying it
mat = loadmat(Path("data/ST01.mat"))
s = mat["s"][0, 0]
affected = s["DataULpleg"]

# Inspect Task 3 Trial 5 and Task 5 Trials 1-5
trials_to_check = {
    3: [5],
    5: [1, 2, 3, 4, 5]
}

results = []

print("\n========== ST01 RAW KINEMATIC SIGNAL ANALYSIS ==========")

for task_number, trial_numbers in trials_to_check.items():

    # MATLAB task numbering starts at 1
    task = affected[0, task_number - 1]

    angles = np.asarray(task["Angles"]).squeeze()

    if angles.ndim != 2:
        raise ValueError(
            f"Unexpected angle matrix shape in Task {task_number}: "
            f"{angles.shape}"
        )

    # Expected format: 19 angles x samples
    if angles.shape[0] != 19 and angles.shape[1] == 19:
        angles = angles.T

    if angles.shape[0] != 19:
        raise ValueError(
            f"Cannot identify 19 angle channels in Task {task_number}: "
            f"{angles.shape}"
        )

    # Extract event boundaries
    event = np.asarray(task["Events"]).reshape(-1)[0]

    starts = np.asarray(event["Start"]).squeeze().reshape(-1).astype(int)
    ends = np.asarray(event["End"]).squeeze().reshape(-1).astype(int)

    print(f"\n========== TASK {task_number} ==========")
    print("Angle matrix shape:", angles.shape)

    for trial_number in trial_numbers:

        # MATLAB event indices are 1-based and inclusive
        start = starts[trial_number - 1]
        end = ends[trial_number - 1]

        # Convert to Python indexing
        trial_data = angles[:, start - 1:end]

        print(
            f"\nTask {task_number}, Trial {trial_number}: "
            f"Start={start}, End={end}, "
            f"Samples={trial_data.shape[1]}"
        )

        for angle_index in range(6):

            signal = trial_data[angle_index, :]

            finite_count = np.isfinite(signal).sum()
            total_count = signal.size

            missing_count = total_count - finite_count

            valid_percentage = (
                finite_count / total_count * 100
                if total_count > 0 else 0
            )

            results.append({
                "TaskIndex": task_number,
                "TrialID": trial_number,
                "Angle": f"Angle{angle_index + 1}",
                "TotalSamples": total_count,
                "FiniteSamples": finite_count,
                "MissingSamples": missing_count,
                "ValidPercentage": valid_percentage,
                "Passes70Percent": valid_percentage >= 70
            })

            print(
                f"Angle {angle_index + 1}: "
                f"Valid={valid_percentage:.2f}% | "
                f"Finite={finite_count}/{total_count} | "
                f"Missing={missing_count} | "
                f"Passes70%={valid_percentage >= 70}"
            )

# Save inspection results
df = pd.DataFrame(results)

output_path = (
    Path("results") /
    "threshold" /
    "missingness_analysis" /
    "ST01_raw_angle_inspection.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("\n========== SUMMARY ==========")
print("Trials inspected:", len(trials_to_check[3]) + len(trials_to_check[5]))
print("Angle measurements inspected:", len(df))
print("Report saved to:", output_path.resolve())

print("\n========== ANALYSIS COMPLETED ==========")
