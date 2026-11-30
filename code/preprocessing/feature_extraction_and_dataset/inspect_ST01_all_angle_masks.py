
from scipy.io import loadmat
from pathlib import Path
import numpy as np
import pandas as pd

mat = loadmat("data/ST01.mat")
s = mat["s"][0, 0]
affected = s["DataULpleg"]

trials_to_check = {
    3: [5],
    5: [1, 2, 3, 4, 5]
}

results = []

print("\n========== ST01 ALL 19 ANGLES ANALYSIS ==========")

for task_number, trial_numbers in trials_to_check.items():

    task = affected[0, task_number - 1]

    angles = np.asarray(task["Angles"]).squeeze()

    if angles.shape[0] != 19 and angles.shape[1] == 19:
        angles = angles.T

    events = np.asarray(task["Events"]).reshape(-1)[0]

    starts = np.asarray(events["Start"]).squeeze().reshape(-1).astype(int)
    ends = np.asarray(events["End"]).squeeze().reshape(-1).astype(int)

    for trial_number in trial_numbers:

        start = starts[trial_number - 1]
        end = ends[trial_number - 1]

        trial_data = angles[:, start - 1:end]

        # True where a sample is finite
        masks = np.isfinite(trial_data)

        print(
            f"\nTask {task_number}, Trial {trial_number}, "
            f"Samples={trial_data.shape[1]}"
        )

        for i in range(19):

            valid = masks[i].sum()
            total = masks.shape[1]
            percentage = valid / total * 100

            results.append({
                "TaskIndex": task_number,
                "TrialID": trial_number,
                "Angle": f"Angle{i + 1}",
                "FiniteSamples": int(valid),
                "TotalSamples": int(total),
                "ValidPercentage": percentage
            })

            print(
                f"Angle {i + 1:02d}: "
                f"{percentage:6.2f}% valid "
                f"({valid}/{total})"
            )

        # Compare exact missing-sample positions among Angles 1–6
        reference_mask = masks[0]

        same_as_angle1 = [
            np.array_equal(reference_mask, masks[i])
            for i in range(1, 6)
        ]

        print(
            "\nAngles 2–6 have exactly the same finite-sample "
            "positions as Angle 1:",
            all(same_as_angle1)
        )

        # Check whether the six angles have identical masks
        print(
            "Number of unique missingness patterns among Angles 1–6:",
            len({
                masks[i].tobytes()
                for i in range(6)
            })
        )

df = pd.DataFrame(results)

output = Path(
    "results/threshold/missingness_analysis/"
    "ST01_all_19_angle_inspection.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\nReport saved to:", output.resolve())
print("\n========== ANALYSIS COMPLETED ==========")
