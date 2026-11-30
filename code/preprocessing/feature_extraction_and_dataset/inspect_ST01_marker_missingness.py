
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

print("\n========== ST01 MARKER MISSINGNESS ANALYSIS ==========")

for task_number, trial_numbers in trials_to_check.items():

    task = affected[0, task_number - 1]

    angles = np.asarray(task["Angles"]).squeeze()
    markers = np.asarray(task["Marker"]).squeeze()

    # Ensure angles are (19, samples)
    if angles.shape[0] != 19 and angles.shape[1] == 19:
        angles = angles.T

    # Orient markers using the angle sample count
    number_of_samples = angles.shape[1]

    if markers.shape[1] == number_of_samples:
        pass
    elif markers.shape[0] == number_of_samples:
        markers = markers.T
    else:
        raise ValueError(
            f"Cannot align marker and angle samples in Task {task_number}. "
            f"Markers={markers.shape}, Angles={angles.shape}"
        )

    print(f"\nTASK {task_number}")
    print("Angle shape:", angles.shape)
    print("Marker shape:", markers.shape)

    event = np.asarray(task["Events"]).reshape(-1)[0]

    starts = np.asarray(event["Start"]).squeeze().reshape(-1).astype(int)
    ends = np.asarray(event["End"]).squeeze().reshape(-1).astype(int)

    for trial_number in trial_numbers:

        start = starts[trial_number - 1]
        end = ends[trial_number - 1]

        angle_trial = angles[:, start - 1:end]
        marker_trial = markers[:, start - 1:end]

        target_mask = ~np.isfinite(angle_trial[0])

        print(
            f"\nTask {task_number}, Trial {trial_number}: "
            f"Samples={target_mask.size}"
        )

        print("Angle 1 missing:", target_mask.sum())

        for marker_index in range(marker_trial.shape[0]):

            marker_signal = marker_trial[marker_index]

            marker_missing = ~np.isfinite(marker_signal)

            overlap = np.sum(marker_missing & target_mask)
            union = np.sum(marker_missing | target_mask)

            jaccard = overlap / union if union > 0 else 1.0

            exact_match = np.array_equal(
                marker_missing, target_mask
            )

            results.append({
                "TaskIndex": task_number,
                "TrialID": trial_number,
                "MarkerChannel": marker_index + 1,
                "MarkerMissingSamples": marker_missing.sum(),
                "Angle1MissingSamples": target_mask.sum(),
                "ExactMaskMatch": exact_match,
                "MissingnessJaccard": jaccard
            })

        trial_results = [
            r for r in results
            if r["TaskIndex"] == task_number
            and r["TrialID"] == trial_number
        ]

        trial_results.sort(
            key=lambda x: x["MissingnessJaccard"],
            reverse=True
        )

        print("\nTop 10 marker channels:")

        for r in trial_results[:10]:
            print(
                f"Marker {r['MarkerChannel']:02d}: "
                f"Missing={r['MarkerMissingSamples']}, "
                f"Jaccard={r['MissingnessJaccard']:.4f}, "
                f"Exact={r['ExactMaskMatch']}"
            )

output = pd.DataFrame(results)

output_path = Path(
    "results/threshold/missingness_analysis/"
    "ST01_marker_missingness.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
output.to_csv(output_path, index=False)

print("\nReport saved to:", output_path.resolve())
print("\n========== ANALYSIS COMPLETED ==========")
