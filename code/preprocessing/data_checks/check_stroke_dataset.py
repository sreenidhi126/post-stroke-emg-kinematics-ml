
from pathlib import Path
from scipy.io import loadmat
import numpy as np
import csv

DATA_DIR = Path("data")
files = sorted(DATA_DIR.glob("ST*.mat"))

if not files:
    raise FileNotFoundError("No ST*.mat files found in data/")

rows = []

for file_path in files:
    print(f"\nChecking {file_path.name}")

    mat = loadmat(file_path, squeeze_me=True, struct_as_record=False)
    s = mat["s"]

    for arm_field in ["DataULpleg", "DataULnonpleg"]:
        if not hasattr(s, arm_field):
            print("  Missing:", arm_field)
            continue

        tasks = np.atleast_1d(getattr(s, arm_field))

        for task_idx, task in enumerate(tasks, start=1):
            emg = np.asarray(task.EMG)
            angles = np.asarray(task.Angles)
            marker = np.asarray(task.Marker)
            starts = np.asarray(task.Events.Start).reshape(-1)
            ends = np.asarray(task.Events.End).reshape(-1)

            valid_events = (
                len(starts) == len(ends)
                and np.all(starts >= 1)
                and np.all(ends >= starts)
                and np.all(ends <= angles.shape[1])
            )

            rows.append({
                "participant": file_path.stem,
                "arm": arm_field,
                "task_entry": task_idx,
                "emg_channels": emg.shape[0],
                "emg_samples": emg.shape[1],
                "angle_rows": angles.shape[0],
                "angle_samples": angles.shape[1],
                "marker_rows": marker.shape[0],
                "marker_samples": marker.shape[1],
                "event_count": len(starts),
                "events_fit_kinematic_timeline": valid_events,
            })

            print(
                f"  {arm_field}, task {task_idx}: "
                f"EMG {emg.shape}, angles {angles.shape}, "
                f"events={len(starts)}, valid={valid_events}"
            )

out_path = Path("results") / "stroke_dataset_summary.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)

with out_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nParticipants checked:", len(files))
print("Task-arm records checked:", len(rows))
print("Summary saved to:", out_path)
