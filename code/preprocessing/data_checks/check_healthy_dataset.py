
from pathlib import Path
from scipy.io import loadmat
import numpy as np
import csv

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

files = sorted(DATA_DIR.glob("HS*.mat"))

if not files:
    raise FileNotFoundError("No HS*.mat files found in data/")

rows = []

for file_path in files:
    print(f"\nChecking {file_path.name}")

    mat = loadmat(
        file_path,
        squeeze_me=True,
        struct_as_record=False
    )
    subject = mat["s"]

    print("  Age:", getattr(subject, "Age", "Not available"))
    print("  Gender:", getattr(subject, "Gender", "Not available"))
    print("  BMI:", getattr(subject, "BMI", "Not available"))

    tasks = np.atleast_1d(subject.DataULdom)

    print("  Number of task entries:", len(tasks))

    for task_number, task in enumerate(tasks, start=1):
        emg = np.asarray(task.EMG, dtype=float)
        angles = np.asarray(task.Angles, dtype=float)
        marker = np.asarray(task.Marker, dtype=float)

        starts = np.asarray(task.Events.Start).reshape(-1)
        ends = np.asarray(task.Events.End).reshape(-1)

        print(f"\n  Task {task_number}")
        print("    EMG shape:", emg.shape)
        print("    Angles shape:", angles.shape)
        print("    Marker shape:", marker.shape)
        print("    Event starts:", starts)
        print("    Event ends:", ends)

        for name, array in [
            ("EMG", emg),
            ("Angles", angles),
            ("Marker", marker),
        ]:
            nan_count = int(np.isnan(array).sum())
            inf_count = int(np.isinf(array).sum())

            print(
                f"    {name}: NaN={nan_count}, "
                f"infinite={inf_count}"
            )

        rows.append({
            "participant": file_path.stem,
            "age": str(getattr(subject, "Age", "")),
            "gender": str(getattr(subject, "Gender", "")),
            "BMI": str(getattr(subject, "BMI", "")),
            "task_entry": task_number,
            "emg_channels": emg.shape[0],
            "emg_samples": emg.shape[1],
            "angle_rows": angles.shape[0],
            "angle_samples": angles.shape[1],
            "marker_rows": marker.shape[0],
            "marker_samples": marker.shape[1],
            "event_count": len(starts),
            "start_end_count_match": len(starts) == len(ends),
            "emg_nan": int(np.isnan(emg).sum()),
            "emg_inf": int(np.isinf(emg).sum()),
            "angles_nan": int(np.isnan(angles).sum()),
            "angles_inf": int(np.isinf(angles).sum()),
            "marker_nan": int(np.isnan(marker).sum()),
            "marker_inf": int(np.isinf(marker).sum()),
        })

output_path = RESULTS_DIR / "healthy_dataset_summary.csv"

with output_path.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 55)
print("HEALTHY DATASET SUMMARY")
print("=" * 55)
print("Participants checked:", len(files))
print("Task records checked:", len(rows))
print("Summary saved to:", output_path)

print("\nTotal NaN values:")
for name in ["emg", "angles", "marker"]:
    print(
        f"  {name}:",
        sum(row[f"{name}_nan"] for row in rows)
    )

print("\nTotal infinite values:")
for name in ["emg", "angles", "marker"]:
    print(
        f"  {name}:",
        sum(row[f"{name}_inf"] for row in rows)
    )
