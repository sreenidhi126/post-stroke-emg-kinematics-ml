
from scipy.io import loadmat
import numpy as np

mat = loadmat("data/ST01.mat")
s = mat["s"][0, 0]
affected = s["DataULpleg"]

print("\n========== MARKER STRUCTURE ==========")

for task_number in [3, 5]:

    task = affected[0, task_number - 1]

    markers = np.asarray(task["Marker"])
    angles = np.asarray(task["Angles"])

    print(f"\nTASK {task_number}")
    print("Raw Marker shape:", markers.shape)
    print("Raw Marker dtype:", markers.dtype)

    print("Raw Angles shape:", angles.shape)
    print("Raw Angles dtype:", angles.dtype)

    print("\nMarker object details:")

    for index, item in enumerate(markers.flat[:3]):
        print(
            f"Element {index}: "
            f"type={type(item)}, "
            f"shape={getattr(item, 'shape', None)}, "
            f"dtype={getattr(item, 'dtype', None)}"
        )

print("\n========== INSPECTION COMPLETED ==========")
