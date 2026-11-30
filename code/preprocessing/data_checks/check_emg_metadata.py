
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
FILTERED_DIR = BASE_DIR / "results" / "filtered_emg"
OUTPUT = BASE_DIR / "results" / "filtered_emg_metadata.csv"

records = []

for path in sorted(FILTERED_DIR.glob("*.npz")):
    with np.load(path, allow_pickle=True) as data:
        signal = data["filtered_emg"]

        records.append({
            "filename": path.name,
            "source_file": str(data["source_file"].item()),
            "source_group": str(data["source_group"].item()),
            "task_index": int(data["task_index"].item()),
            "channels": int(signal.shape[0]),
            "samples": int(signal.shape[1]),
            "duration_seconds": signal.shape[1] / float(
                data["sampling_rate_hz"].item()
            ),
            "nan_count": int(np.isnan(signal).sum()),
            "inf_count": int(np.isinf(signal).sum()),
        })

df = pd.DataFrame(records)
df.to_csv(OUTPUT, index=False)

print("Total files:", len(df))
print("\nFiles by signal group:")
print(df.groupby("source_group").size())

print("\nFiles by task:")
print(df.groupby(["source_group", "task_index"]).size())

print("\nFiles containing missing samples:")
print(df.loc[df["nan_count"] > 0,
             ["filename", "samples", "nan_count"]].to_string(index=False))

print("\nSaved:", OUTPUT)
