from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
mat = loadmat(ROOT / "data" / "HS01 (1).mat", simplify_cells=True)
s = mat["s"]
tasks = s["DataULdom"]
task = tasks if isinstance(tasks, dict) else np.asarray(tasks, dtype=object).reshape(-1)[0]

emg = np.asarray(task["EMG"], dtype=float)          # shape (12, samples), RAW (not filtered)
fs = float(np.asarray(s["EmgFreq"]).squeeze())
n = min(emg.shape[1], int(10 * fs))                  # first 10 s, same as your notch check

df = pd.DataFrame(emg[:, :n].T, columns=[f"Ch{i}" for i in range(1, emg.shape[0] + 1)])
df.insert(0, "time_s", np.arange(n) / fs)
df.to_csv(ROOT / "emg_raw_example.csv", index=False)

print("Sampling rate:", fs, "Hz")
print("Channels:", emg.shape[0], " Samples saved:", n)
print("NaN values in export:", int(df.isna().sum().sum()))
print("Saved:", ROOT / "emg_raw_example.csv")