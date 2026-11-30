
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent
MAT_FILE = ROOT / "data" / "HS01 (1).mat"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mat = loadmat(MAT_FILE, simplify_cells=True)
s = mat["s"]
tasks = s["DataULdom"]
task = tasks if isinstance(tasks, dict) else np.asarray(tasks, dtype=object).reshape(-1)[0]

emg = np.asarray(task["EMG"], dtype=float)
fs = float(np.asarray(s["EmgFreq"]).squeeze())

# Inspect the first 10 seconds of channel 1
x = emg[0, :min(emg.shape[1], int(10 * fs))]
if not np.all(np.isfinite(x)):
    raise ValueError("Missing or non-finite samples detected.")

freq, psd = welch(x, fs=fs, nperseg=fs * 2)

# Average PSD in selected bands
def band_power(f, p, low, high):
    mask = (f >= low) & (f < high)
    if not np.any(mask):
        return np.nan
    return np.trapezoid(p[mask], f[mask])

bands = [
    ("40–45 Hz", 40, 45),
    ("47–53 Hz", 47, 53),
    ("55–60 Hz", 55, 60),
]

print("Power spectral density comparison (channel 1)")
for name, low, high in bands:
    power = band_power(freq, psd, low, high)
    print(f"{name:12s}: {power:.8e}")

# Plot a narrow range around mains frequency
mask = (freq >= 35) & (freq <= 65)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(freq[mask], psd[mask])
ax.axvline(50, linestyle="--", label="50 Hz")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Power spectral density")
ax.set_title("Raw EMG power around 50 Hz")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()

out = OUT_DIR / "HS01_raw_50hz_inspection.png"
fig.savefig(out, dpi=160)
plt.close(fig)
print(f"Saved: {out}")
