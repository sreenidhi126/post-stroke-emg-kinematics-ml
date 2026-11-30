
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import (
    butter, sosfiltfilt, iirnotch, filtfilt,
    welch, freqz
)

ROOT = Path(__file__).resolve().parent
MAT_FILE = ROOT / "data" / "HS01 (1).mat"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original data
mat = loadmat(MAT_FILE, simplify_cells=True)
s = mat["s"]
tasks = s["DataULdom"]
task = tasks if isinstance(tasks, dict) else np.asarray(tasks, dtype=object).reshape(-1)[0]

emg = np.asarray(task["EMG"], dtype=float)
fs = float(np.asarray(s["EmgFreq"]).squeeze())

# First channel, first 10 seconds
x = emg[0, :min(emg.shape[1], int(10 * fs))].copy()

if not np.all(np.isfinite(x)):
    raise ValueError("Signal contains missing or infinite values.")

# Candidate filters
sos = butter(4, [20, 450], btype="bandpass", fs=fs, output="sos")
x_bp = sosfiltfilt(sos, x)

b_notch, a_notch = iirnotch(50, Q=35, fs=fs)
x_filt = filtfilt(b_notch, a_notch, x_bp)

# Welch power spectral density
f_raw, p_raw = welch(x, fs=fs, nperseg=2048)
f_filt, p_filt = welch(x_filt, fs=fs, nperseg=2048)

fig, axes = plt.subplots(2, 1, figsize=(11, 8))

axes[0].semilogy(f_raw, p_raw, label="Raw")
axes[0].semilogy(f_filt, p_filt, label="Filtered")
axes[0].set_xlim(0, 500)
axes[0].set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("Power spectral density")
axes[0].set_title("Raw vs filtered EMG frequency content")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Show the region around 50 Hz
axes[1].semilogy(f_raw, p_raw, label="Raw")
axes[1].semilogy(f_filt, p_filt, label="Filtered")
axes[1].set_xlim(35, 65)
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Power spectral density")
axes[1].set_title("Inspecting the 50 Hz notch")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
out = OUT_DIR / "HS01_frequency_response.png"
fig.savefig(out, dpi=160)
plt.close(fig)

print(f"Sampling rate: {fs:.0f} Hz")
print(f"Analysed duration: {len(x) / fs:.2f} seconds")
print(f"Raw RMS: {np.sqrt(np.mean(x**2)):.6f}")
print(f"Filtered RMS: {np.sqrt(np.mean(x_filt**2)):.6f}")
print(f"Saved: {out}")
