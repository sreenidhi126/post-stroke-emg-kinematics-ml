
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch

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

# Channel 1, first 10 seconds
x = emg[0, :min(emg.shape[1], int(10 * fs))].copy()

if not np.all(np.isfinite(x)):
    raise ValueError("Signal contains missing or infinite values.")

# Pipeline A: band-pass only
sos = butter(4, [20, 450], btype="bandpass", fs=fs, output="sos")
bandpass = sosfiltfilt(sos, x)

# Pipeline B: same band-pass plus 50 Hz notch
b, a = iirnotch(50, Q=35, fs=fs)
with_notch = filtfilt(b, a, bandpass)

# PSD comparison
f, p_bp = welch(bandpass, fs=fs, nperseg=2000)
_, p_notch = welch(with_notch, fs=fs, nperseg=2000)

# Integrate PSD around 50 Hz
def power_in_band(freq, psd, low, high):
    mask = (freq >= low) & (freq <= high)
    return np.trapezoid(psd[mask], freq[mask])

p50_bp = power_in_band(f, p_bp, 48, 52)
p50_notch = power_in_band(f, p_notch, 48, 52)

print(f"Band-pass only RMS: {np.sqrt(np.mean(bandpass**2)):.6f}")
print(f"With notch RMS:     {np.sqrt(np.mean(with_notch**2)):.6f}")
print(f"48–52 Hz power, band-pass only: {p50_bp:.8e}")
print(f"48–52 Hz power, with notch:     {p50_notch:.8e}")

fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(f, p_bp, label="Band-pass only")
axes[0].plot(f, p_notch, label="Band-pass + 50 Hz notch")
axes[0].set_xlim(35, 65)
axes[0].set_xlabel("Frequency (Hz)")
axes[0].set_ylabel("Power spectral density")
axes[0].set_title("Notch effect around 50 Hz")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

t = np.arange(len(x)) / fs
axes[1].plot(t, bandpass, label="Band-pass only", alpha=0.8)
axes[1].plot(t, with_notch, label="With notch", alpha=0.8)
axes[1].set_xlim(0, 1)
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Dataset units")
axes[1].set_title("Waveform comparison: first second")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
out = OUT_DIR / "HS01_notch_effect_comparison.png"
fig.savefig(out, dpi=160)
plt.close(fig)

print(f"Saved: {out}")
