"""EMG preprocessing: the filter used before feature extraction, and the data
for the "EMG preprocessing" page.

The parameters below are the ones stated by the project author for the
offline feature extraction (done before this website, outside this code base):
  4th-order Butterworth band-pass, 20-450 Hz, fs = 1000 Hz, built as
  second-order sections and applied with scipy.signal.sosfiltfilt.
The same function is used for healthy and post-stroke recordings.

What this module computes
  * the exact frequency response of that filter (pure maths, no data needed);
  * a before/after example signal and its spectrum. If the file
    reference_data/emg_raw_example.csv exists (one real raw trial), the example
    uses it and is labelled "actual"; otherwise a synthetic signal is used and
    is labelled "schematic".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

FS = 1000.0          # Hz, EMG sampling frequency
ORDER = 4            # N passed to scipy.signal.butter
LOW, HIGH = 20.0, 450.0
FEATURES = ["RMS", "MAV", "Variance", "WaveformLength", "ZeroCrossings", "MeanFrequency", "MedianFrequency"]
N_CHANNELS = 12

EXAMPLE_FILE = Path(__file__).resolve().parents[2] / "reference_data" / "emg_raw_example.csv"


def design_sos(fs: float = FS):
    return signal.butter(ORDER, [LOW, HIGH], btype="bandpass", fs=fs, output="sos")


def bandpass(x, fs: float = FS):
    """Zero-phase band-pass filter (forward pass, reverse, second pass, reverse back)."""
    return signal.sosfiltfilt(design_sos(fs), np.asarray(x, dtype=float), axis=0)


def _db(h):
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))


def frequency_response():
    sos = design_sos()
    f = np.concatenate([np.linspace(0.5, 60, 120), np.linspace(61, 499.5, 220)])
    _, h = signal.sosfreqz(sos, worN=f, fs=FS)
    single = _db(h)                     # one pass (what a real-time, causal filter does)
    zero_phase = 2 * single             # sosfiltfilt applies it twice -> |H|^2
    phase = np.degrees(np.unwrap(np.angle(h)))
    # group delay of the one-pass (causal) filter, in ms, from the phase slope
    w = 2 * np.pi * f / FS
    gd_ms = -np.gradient(np.unwrap(np.angle(h)), w) / FS * 1000

    def at(freq):
        _, hh = signal.sosfreqz(sos, worN=[freq], fs=FS)
        return float(_db(hh)[0])

    marks = {}
    for q in (5, 10, 20, 50, 55.5, 100, 450, 490):
        s = at(q)
        marks[str(q)] = {"single_db": round(s, 2), "zero_phase_db": round(2 * s, 2)}
    gd_at = {str(q): round(float(np.interp(q, f, gd_ms)), 1) for q in (30, 60, 100, 200)}
    return {
        "f": np.round(f, 2).tolist(),
        "single_db": np.round(np.maximum(single, -120), 2).tolist(),
        "zero_phase_db": np.round(np.maximum(zero_phase, -120), 2).tolist(),
        "causal_phase_deg": np.round(phase, 1).tolist(),
        "marks": marks,
        "causal_group_delay_ms": gd_at,
        "n_sections": int(design_sos().shape[0]),
    }


# ---------------------------------------------------------------- example ---
def _schematic(seconds: float = 4.0, seed: int = 7):
    """Synthetic signal for illustration only (NOT recorded data).

    burst-modulated broadband noise (muscle-like activity, mostly 50-200 Hz)
    + slow baseline drift (0.3 Hz) + a movement artefact (~3 Hz)
    + small high-frequency noise near 480 Hz.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / FS)
    noise = rng.standard_normal(t.size)
    b, a = signal.butter(2, [50, 200], btype="bandpass", fs=FS)
    act = signal.lfilter(b, a, noise)
    act /= np.std(act)
    env = 0.08 + np.exp(-((t - 1.2) / 0.28) ** 2) + 0.8 * np.exp(-((t - 2.9) / 0.32) ** 2)
    drift = 0.9 * np.sin(2 * np.pi * 0.3 * t + 0.4)
    artefact = 0.7 * np.sin(2 * np.pi * 3.0 * t) * np.exp(-((t - 2.0) / 0.35) ** 2)
    hf = 0.12 * np.sin(2 * np.pi * 480 * t)
    raw = 0.5 * act * env + drift + artefact + hf
    return t, raw


def _load_example(channel: int):
    import pandas as pd
    df = pd.read_csv(EXAMPLE_FILE)
    cols = [c for c in df.columns if c.lower() not in ("time", "time_s", "t")]
    col = cols[min(max(channel, 1), len(cols)) - 1]
    x = pd.to_numeric(df[col], errors="coerce").to_numpy()
    x = x[np.isfinite(x)]
    if x.size < 2000:
        raise ValueError("emg_raw_example.csv needs at least 2 s of samples at 1000 Hz.")
    return np.arange(x.size) / FS, x, col, cols


def _psd(x):
    f, p = signal.welch(x, fs=FS, nperseg=min(1024, len(x)))
    return f, 10 * np.log10(np.maximum(p, 1e-20))


def _decimate_for_plot(t, *ys, max_points=2500):
    step = max(1, len(t) // max_points)
    return [np.round(t[::step], 4).tolist()] + [np.round(y[::step], 4).tolist() for y in ys]


def example(channel: int = 1):
    source, label, channels = "schematic", "Synthetic signal (schematic example — not recorded data)", None
    if EXAMPLE_FILE.exists():
        try:
            t, raw, col, channels = _load_example(channel)
            source, label = "actual", f"Recorded raw EMG, column '{col}' of emg_raw_example.csv"
        except Exception as exc:  # fall back but say why
            t, raw = _schematic()
            label += f" — the example file could not be used: {exc}"
    else:
        t, raw = _schematic()
    filt = bandpass(raw)
    causal = signal.sosfilt(design_sos(), raw)
    tt, r, fz, fc = _decimate_for_plot(t, raw, filt, causal)
    f, p_raw = _psd(raw)
    _, p_filt = _psd(filt)
    keep = f <= 500
    # band power share: how much of the raw power sits below 20 Hz / above 450 Hz
    pr = 10 ** (p_raw / 10)
    pf = 10 ** (p_filt / 10)
    share = lambda m: float(pr[m].sum() / pr.sum() * 100)
    return {
        "source": source, "label": label, "channels": channels,
        "t": tt, "raw": r, "filtered": fz, "causal": fc,
        "psd_f": np.round(f[keep], 2).tolist(),
        "psd_raw_db": np.round(p_raw[keep], 2).tolist(),
        "psd_filtered_db": np.round(p_filt[keep], 2).tolist(),
        "raw_power_below_20_pct": round(share(f < 20), 1),
        "raw_power_above_450_pct": round(share(f > 450), 1),
        "filtered_power_below_20_pct": round(float(pf[f < 20].sum() / pf.sum() * 100), 1),
    }


def view(channel: int = 1):
    return {
        "params": {"fs": FS, "order": ORDER, "low": LOW, "high": HIGH, "nyquist": FS / 2,
                   "design": "scipy.signal.butter(4, [20, 450], btype='bandpass', fs=1000, output='sos')",
                   "apply": "scipy.signal.sosfiltfilt(sos, x)"},
        "features": FEATURES, "n_channels": N_CHANNELS, "n_features": N_CHANNELS * len(FEATURES),
        "response": frequency_response(),
        "example": example(channel),
        "example_file_present": EXAMPLE_FILE.exists(),
    }
