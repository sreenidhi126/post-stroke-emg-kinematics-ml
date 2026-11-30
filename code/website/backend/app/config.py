"""Central settings. Every threshold used by the analysis lives here so it can be
reported on the Methodology page and changed in one place."""

from pathlib import Path
import json

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
CONFIG_DIR = BACKEND_DIR / "config"
REFERENCE_DIR = BACKEND_DIR / "reference_data"
MODELS_DIR = BACKEND_DIR / "models"
FRONTEND_DIST = PROJECT_DIR / "frontend" / "dist"

# ---- Feature schema (must match the project's extraction outputs) ----
N_EMG_CHANNELS = 12
EMG_FEATURES = ["RMS", "MAV", "Variance", "WaveformLength",
                "ZeroCrossings", "MeanFrequency", "MedianFrequency"]
N_ANGLES_RETAINED = 18          # Angle19 excluded (poor quality, project decision)
EXCLUDED_ANGLES = [19]
KIN_FEATURES = ["Mean", "Std", "Minimum", "Maximum",
                "RangeOfMotion", "MeanAbsoluteVelocity", "RMS"]
KEY_COLUMNS = ["ParticipantID", "GroupCollection", "TaskIndex", "TrialID"]
REQUIRED_KEYS = ["ParticipantID", "TaskIndex", "TrialID"]

# Strictly positive, right-skewed features are compared on a log10 scale.
EMG_LOG_FEATURES = {"RMS", "MAV", "Variance", "WaveformLength"}
KIN_LOG_FEATURES = {"Std", "RangeOfMotion", "MeanAbsoluteVelocity"}

# ---- Quality rules ----
KIN_VALID_FRACTION_THRESHOLD = 0.70   # working choice from the threshold study
MIN_FEATURE_COVERAGE = 0.50           # a modality needs >=50% of its features for a task
MIN_TRIALS_PER_TASK = 1               # 1 allowed but flagged; <2 gets a warning
WARN_TRIALS_BELOW = 2

# ---- Deviation method ----
Z_CLIP = 6.0                 # |z| is capped so one extreme feature cannot dominate
SCALE_MAD_FACTOR = 1.4826    # MAD -> SD-equivalent for normal data
SCALE_SD_FLOOR = 0.5         # scale = max(1.4826*MAD, 0.5*SD) of reference participants
BORDERLINE_PERCENTILE = 80   # above this healthy-LOO percentile -> "Borderline"
EMG_PROFILE_POINTS = 50      # normalised-time resolution of EMG activation curves

MAX_UPLOAD_MB = 200
SESSION_TTL_MINUTES = 240


def load_movements():
    with open(CONFIG_DIR / "movements.json", encoding="utf-8") as fh:
        return json.load(fh)


def emg_feature_columns():
    return [f"Ch{c}_{f}" for c in range(1, N_EMG_CHANNELS + 1) for f in EMG_FEATURES]


def kin_feature_columns():
    return [f"Angle{a}_{f}" for a in range(1, N_ANGLES_RETAINED + 1) for f in KIN_FEATURES]
