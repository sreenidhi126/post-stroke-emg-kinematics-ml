"""Builds a SYNTHETIC .mat file with the same layout as the project data, used
only to test the time-series extractor's parsing. Values are sine waves, not
measurements, and are never shown on the website as real data."""
import sys
from pathlib import Path
import numpy as np
from scipy.io import savemat


def build(path, pid_seed=0):
    rng = np.random.default_rng(pid_seed)
    tasks = []
    for t in range(6):
        n = 400
        tt = np.arange(n)
        ang = np.vstack([10 * (a + 1) * np.sin(2 * np.pi * tt / 200 + a) for a in range(19)])
        ang[18, :] = np.nan                         # Angle19 invalid, like the real data
        ang[4, 50:80] = np.nan                      # a gap in Angle5
        tasks.append({"Angles": ang, "Events": {"Start": np.array([1, 201]), "End": np.array([180, 390])}})
    obj = np.empty((6,), dtype=object)
    for i, d in enumerate(tasks):
        obj[i] = d
    savemat(path, {"s": {"KinFreq": 125.0, "DataULpleg": obj}})


if __name__ == "__main__":
    build(Path(sys.argv[1]))
