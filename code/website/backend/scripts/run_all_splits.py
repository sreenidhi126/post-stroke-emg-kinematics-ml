"""Runs every possible 8 / 2 split of the 10 stroke patients (45 splits) with the
same design as the website (training: 10 healthy + 8 stroke, fixed 70% threshold,
current missing-value handling) and writes research_results/all_splits_8_2.json.
Takes about 30-60 minutes.  Usage:  python scripts/run_all_splits.py
"""
import itertools
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.research import stroke_test as st  # noqa: E402


def summarise(rows):
    E = np.array([r["emg"] for r in rows]); K = np.array([r["kin"] for r in rows]); C = np.array([r["combined"] for r in rows])
    pp = {}
    for r in rows:
        for m in ("emg", "kin", "combined"):
            for p, v in r["per_patient"][m].items():
                pp.setdefault(p, {}).setdefault(m, []).append(v)
    return {
        "n_splits": len(rows),
        "mean": {"emg": float(E.mean()), "kin": float(K.mean()), "combined": float(C.mean())},
        "median": {"emg": float(np.median(E)), "kin": float(np.median(K)), "combined": float(np.median(C))},
        "combined_beats_emg": int((C > E + 1e-9).sum()), "emg_beats_combined": int((E > C + 1e-9).sum()),
        "combined_beats_kin": int((C > K + 1e-9).sum()),
        "combined_lead_6_or_more": int(((C - E) >= 0.06 - 1e-9).sum()),
        "per_patient_mean": {p: {m: float(np.mean(v[m])) for m in v} for p, v in sorted(pp.items())},
        "splits": rows,
    }


def main():
    d = pd.read_csv(BACKEND / "reference_data" / "reference_trials.csv")
    stroke = sorted(d.loc[d["Target"] == 1, "ParticipantID"].unique())
    rows = []
    for pair in itertools.combinations(stroke, 2):
        st.choose_test_patients = lambda df, p=pair: list(p)
        r, _ = st.run(d, log=lambda *a: None)
        rows.append({"test": list(pair), **{m: r["modes"][m]["test"]["stroke_detected"] for m in r["modes"]},
                     "per_patient": {m: r["modes"][m]["test"]["per_patient_detected"] for m in r["modes"]}})
        print(pair, {m: rows[-1][m] for m in ("emg", "kin", "combined")}, flush=True)
    out = BACKEND / "research_results" / "all_splits_8_2.json"
    out.write_text(json.dumps(summarise(rows)), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
