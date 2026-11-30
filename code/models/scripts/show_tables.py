"""Print the modes / training / testing tables from the saved results.

Reads research_results/model_results.json (written by scripts/run_research.py)
and prints, as plain text tables:
  1. the three modes and the algorithm chosen for each,
  2. cross-validated balanced accuracy of LR / RF / SVM for each mode (3 x 3 table),
  3. recognition rates of the chosen model at the 0.70 threshold (training CV),
  4. detection rate on the test patients (overall, per patient, per task),
  5. keep / change verdict per test patient and task,
  6. the summary over all 45 two-patient test splits (if all_splits_8_2.json exists).

Run from the PostStroke_Models folder:   python scripts/show_tables.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "research_results" / "model_results.json"
MODES = [("emg", "EMG only"), ("kin", "Kinematics only"), ("combined", "Combined")]
ALGS = [("logreg", "LR"), ("rf", "RF"), ("svm", "SVM")]


def pct(v):
    return "-" if v is None else f"{v * 100:.1f}%"


def line(cells, widths):
    return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))


def table(title, header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    print(f"\n{title}\n" + "-" * len(title))
    print(line(header, widths))
    print(line(["-" * w for w in widths], widths))
    for r in rows:
        print(line(r, widths))


def main():
    if not RES.exists():
        sys.exit(f"{RES} not found. Run first:  python scripts/run_research.py")
    r = json.loads(RES.read_text(encoding="utf-8"))
    M = r["modes"]
    sp = r.get("split", {})
    print("Training stroke patients:", ", ".join(sp.get("train_stroke", [])), "+ 10 healthy participants")
    print("Test stroke patients:    ", ", ".join(sp.get("test_stroke", [])))

    table("1. Modes and chosen algorithm",
          ["Mode", "Features", "Chosen algorithm", "Params", "Threshold"],
          [[lab, {"emg": 84, "kin": 126, "combined": 210}[k], M[k].get("algorithm_label", M[k]["selected_algorithm"]),
            json.dumps(M[k].get("params", {})), M[k].get("threshold")] for k, lab in MODES])

    table("2. Cross-validated balanced accuracy (training people only, 4-fold grouped by person)",
          ["Mode"] + [a for _, a in ALGS] + ["Chosen"],
          [[lab] + [f"{M[k]['algorithms'][a]['cv_bal_acc']:.3f}" if a in M[k]["algorithms"] else "-" for a, _ in ALGS]
           + [dict(ALGS).get(M[k]["selected_algorithm"], M[k]["selected_algorithm"])] for k, lab in MODES])

    rows = []
    for k, lab in MODES:
        cv = M[k].get("training_cv", {})
        rows.append([lab, pct(cv.get("healthy_correct")), pct(cv.get("stroke_detected"))])
    table("3. Chosen model at the threshold, training cross-validation",
          ["Mode", "Healthy recognised", "Post-stroke detected"], rows)

    pids = sorted(next(iter(M.values()))["test"]["per_patient_detected"].keys())
    table("4a. Detection rate on the test patients (trials with p >= threshold)",
          ["Mode", "Both"] + pids,
          [[lab, pct(M[k]["test"]["stroke_detected"])] + [pct(M[k]["test"]["per_patient_detected"][p]) for p in pids]
           for k, lab in MODES])

    rows = []
    for k, lab in MODES:
        pt = M[k]["test"].get("per_task", {})
        rows.append([lab] + [pct((pt.get(str(t)) or {}).get("stroke_detected")) for t in range(1, 7)])
    table("4b. Detection rate per task (both test patients)", ["Mode"] + [f"T{t}" for t in range(1, 7)], rows)

    rows = []
    for p in pids:
        for k, lab in MODES:
            cells = []
            for t in range(1, 7):
                c = M[k]["patients"].get(p, {}).get(str(t))
                if not c:
                    cells.append("-")
                    continue
                v = "Keep" if c["median_probability"] < M[k]["threshold"] else "Change"
                cells.append(f"{c['median_probability'] * 100:.0f}% {v}{'*' if c.get('filled') else ''}")
            rows.append([p, lab] + cells)
    table("5. Task verdicts (median probability of 5 trials; < threshold = Keep; * = filled values)",
          ["Patient", "Mode"] + [f"T{t}" for t in range(1, 7)], rows)

    a = r.get("all_splits")
    if a:
        table(f"6. All {a['n_splits']} two-patient test splits",
              ["Mode", "Mean", "Median"],
              [[lab, pct(a["mean"][k]), pct(a["median"][k])] for k, lab in MODES])
        print(f"Combined > EMG in {a['combined_beats_emg']} splits, EMG > combined in {a['emg_beats_combined']}, "
              f"combined > kinematics in {a['combined_beats_kin']}, combined ahead of EMG by >= 6 points in "
              f"{a['combined_lead_6_or_more']}.")
    else:
        print("\n6. all_splits_8_2.json not found (run: python scripts/run_all_splits.py, then run_research.py again).")


if __name__ == "__main__":
    main()
