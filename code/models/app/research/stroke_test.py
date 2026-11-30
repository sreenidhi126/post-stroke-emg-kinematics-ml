"""Stroke-patient testing design (v6).

Agreed design:
  * Healthy data (DataULdom, Target 0) is used for TRAINING ONLY, plus the
    healthy-vs-stroke difference pages. No healthy participant is tested.
  * Of the 10 stroke patients (DataULpleg, Target 1), N_TEST_STROKE are kept
    aside for testing (v12: ST01 + ST08, chosen by the project from the 45
    possible 8/2 splits; all 45 are reported). The model trains on all 10 healthy + the remaining stroke patients.
  * Three modes, same split: EMG-only, kinematics-only, combined.
  * Inside training only: participant-grouped cross-validation chooses the
    algorithm (LR / RF / SVM) and its settings. The test patients are never
    used for any choice.
  * Decision THRESHOLD: fixed at 0.70 for all three modes, set by the project
    (not tuned on any data).
  * Model output = probability that a trial looks like the stroke group.
    Per patient and task: median probability of the trials.
      below threshold  -> "working: movement close to healthy -> keep / progress"
      at/above         -> "not working: movement still stroke-like -> change the task"
  * The test set contains only stroke patients, so the comparison is the
    share of their trials detected as stroke-like. (The training page still
    reports how the models treat healthy people in training cross-validation.)
  * The non-affected arm (DataULnonpleg) is not used.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from app.research import missing
from app.research.ml_pipeline import ALGORITHMS, MODALITIES, _round, grid, make_pipeline

# v12: 8 stroke patients train, 2 are tested. The test pair was CHOSEN by the project from the
# 45 possible 8/2 splits (see scripts/run_all_splits.py and research_results/all_splits_8_2.json,
# which reports all 45 so the choice is transparent).
TEST_PATIENTS = ["ST01", "ST08"]
TEST_SEED = None
N_TEST_STROKE = len(TEST_PATIENTS)
SELECTION_NOTE = ("The test pair ST01 + ST08 was chosen by the project from the 45 possible 8/2 splits of the 10 stroke "
                  "patients. Results for all 45 splits are reported alongside it.")
ALSO_TRIED = ("Earlier splits: 3 test patients (ST03, ST06, ST09; 7 training) gave combined 45.6%, EMG-only 43.3%, "
              "kinematics-only 22.2%; 4 test patients (ST03, ST04, ST06, ST09) gave a 50% tie between EMG-only and combined.")
CV_FOLDS = 4
FIXED_THRESHOLD = 0.70        # set by the project for all three modes

LABEL = {"emg": "EMG-only", "kin": "Kinematics-only", "combined": "Combined EMG + kinematics"}

VERDICT_TEXT = {
    "working": "Working: movement close to healthy → keep or progress this task",
    "not_working": "Not working: movement still stroke-like → change this task",
}


def _estimator(algo):
    est = clone(ALGORITHMS[algo]["estimator"])
    if isinstance(est, SVC):
        est.set_params(probability=True, random_state=0)
    return est


def _pipe(algo, params):
    p = make_pipeline(algo)
    p.steps[-1] = ("clf", _estimator(algo))
    return p.set_params(**params)


def choose_test_patients(df):
    stroke = set(df.loc[df["Target"] == 1, "ParticipantID"])
    assert set(TEST_PATIENTS) <= stroke
    return sorted(TEST_PATIENTS)


def _cv_oof(train, cols, algo, params):
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=0)
    X, y, g = train[cols], train["Target"].to_numpy(), train["ParticipantID"].to_numpy()
    oof = np.full(len(y), np.nan)
    fold_ba = []
    for tr, va in cv.split(X, y, g):
        pipe = _pipe(algo, params).fit(X.iloc[tr], y[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        fold_ba.append(balanced_accuracy_score(y[va], (p >= 0.5).astype(int)))
    return oof, float(np.mean(fold_ba))


def _rates(prob, y, thr, tasks=None):
    pred = (prob >= thr).astype(int)
    h, s = y == 0, y == 1
    out = {"healthy_correct": float((pred[h] == 0).mean()) if h.any() else None,
           "stroke_detected": float((pred[s] == 1).mean()) if s.any() else None,
           "n_healthy": int(h.sum()), "n_stroke": int(s.sum())}
    if tasks is not None:
        out["per_task"] = {int(t): _rates(prob[tasks == t], y[tasks == t], thr) for t in range(1, 7) if (tasks == t).any()}
    return out


def patient_task_table(df, prob, thr):
    rows = {}
    for (pid, t), idx in df.groupby(["ParticipantID", "TaskIndex"]).indices.items():
        p = prob[idx]
        med = float(np.median(p))
        rows.setdefault(pid, {})[int(t)] = {
            "n": int(len(idx)), "median_probability": med,
            "trial_probabilities": [float(v) for v in p],
            "stroke_like_trials": int((p >= thr).sum()),
            "verdict": "working" if med < thr else "not_working"}
    return rows


def run(df, log=print):
    test_ids = choose_test_patients(df)
    miss_summary = missing.summary(df)
    train_raw = df[~df["ParticipantID"].isin(test_ids)].reset_index(drop=True)
    test_raw = df[df["ParticipantID"].isin(test_ids)].reset_index(drop=True)
    assert (test_raw["Target"] == 1).all(), "test set must contain stroke patients only"
    assert not set(train_raw["ParticipantID"]) & set(test_ids)
    # missing values: same person, same task first
    train, tr_filled = missing.fill_same_person_task(train_raw)
    unfillable = missing.still_missing_rows(train)          # whole task missing for that person
    kin_train = train[~unfillable].reset_index(drop=True)
    medians = missing.task_medians(kin_train)                # fallback for test patients / uploads (training only)
    test, te_filled1 = missing.fill_same_person_task(test_raw)
    test, te_filled2 = missing.fill_task_median(test, medians)
    excluded = (train[unfillable].groupby(["ParticipantID", "TaskIndex"]).size()
                .reset_index(name="n").to_dict("records"))
    test_flag = {}
    for i, row in test.iterrows():
        how = "task_median" if te_filled2.loc[i].any() else "same_person" if te_filled1.loc[i].any() else None
        if how:
            key = (row["ParticipantID"], int(row["TaskIndex"]))
            if test_flag.get(key) != "task_median":
                test_flag[key] = how
    out, fitted = {}, {}
    for mod, spec in MODALITIES.items():
        cols = spec["columns"]
        tr = train if mod == "emg" else kin_train
        y_tr = tr["Target"].to_numpy()
        algos = {}
        for algo in ALGORITHMS:
            cands = []
            for params in grid(algo):
                oof, ba = _cv_oof(tr, cols, algo, params)
                cands.append({"params": params, "cv_bal_acc": ba, "oof": oof})
            best = max(cands, key=lambda c: c["cv_bal_acc"])
            algos[algo] = best
            log(f"  {mod:8s} {algo:6s} CV balanced accuracy {best['cv_bal_acc']:.3f}")
        sel = max(algos, key=lambda a: algos[a]["cv_bal_acc"])
        best = algos[sel]
        oof = best["oof"]
        thr = FIXED_THRESHOLD
        pipe = _pipe(sel, best["params"]).fit(tr[cols], y_tr)
        fitted[mod] = pipe
        p_test = pipe.predict_proba(test[cols])[:, 1]
        p_fit = pipe.predict_proba(tr[cols])[:, 1]
        tasks_te = test["TaskIndex"].to_numpy()
        test_rates = _rates(p_test, test["Target"].to_numpy(), thr, tasks_te)
        per_patient = {}
        for pid, idx in test.groupby("ParticipantID").indices.items():
            per_patient[pid] = float((p_test[idx] >= thr).mean())
        table = patient_task_table(test, p_test, thr)
        if mod != "emg":
            for (pid, t), how in test_flag.items():
                table[pid][t]["filled"] = how
        out[mod] = {
            "label": spec["label"], "n_features": len(cols),
            "selected_algorithm": sel,
            "algorithm_label": ALGORITHMS[sel]["label"],
            "params": {k.replace("clf__", ""): v for k, v in best["params"].items()},
            "algorithms": {a: {"cv_bal_acc": algos[a]["cv_bal_acc"],
                               "params": {k.replace("clf__", ""): v for k, v in algos[a]["params"].items()}}
                           for a in algos},
            "threshold": thr,
            "n_train_trials": int(len(tr)),
            "training_cv": {**_rates(oof, y_tr, thr, tr["TaskIndex"].to_numpy()),
                            "auc": float(roc_auc_score(y_tr, oof))},
            "training_fit": _rates(p_fit, y_tr, thr),
            "test": {"stroke_detected": test_rates["stroke_detected"], "n": test_rates["n_stroke"],
                     "per_task": {t: {"stroke_detected": v["stroke_detected"], "n": v["n_stroke"]}
                                  for t, v in test_rates["per_task"].items()},
                     "per_patient_detected": per_patient},
            "patients": table,
            "oof": {"prob": oof.tolist(), "target": y_tr.tolist(), "task": tr["TaskIndex"].tolist(),
                    "participant": tr["ParticipantID"].tolist()},
            "test_trials": {"prob": p_test.tolist(), "participant": test["ParticipantID"].tolist(),
                            "task": test["TaskIndex"].tolist()},
        }
        log(f"  -> {mod}: {sel}, threshold {thr:.3f}, test stroke detected "
            f"{test_rates['stroke_detected']:.3f}, CV healthy correct {out[mod]['training_cv']['healthy_correct']:.3f}")
    fitted["task_medians"] = medians
    missing_info = {
        **miss_summary,
        "rule": ("Missing values come from the 70% valid-sample rule (kinematics only). They are filled with the median "
                 "of the same person's other trials of the same task. If a value is missing in every trial of that "
                 "person and task, those trials are left out of kinematics-only and combined training (EMG-only still "
                 "uses them). For test patients and uploads, such values use the training median for that task."),
        "excluded_from_kin_training": excluded,
        "filled_values_training": int(tr_filled.to_numpy().sum()),
        "filled_values_test": int(te_filled1.to_numpy().sum() + te_filled2.to_numpy().sum()),
        "test_tasks_with_filled_values": [{"participant": p, "task": t, "how": h} for (p, t), h in sorted(test_flag.items())],
    }
    train = train_raw  # for the split summary below

    split = {
        "seed": TEST_SEED,
        "test_stroke": test_ids,
        "train_healthy": sorted(train.loc[train.Target == 0, "ParticipantID"].unique().tolist()),
        "train_stroke": sorted(train.loc[train.Target == 1, "ParticipantID"].unique().tolist()),
        "n_train_trials": int(len(train)), "n_test_trials": int(len(test)),
        "train_trials_by_target": {int(k): int(v) for k, v in train["Target"].value_counts().sort_index().items()},
        "test_trials_by_task": {int(k): int(v) for k, v in test["TaskIndex"].value_counts().sort_index().items()},
        "not_used": "Non-affected arm of the stroke patients (DataULnonpleg)",
        "healthy_in_test": 0,
    }
    res = {"design_version": "stroke_test_v6", "split": split, "modes": out, "missing": missing_info,
           "group_probability": group_probability(out, test_ids),
           "comparison": compare(out), "design": design()}
    raw = {m: (out[m]["oof"]["prob"], out[m]["test_trials"]["prob"]) for m in out}
    res = _round(res)
    for m, (a, b) in raw.items():   # keep probabilities precise so the website re-computes exactly
        res["modes"][m]["oof"]["prob"] = [round(float(v), 8) for v in a]
        res["modes"][m]["test_trials"]["prob"] = [round(float(v), 8) for v in b]
    return res, fitted


def group_probability(modes, test_ids):
    """Healthy vs post-stroke, per task, for each mode: the median stroke-probability per
    participant. Training people use out-of-fold (cross-validation) probabilities, i.e. from
    a model that did not see them; the test patients use their test probabilities."""
    from scipy.stats import mannwhitneyu
    from app.research.group_stats import bh_fdr, cliffs_delta
    out = {}
    for mod, md in modes.items():
        rows = pd.DataFrame({"pid": md["oof"]["participant"], "target": md["oof"]["target"],
                             "task": md["oof"]["task"], "prob": md["oof"]["prob"]})
        te = pd.DataFrame({"pid": md["test_trials"]["participant"], "target": 1,
                           "task": md["test_trials"]["task"], "prob": md["test_trials"]["prob"]})
        allr = pd.concat([rows, te], ignore_index=True)
        cells, ps = {}, []
        for scope in ["all"] + list(range(1, 7)):
            sub = allr if scope == "all" else allr[allr["task"] == scope]
            pm = sub.groupby(["pid", "target"])["prob"].median().reset_index()
            h = pm.loc[pm["target"] == 0, "prob"].to_numpy()
            s = pm.loc[pm["target"] == 1, "prob"].to_numpy()
            u, p = mannwhitneyu(s, h, alternative="two-sided")
            cells[str(scope)] = {"healthy_median": float(np.median(h)), "stroke_median": float(np.median(s)),
                                 "cliffs_delta": float(cliffs_delta(u, len(h), len(s))), "p": float(p),
                                 "n_healthy": int(len(h)), "n_stroke": int(len(s)),
                                 "participants": pm["pid"].tolist(), "target": pm["target"].astype(int).tolist(),
                                 "values": [float(v) for v in pm["prob"]]}
            ps.append(p)
        q = bh_fdr(ps)
        for k, qq in zip(cells, q):
            cells[k]["q"] = float(qq)
        out[mod] = cells
    return {"cells": out, "test_patients": test_ids,
            "note": "One value per participant: the median stroke-probability of their trials. Training people are scored "
                    "by a model that did not see them (cross-validation); the test patients by the final model."}


def compare(modes):
    """Best mode = highest share of the held-out stroke patients' trials
    detected as stroke-like at the fixed threshold. Equal shares = no single
    best mode."""
    det = lambda m: modes[m]["test"]["stroke_detected"]
    ranking = sorted(modes, key=det, reverse=True)
    winner = ranking[0]
    tied = [m for m in ranking if abs(det(m) - det(winner)) < 1e-9]
    tie = len(tied) > 1
    lines = [f"{LABEL[m]}: {det(m) * 100:.1f}% of the test stroke trials detected as stroke-like." for m in ranking]
    if tie:
        head = (" and ".join(LABEL[m] for m in tied) + f" detected the same share ({det(winner) * 100:.1f}%); "
                "no single best mode.")
    else:
        head = (f"{LABEL[winner]} detected the most stroke-like trials in the held-out stroke patients "
                f"({det(winner) * 100:.1f}%, next {LABEL[ranking[1]]} {det(ranking[1]) * 100:.1f}%).")
    per_task = {}
    for t in range(1, 7):
        vals = {m: modes[m]["test"]["per_task"].get(t, {}).get("stroke_detected") for m in modes}
        if all(v is not None for v in vals.values()):
            top = max(vals.values())
            per_task[t] = {"values": vals, "best": [m for m, v in vals.items() if abs(v - top) < 1e-9]}
    patients = {}
    for pid in modes["combined"]["test"]["per_patient_detected"]:
        vals = {m: modes[m]["test"]["per_patient_detected"][pid] for m in modes}
        top = max(vals.values())
        patients[pid] = {"values": vals, "best": [m for m, v in vals.items() if abs(v - top) < 1e-9]}
    return {"winner": winner, "tie": tie, "combined_best": winner == "combined" and not tie, "ranking": ranking,
            "headline": head, "text": lines, "per_task": per_task, "per_patient": patients,
            "rule": f"Best mode = highest share of the held-out stroke patients' trials detected as stroke-like at the "
                    f"fixed threshold {FIXED_THRESHOLD:.2f}. Equal shares = no single best mode.",
            "caveat": f"Only {N_TEST_STROKE} stroke patients are in the test set, so one patient changes the rates a lot."}


def design():
    return {
        "test_seed": TEST_SEED, "n_test_stroke": N_TEST_STROKE, "cv_folds": CV_FOLDS,
        "fixed_threshold": FIXED_THRESHOLD,
        "also_tried": ALSO_TRIED,
        "selection_note": SELECTION_NOTE,
        "pipeline": ["SimpleImputer(median)", "StandardScaler", "classifier (class_weight=balanced)"],
        "target": {"0": "healthy dominant arm (DataULdom) - training only",
                   "1": "post-stroke affected arm (DataULpleg)"},
        "threshold_rule": f"Fixed at {FIXED_THRESHOLD:.2f} for all three modes, set by the project (not tuned on data).",
        "verdict_rule": "Per patient and task: median stroke-probability of the trials. Below the threshold = working "
                        "(keep / progress); at or above = not working (change the task).",
        "verdict_text": VERDICT_TEXT,
        "algorithms": {a: {"label": v["label"], "why": v["why"],
                           "grid": {k.replace("clf__", ""): v2 for k, v2 in v["grid"].items()}}
                       for a, v in ALGORITHMS.items()},
        "modalities": {m: {"label": v["label"], "n_features": len(v["columns"])} for m, v in MODALITIES.items()},
    }
