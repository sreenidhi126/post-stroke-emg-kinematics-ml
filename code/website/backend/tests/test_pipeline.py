"""Checks for the analysis logic (no server needed).

    cd backend
    python -m pytest tests -q          # or: python tests/test_pipeline.py
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.services import handlers  # noqa: E402
from app.services.reference import ref_stats, modality_scores, zscores, ALL_COLS  # noqa: E402

SAMPLES = BACKEND.parent / "sample_uploads"


def _files(prefix):
    return [(p.name, p.read_bytes()) for p in sorted(SAMPLES.glob(prefix + "*"))]


def _csv(df):
    return df.to_csv(index=False).encode()


def test_reference_loads_expected_counts():
    ref = handlers.reference()
    assert len(ref.trials) == 599
    assert ref.trials["ParticipantID"].nunique() == 20
    assert int(ref.trials[ALL_COLS].isna().sum().sum()) == 385


def test_robust_z_basic():
    ref = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    c, s = ref_stats(ref)
    assert c[0] == 3.0 and s[0] > 0
    assert abs(zscores(np.array([3.0]), c, s)[0]) < 1e-12


def test_coverage_rule_marks_insufficient():
    z = np.full(len(ALL_COLS), 1.0)
    z[84:] = np.nan                      # no kinematic features
    sc = modality_scores(z)
    assert np.isfinite(sc["emg"][0]) and np.isnan(sc["kin"][0]) and np.isnan(sc["combined"][0])


def test_full_upload_and_analysis_st01():
    up = handlers.upload(_files("ST01_DataULpleg"))
    assert up["status"] == "ready"
    res = handlers.analyse(up["upload_id"], "ST01", "DataULpleg")
    assert [m["task_index"] for m in res["movements"]] == [1, 2, 3, 4, 5, 6]
    # ST01 is a test patient (v12) -> model verdicts are given
    assert all(m["ml_result"]["status"] == "ok" for m in res["movements"])
    assert res["movements"][0]["emg_curves"] is not None
    assert not res["subject"]["excluded_from_healthy_reference"]


def test_healthy_participant_excluded_from_own_reference():
    up = handlers.upload(_files("HS02_DataULdom"))
    res = handlers.analyse(up["upload_id"], "HS02", "DataULdom")
    assert res["subject"]["excluded_from_healthy_reference"]
    assert all(m["reference"]["n_healthy_participants"] == 9 for m in res["movements"])


def test_missing_kinematics_falls_back_to_emg():
    f = pd.read_csv(SAMPLES / "ST06_DataULpleg_features.csv")
    kin = [c for c in f.columns if c.startswith("Angle")]
    f.loc[f["TaskIndex"] == 5, kin] = np.nan
    up = handlers.upload([("f.csv", _csv(f))])
    res = handlers.analyse(up["upload_id"], "ST06", "DataULpleg")
    t5 = res["movements"][4]
    assert t5["basis"] == "emg" and t5["scores"]["kin"]["status"] == "insufficient"


def test_test_participant_gets_predictions():
    up = handlers.upload(_files("ST01_DataULpleg"))
    res = handlers.analyse(up["upload_id"], "ST01", "DataULpleg")
    assert res["model_prediction"]["status"] == "ok"
    assert res["model_prediction"]["origin"] == "held_out"
    assert res["movements"][0]["ml_result"]["modes"]["combined"]["verdict"] in ("working", "not_working")


def test_split_stroke_only_test_set():
    m = handlers.research_models()
    sp = m["split"]
    assert len(sp["train_healthy"]) == 10 and sp["healthy_in_test"] == 0
    assert sp["test_stroke"] == ["ST01", "ST08"] and len(sp["train_stroke"]) == 8
    # missing values: ST01 Hand-to-head kinematics left out of kin/combined training only
    mi = m["missing"]
    assert mi["emg_missing"] == 0 and mi["n_values"] == 385
    # ST01 (whole Hand-to-head shoulder data missing) is now a test patient: nothing is excluded from training,
    # and its Hand-to-head test trials use the training median for that task
    assert mi["excluded_from_kin_training"] == []
    assert {"participant": "ST01", "task": 5, "how": "task_median"} in mi["test_tasks_with_filled_values"]
    gp = m["group_probability"]["cells"]
    assert set(gp) == {"emg", "kin", "combined"} and gp["combined"]["all"]["n_healthy"] == 10
    assert not set(sp["test_stroke"]) & set(sp["train_stroke"])
    assert sp["n_train_trials"] + sp["n_test_trials"] == 599
    for mod in ("emg", "kin", "combined"):
        md = m["modes"][mod]
        assert 0 < md["threshold"] < 1
        assert md["test"]["n"] == sp["n_test_trials"]
        assert set(md["test_trials"]["participant"]) == set(sp["test_stroke"])
    # a healthy upload gets no verdict
    up = handlers.upload(_files("HS02_DataULdom"))
    r = handlers.progress(up["upload_id"], "HS02", "DataULdom")
    assert r["available"] is False and r["origin"] == "healthy"


def test_angle_timeseries_extractor_and_upload(tmp_dir=None):
    """Uses a SYNTHETIC .mat file (sine waves) only to check parsing, upload,
    feature calculation and the time-series endpoint."""
    import tempfile
    sys.path.insert(0, str(BACKEND / "tests"))
    sys.path.insert(0, str(BACKEND / "scripts"))
    from make_synthetic_mat import build
    import extract_angle_timeseries as ext
    d = Path(tempfile.mkdtemp())
    build(d / "SYNTH01.mat")
    ext.main(["--data", str(d), "--out", str(d / "out")])
    csv = d / "out" / "SYNTH01_angle_timeseries.csv"
    ts = pd.read_csv(csv)
    assert "Angle19" not in ts.columns and ts["Angle5"].isna().sum() > 0   # gaps kept, not filled
    up = handlers.upload([(csv.name, csv.read_bytes())])
    assert up["status"] == "ready" and up["summary"]["has_timeseries"]
    res = handlers.analyse(up["upload_id"], "SYNTH01", "DataULpleg")
    assert all(m["basis"] == "kin" for m in res["movements"])          # no EMG in a time-series-only upload
    # features computed like the project script: population SD, ROM = max - min
    g = ts[(ts.TaskIndex == 1) & (ts.TrialID == 1)]["Angle3"].to_numpy()
    f = handlers.session_store.get(up["upload_id"])["data"]["features"]
    row = f[(f.TaskIndex == 1) & (f.TrialID == 1)].iloc[0]
    assert np.isclose(row["Angle3_Std"], np.std(g)) and np.isclose(row["Angle3_RangeOfMotion"], g.max() - g.min())
    t = handlers.timeseries(up["upload_id"], "SYNTH01", "DataULpleg", 2)
    assert t["available"] and len(t["trials"]) == 2


def test_activity_maps():
    a = handlers.activity(4)
    assert a["group"] and len(a["group"]["angles"]) == 18 and len(a["group"]["channels"]) == 12
    assert all(x["deviation_level"] in ("green", "yellow", "orange", "red", "grey") for x in a["group"]["angles"])
    up = handlers.upload(_files("ST03_DataULpleg"))
    b = handlers.activity(4, up["upload_id"], "ST03", "DataULpleg")
    assert b["recording"] and b["recording"]["angles"][0]["name"] == "ScapFlx"


def test_emg_view_and_sessions_progress():
    v = handlers.emg_view(1)
    assert len(v["channels"]) == 12 and v["curves"]["MeanFrequency"][1]["healthy"]["n"] == 10
    demo = BACKEND.parent / "test_data" / "synthetic_two_sessions" / "DEMO_ST01_two_sessions_SYNTHETIC.csv"
    if not demo.exists():
        return  # run scripts/make_test_data.py first
    up = handlers.upload([(demo.name, demo.read_bytes())])
    assert up["summary"]["has_sessions"]
    r = handlers.progress(up["upload_id"], "DEMO_ST01", "DataULpleg")
    assert r["available"] and r["two_sessions"] and r["demo"]
    trend = {c["task"]: c["trend"] for c in r["cards"]}
    # designed (demo_design.json): task 3 shifted towards healthy, task 5 away (already at the ceiling for ST01)
    assert trend[3] == "closer" and trend[5] in ("further", "same")
    assert 3 in r["keep"] and 5 in r["change"]
    # a changed threshold is applied
    r2 = handlers.progress(up["upload_id"], "DEMO_ST01", "DataULpleg", None, None, {"combined": 0.999})
    assert r2["thresholds_used"]["combined"] == 0.999
    a = handlers.analyse(up["upload_id"], "DEMO_ST01", "DataULpleg", "1")
    assert a["session"] == "1" and a["subject"]["n_trials"] == 30


def test_validation_errors():
    f = pd.read_csv(SAMPLES / "ST06_DataULpleg_features.csv")
    assert handlers.upload([("d.csv", _csv(pd.concat([f, f.iloc[:1]])))])["status"] == "error"
    assert handlers.upload([("k.csv", _csv(f.drop(columns=["TrialID"])))])["status"] == "error"
    assert handlers.upload([("x.mat", b"abc")])["status"] == "error"
    g = f.copy()
    g.loc[g["TaskIndex"] == 6, "TaskIndex"] = 9
    up = handlers.upload([("g.csv", _csv(g))])
    assert up["status"] == "ready"
    res = handlers.analyse(up["upload_id"], "ST06", "DataULpleg")
    assert res["movements"][5]["status"] == "no_data"


def test_emg_preprocessing():
    import numpy as np
    from scipy import signal
    from app.services import emg_preprocessing as ep
    v = ep.view()
    assert v["params"]["order"] == 4 and v["params"]["low"] == 20 and v["params"]["high"] == 450 and v["params"]["fs"] == 1000
    assert v["n_features"] == 84 and len(v["features"]) == 7
    mk = v["response"]["marks"]
    assert abs(mk["20"]["single_db"] + 3.01) < 0.05 and abs(mk["450"]["single_db"] + 3.01) < 0.05
    assert abs(mk["20"]["zero_phase_db"] + 6.02) < 0.1 and abs(mk["55.5"]["zero_phase_db"]) < 0.1
    # zero phase: a pure in-band sine is not shifted in time
    t = np.arange(0, 2, 1 / 1000); x = np.sin(2 * np.pi * 80 * t)
    y = ep.bandpass(x)
    assert np.max(np.abs(y[300:-300] - x[300:-300])) < 0.01
    assert v["example"]["source"] in ("schematic", "actual")


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(fns)} checks passed")
