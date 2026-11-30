"""Integration point for the trained ML models (EMG-only, kinematics-only,
combined). Nothing is trained or bundled yet, so get_status() reports
'not_available' and the website shows no prediction.

To connect a model later, place in backend/models/<name>/:
    model.joblib      a fitted sklearn Pipeline (imputer/scaler fitted on training folds only)
    metadata.json     {
        "name": "...", "modality": "emg" | "kin" | "combined",
        "feature_columns": [... exact order used in training ...],
        "validated": true,
        "validation": {"scheme": "LeaveOneGroupOut(ParticipantID)",
                       "summary_metrics_file": "summary_metrics.csv",
                       "balanced_accuracy_mean": ..., "balanced_accuracy_sd": ...},
        "output_meaning": "class 1 = resembles stroke affected-arm trials in the training data",
        "calibrated": false
    }
A model whose metadata lacks "validated": true, or whose metrics file is
missing, is refused. Probabilities are shown only if "calibrated" is true.
"""

import json

from app import config

REQUIRED_META = ["name", "modality", "feature_columns", "validated", "validation", "output_meaning"]


def _check(model_dir):
    meta_path = model_dir / "metadata.json"
    if not (model_dir / "model.joblib").exists() or not meta_path.exists():
        return None, "model.joblib or metadata.json missing"
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        return None, f"metadata missing {missing}"
    if meta.get("validated") is not True:
        return None, "metadata does not mark the model as validated"
    mfile = meta["validation"].get("summary_metrics_file")
    if not mfile or not (model_dir / mfile).exists():
        return None, "validation metrics file not found"
    return meta, None


def get_status():
    """Status of the research models trained by scripts/run_research.py."""
    from app.research import results
    st = results.status()
    if st["models_trained"]:
        m = results.models()
        sel = {k: v["algorithm_label"] for k, v in m["modes"].items()}
        return {"available": True, "selected": sel, "run": st["run"],
                "reason": f"Models trained on 10 healthy + {len(m['split']['train_stroke'])} stroke patients and tested on "
                          f"{len(m['split']['test_stroke'])} held-out stroke patients (see Model training & testing)."}
    return {"available": False, "reason": "Model not trained yet. Run: python scripts/run_research.py"}


def get_external_status():
    models, rejected = [], []
    if config.MODELS_DIR.exists():
        for d in sorted(p for p in config.MODELS_DIR.iterdir() if p.is_dir()):
            meta, err = _check(d)
            if meta:
                models.append({"dir": d.name, "name": meta["name"], "modality": meta["modality"],
                               "calibrated": bool(meta.get("calibrated")),
                               "validation": meta["validation"],
                               "output_meaning": meta["output_meaning"]})
            else:
                rejected.append({"dir": d.name, "reason": err})
    if not models:
        return {"available": False, "models": [], "rejected": rejected,
                "reason": "ML modelling has not been run yet; no validated model is loaded, "
                          "so no model prediction is shown."}
    return {"available": True, "models": models, "rejected": rejected,
            "reason": "Validated model(s) found. Per-trial inference is not yet wired into the "
                      "movement analysis; see app/ml/registry.py predict()."}


def predict(model_dir_name, features_df):
    """Offline inference on uploaded trials. Deliberately not called by the
    analysis yet: enable only after LOGO results have been reviewed and the
    meaning of the output has been agreed with the project owner."""
    import joblib
    d = config.MODELS_DIR / model_dir_name
    meta, err = _check(d)
    if err:
        raise RuntimeError(f"Model refused: {err}")
    missing = [c for c in meta["feature_columns"] if c not in features_df.columns]
    if missing:
        raise ValueError(f"Upload lacks {len(missing)} model feature columns, e.g. {missing[:3]}")
    model = joblib.load(d / "model.joblib")
    X = features_df[meta["feature_columns"]]
    out = {"predicted_class": model.predict(X).tolist()}
    if meta.get("calibrated") and hasattr(model, "predict_proba"):
        out["probability_class1"] = model.predict_proba(X)[:, 1].tolist()
    return out
