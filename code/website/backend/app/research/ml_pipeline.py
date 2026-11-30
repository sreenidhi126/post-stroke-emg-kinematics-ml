"""Shared model definitions: feature sets (modes), algorithms and the
preprocessing pipeline. The training/testing design itself is in
stroke_test.py (healthy data trains only; held-out stroke patients test).
"""

import itertools

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app import config

MODALITIES = {
    "emg": {"label": "EMG-only", "columns": config.emg_feature_columns()},
    "kin": {"label": "Kinematics-only", "columns": config.kin_feature_columns()},
    "combined": {"label": "Combined EMG + kinematics",
                 "columns": config.emg_feature_columns() + config.kin_feature_columns()},
}

ALGORITHMS = {
    "logreg": {
        "label": "Logistic Regression",
        "why": "Linear, transparent baseline; coefficients are interpretable and it is hard to over-fit with L2 regularisation on ~480 training trials.",
        "estimator": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        "default": {"clf__C": 1.0},
    },
    "rf": {
        "label": "Random Forest",
        "why": "Captures non-linear interactions between features without assuming a shape; robust to feature scale and outliers.",
        "estimator": RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                            class_weight="balanced", n_jobs=-1, random_state=0),
        "grid": {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 5]},
        "default": {"clf__max_depth": None, "clf__min_samples_leaf": 1},
    },
    "svm": {
        "label": "Support Vector Machine (RBF)",
        "why": "Strong for small samples with many correlated features; the RBF kernel allows a smooth non-linear boundary.",
        "estimator": SVC(kernel="rbf", gamma="scale", class_weight="balanced"),
        "grid": {"clf__C": [0.1, 1.0, 10.0]},
        "default": {"clf__C": 1.0},
    },
}


def make_pipeline(algo):
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", clone(ALGORITHMS[algo]["estimator"]))])


def _round(d, nd=4):
    if isinstance(d, dict):
        return {k: _round(v, nd) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v, nd) for v in d]
    if isinstance(d, (float, np.floating)):
        return None if not np.isfinite(d) else round(float(d), nd)
    if isinstance(d, np.integer):
        return int(d)
    return d


def grid(algo):
    g = ALGORITHMS[algo]["grid"]
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[g[k] for k in keys])]
