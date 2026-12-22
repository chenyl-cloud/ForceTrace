"""Shared feature and model definitions. Callers supply exactly one authorized window."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from .storage import LABELS, features

SHORT = ("raw", "stats")
FULL = ("default", "balanced", "sigmoid")
SEED = 42
TREES = 160
INNER = 3


def transform(name, signals):
    x = np.asarray(signals, dtype=float)
    n = 5 if name in SHORT else 15
    if name not in SHORT + FULL or x.ndim != 3 or x.shape[1:] != (n, 6) or not np.isfinite(x).all():
        raise ValueError("Window does not match estimator")
    return x.reshape(len(x), 30) if name == "raw" else features(x)


def fit(name, signals, labels):
    x = transform(name, signals)
    y = np.asarray(labels)
    model = RandomForestClassifier(
        n_estimators=TREES,
        random_state=SEED,
        n_jobs=1,
        class_weight="balanced" if name == "balanced" else None,
    )
    splits = []
    if name == "sigmoid":
        splits = list(StratifiedKFold(INNER, shuffle=True, random_state=SEED).split(x, y))
        model = CalibratedClassifierCV(model, method="sigmoid", ensemble=False, cv=splits, n_jobs=1)
    model.fit(x, y)
    if tuple(model.classes_) != LABELS:
        raise ValueError("Unexpected label order")
    return model, splits
