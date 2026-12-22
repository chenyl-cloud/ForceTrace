"""Reconstruct exploratory pilot comparisons with the public, fixed development folds."""

import argparse
import csv
import io

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from forcetrace.contracts import ROOT
from forcetrace.research.data import load_development
from forcetrace.storage import LABELS, features

OUT = ROOT / "experiments/v11/baselines.csv"


def reconstruct():
    data = load_development()
    with (ROOT / "experiments/v03/results/oof.csv").open(encoding="utf8") as src:
        archived = {(r["model"], int(r["source_id"])): r["top1"] for r in csv.DictReader(src)}
    models = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2500)),
        "CART": DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=42),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(C=3, gamma="scale")),
        "RF stats": RandomForestClassifier(n_estimators=160, random_state=42, n_jobs=1),
    }
    models["RF raw"] = models["RF stats"]
    result = io.StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(
        [
            "points",
            "model",
            "correct",
            "pooled_macro_f1",
            "fold_mean",
            "fold_sd",
            "fold_1",
            "fold_2",
            "fold_3",
            "fold_4",
            "fold_5",
        ]
    )
    for points in (5, 15):
        signals = data.signals[:, :points].astype(float)
        for name, model in models.items():
            x = signals.reshape(len(signals), -1) if name == "RF raw" else features(signals)
            y = data.y
            pred = np.full_like(y, -1)
            folds = []
            for fold in range(5):
                valid = data.folds == fold
                estimator = clone(model).fit(x[~valid], y[~valid])
                pred[valid] = estimator.predict(x[valid])
                folds.append(f1_score(y[valid], pred[valid], average="macro"))
            if -1 in pred or len(pred) != 128:
                raise ValueError("Incomplete predictions")
            ref = {(5, "RF raw"): "raw", (5, "RF stats"): "stats", (15, "RF stats"): "default"}.get(
                (points, name)
            )
            if ref and any(
                archived[ref, i] != LABELS[p] for i, p in zip(data.ids, pred, strict=True)
            ):
                raise ValueError(f"Unexpected drift relative to v0.3: {ref}")
            values = [
                f1_score(y, pred, average="macro"),
                np.mean(folds),
                np.std(folds, ddof=1),
                *folds,
            ]
            writer.writerow([points, name, int(sum(y == pred)), *[f"{v:.8f}" for v in values]])
    return result.getvalue().encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = reconstruct()
    if args.write:
        OUT.write_bytes(data)
    elif data != OUT.read_bytes():
        raise ValueError("Baseline table differs")
    print("12 descriptive comparisons checked on 128 development records.")
