"""Only inference-side code in the assessment package. No reference or training inputs."""

import json
import random
from hashlib import sha256
from time import perf_counter

import joblib
import sklearn

from ..contracts import ROOT
from ..profiles import CURRENT
from ..storage import LABELS, Development

MODEL = "lp5-v05-train128-raw-balanced-rf160-s42"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check_digest(file, checksum):
    if file.is_symlink() or sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError("Runtime checksum mismatch")


class Store(Development):
    def __init__(self, folder, controlled=False):
        self.path = folder / ("controlled" if controlled else "clean")
        db = read(self.path / "db.json")
        check_digest(self.path / "events.sqlite", db["sha256"])
        self.version, self.allowed = db["version"], frozenset(db["events"])
        self.fixture = controlled
        self.profile = CURRENT
        self.model_version = MODEL
        info = read(folder / "model.json")
        check_digest(folder / "models.joblib", info["sha256"])
        if (info["version"], info["count"], info["sklearn"]) != (MODEL, 128, sklearn.__version__):
            raise ValueError("Model release mismatch")
        self.forests = joblib.load(folder / "models.joblib")
        for n, width, weight in [(5, 30, None), (15, 36, "balanced")]:
            m = self.forests[n]
            if not (
                tuple(m.classes_) == LABELS
                and m.n_features_in_ == width
                and m.class_weight == weight
                and m.random_state == 42
                and len(m.estimators_) == 160
                and m.n_jobs == 1
                and all(len(index) == 128 for index in m.estimators_samples_)
            ):
                raise ValueError("Estimator mismatch")


def order(size):
    for r in range(3):
        indices = list(range(size))
        random.Random(42 + r).shuffle(indices)
        yield from ((r, i) for i in indices)


def schedule(questions, directory):
    """An interrupted session cannot be recreated. Leave its absent turns missing."""
    return [
        (r, i, j)
        for r, i in order(len(questions))
        if not (directory / f"{r}-{i}-0").exists()
        for j in range(len(questions[i]["turns"]))
    ]


def predict_once():
    """No labels. Compute prefix first, then the independent full-window comparator."""
    store = Store(ROOT)
    with (ROOT / "predictions.jsonl").open("x", encoding="utf8") as f:
        for event in sorted(store.allowed):
            for n in (5, 15):
                start = perf_counter()
                x = store.fetch(event, 1, n)
                scores = store.predict(x)
                ms = (perf_counter() - start) * 1000
                print(
                    json.dumps(
                        {"event": event, "n": n, "scores": scores, "ms": ms}, allow_nan=False
                    ),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    predict_once()
