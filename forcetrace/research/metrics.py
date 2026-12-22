"""Fixed-label metrics for individual predictions and paired resamples."""

import numpy as np

from ..storage import LABELS
from .data import SPEC


def ranks(probs):
    return np.argsort(-probs, axis=1, kind="stable")


def gaps(probs):
    s = np.sort(probs, axis=1)
    return s[:, -1] - s[:, -2]


def macro(y, predicted):
    """Vectorized five-class F1 along the sample axis; undefined classes count as zero."""
    y, p = np.broadcast_arrays(y, predicted)
    f1 = []
    for k in range(len(LABELS)):
        a, b = y == k, p == k
        f1.append(2 * (a & b).sum(axis=-1) / np.maximum(1, a.sum(axis=-1) + b.sum(axis=-1)))
    return np.mean(f1, axis=0)


def qstats(x):
    lo, med, hi = np.quantile(x, [0.025, 0.50, 0.975])
    return {
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "p025": lo,
        "median": med,
        "p975": hi,
    }


def describe(y, probs):
    rank = ranks(probs)
    pred = rank[:, 0]
    hit = pred == y
    top2 = (rank[:, :2] == y[:, None]).any(1)
    n = len(y)
    confidence = probs.max(1)
    bins = SPEC["bins"]
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    rel = []
    ece = 0.0
    for j in range(bins):
        selected = index == j
        size = int(selected.sum())
        conf = float(confidence[selected].mean()) if size else None
        accuracy = float(hit[selected].mean()) if size else None
        rel.append(
            {
                "low": j / bins,
                "high": (j + 1) / bins,
                "n": size,
                "confidence": conf,
                "accuracy": accuracy,
            }
        )
        if size:
            ece += size / n * abs(conf - accuracy)
    counts = np.zeros((5, 5), dtype=int)
    np.add.at(counts, (y, pred), 1)
    per_class = {}
    for j, label in enumerate(LABELS):
        a = int(counts[j, :].sum())
        b = int(counts[:, j].sum())
        tp = int(counts[j, j])
        per_class[label] = {
            "n": a,
            "predictions": b,
            "correct": tp,
            "top2": int(top2[y == j].sum()),
            "precision": tp / b if b else None,
            "recall": tp / a if a else None,
            "f1": 2 * tp / (a + b) if a + b else 0,
        }
    return {
        "n": n,
        "correct": int(hit.sum()),
        "accuracy": hit.mean(),
        "macro_f1": macro(y, pred),
        "top2": int(top2.sum()),
        "tied": int((gaps(probs) <= SPEC["tie_epsilon"]).sum()),
        "brier": np.square(probs - np.eye(5)[y]).sum(axis=1).mean(),
        "log_loss": -np.log(np.clip(probs[np.arange(n), y], np.finfo(float).eps, 1.0)).mean(),
        "ece": ece,
        "reliability": rel,
        "confusion": counts.tolist(),
        "per_class": per_class,
        "abnormal_as_normal": int(counts[:4, 4].sum()),
        "normal_as_abnormal": int(counts[4, :4].sum()),
    }
