"""Validation-only channel shuffles. One order per fold and repeat across both windows."""

import numpy as np

from ..estimators import transform
from ..storage import CHANNELS
from .data import SEED, SPEC, require
from .metrics import macro, qstats


def exchanged(x, channel, order):
    require(sorted(order) == list(range(len(x))), "Not a permutation of the same validation fold")
    out = x.copy()
    out[:, :, channel] = x[order, :, channel]
    return out


def sensitivity(data, study, short, full):
    rng = np.random.default_rng(SEED)
    repeats = SPEC["permutations"]
    result = {}
    records = []
    permutations = []
    for fold in range(SPEC["folds"]):
        val = np.flatnonzero(data.folds == fold)
        permutations.append([rng.permutation(len(val)) for _ in range(repeats)])
    for name, n in [(short, 5), (full, 15)]:
        base = macro(data.y, study.scores[name].argmax(axis=1))
        result[name] = {}
        for j, channel in enumerate(CHANNELS):
            preds = np.full((repeats, len(data.y)), -1, dtype=int)
            for fold, orders in enumerate(permutations):
                idx = np.flatnonzero(data.folds == fold)
                x = data.signals[:, :n][idx]
                changed = np.concatenate([exchanged(x, j, order) for order in orders])
                p = study.models[fold, name].predict_proba(transform(name, changed))
                preds[:, idx] = p.argmax(1).reshape(repeats, -1)
            require((preds >= 0).all(), "Missing permutation output")
            score = macro(data.y, preds)
            result[name][channel] = qstats(base - score)
            for i, f in enumerate(score):
                records.append(
                    {
                        "model": name,
                        "points": n,
                        "channel": channel,
                        "repeat": i + 1,
                        "original_f1": base,
                        "macro_f1": f,
                        "drop": base - f,
                    }
                )
    return result, records
