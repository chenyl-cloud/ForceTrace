"""Outer predictions and training-only calibration assignments."""

from dataclasses import dataclass

import numpy as np

from ..estimators import FULL, INNER, SEED, SHORT, TREES, fit, transform
from ..storage import LABELS
from .data import SPEC, require


@dataclass
class Study:
    scores: dict
    splits: list
    models: dict


def fit_oof(data):
    require(
        FULL == tuple(SPEC["full"])
        and SHORT == tuple(SPEC["short"])
        and (INNER, SEED, TREES) == (SPEC["calibration_folds"], SPEC["seed"], SPEC["trees"]),
        "Estimator and protocol disagree",
    )
    scores = {name: np.full((len(data.y), len(LABELS)), np.nan) for name in FULL + SHORT}
    models, splits = {}, []
    for fold in range(SPEC["folds"]):
        tr, va = [np.flatnonzero(mask) for mask in (data.folds != fold, data.folds == fold)]
        require(not set(data.ids[tr]).intersection(data.ids[va]), "Outer validation overlap")
        entry = {
            "fold": fold,
            "train_ids": data.ids[tr].tolist(),
            "validation_ids": data.ids[va].tolist(),
        }
        splits.append(entry)
        for name, out in scores.items():
            n = 5 if name in SHORT else 15
            # Slice before selecting rows. Short fits never receive full observations.
            x = data.signals[:, :n]
            model, inner = fit(name, x[tr], np.array(LABELS)[data.y[tr]])
            if inner:
                entry["inner"] = []
                for train, held in inner:
                    require(
                        not np.intersect1d(train, held).size and len(set(data.y[tr[held]])) == 5,
                        "Invalid calibration assignments",
                    )
                    entry["inner"].append(
                        {
                            "fit": data.ids[tr[train]].tolist(),
                            "calibrate": data.ids[tr[held]].tolist(),
                        }
                    )
            models[fold, name] = model
            require(np.isnan(out[va]).all(), "Repeated validation row")
            out[va] = model.predict_proba(transform(name, x[va]))
    for out in scores.values():
        require(
            np.isfinite(out).all()
            and np.all((0 <= out) & (out <= 1))
            and np.allclose(out.sum(axis=1), 1, atol=1e-12, rtol=0),
            "Incomplete probabilities",
        )
    return Study(scores, splits, models)
