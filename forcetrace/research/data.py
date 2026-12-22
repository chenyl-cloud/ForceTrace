"""The fixed, vetted development subset is the only data entry point."""

import json
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..contracts import ROOT
from ..storage import LABELS

STUDY = ROOT / "experiments" / "v03"
BUNDLE = ROOT / "data" / "development.jsonl"
DIGEST = "60b84fdf1fbd9936fefb6821246adc73bfd72e84d7351df4bedd20fa0a73d04c"
SPEC = json.loads((STUDY / "protocol.json").read_text(encoding="utf-8"))
SEED = SPEC["seed"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def signature(x):
    return sha256(np.asarray(x, dtype="<i4").tobytes()).hexdigest()


@dataclass(frozen=True)
class Data:
    rows: list
    signals: np.ndarray
    y: np.ndarray
    folds: np.ndarray
    ids: np.ndarray
    prefixes: list


def validate(rows):
    require(len(rows) == 128, "Invalid development count")
    for r in rows:
        require(
            set(r) == {"source_id", "fold", "label", "values"}
            and type(r["source_id"]) is int
            and 1 <= r["source_id"] <= 164
            and type(r["fold"]) is int
            and r["label"] in LABELS
            and len(r["values"]) == 90
            and all(type(x) is int and -(2**31) <= x < 2**31 for x in r["values"]),
            "Invalid row",
        )
    ids = np.array([r["source_id"] for r in rows])
    require(len(set(ids)) == 128 and not {45, 46, 92}.intersection(ids), "Excluded or repeated ID")
    x = np.array([r["values"] for r in rows], dtype="<i4").reshape(128, 15, 6)
    prefixes = [signature(a[:5]) for a in x]
    require(
        len(set(map(signature, x))) == 128 and len(set(prefixes)) == 128,
        "Duplicate input or prefix",
    )
    y = np.array([LABELS.index(r["label"]) for r in rows])
    folds = np.array([r["fold"] for r in rows])
    require(np.bincount(y).tolist() == [20, 17, 36, 20, 35], "Class counts changed")
    for k, (train, valid) in enumerate(
        StratifiedKFold(SPEC["folds"], shuffle=True, random_state=SEED).split(ids, y)
    ):
        require(
            np.array_equal(np.flatnonzero(folds == k), valid)
            and len(set(y[train])) == len(set(y[valid])) == 5,
            "Fold mismatch",
        )
    return Data(rows, x, y, folds, ids, prefixes)


def load_development():
    require(not BUNDLE.is_symlink() and BUNDLE.resolve() == BUNDLE, "Expected local bundle")
    raw = BUNDLE.read_bytes()
    require(
        sha256(raw).hexdigest() == DIGEST == SPEC["data_sha256"], "Development checksum mismatch"
    )
    return validate([json.loads(line) for line in raw.splitlines()])
