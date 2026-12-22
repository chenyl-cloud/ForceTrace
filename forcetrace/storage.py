"""Application-side access to a prepared, label-free SQLite database and two local forests."""

import json
import sqlite3
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import sklearn

from .contracts import ROOT

ARTIFACTS = ROOT / "artifacts" / "dev"
LIVE_ARTIFACTS = ROOT / "artifacts" / "dev-v03"
CHANNELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
LABELS = (
    "bottom_collision",
    "bottom_obstruction",
    "collision_in_part",
    "collision_in_tool",
    "normal",
)


def features(batch: np.ndarray) -> np.ndarray:
    """Six statistics per channel. Input is already restricted to the visible samples."""
    x = np.asarray(batch, dtype=float)
    if x.ndim != 3 or x.shape[1:] not in ((5, 6), (15, 6)) or not np.isfinite(x).all():
        raise ValueError("Invalid signal")
    return np.hstack(
        [
            x.mean(1),
            x.std(1),
            x.min(1),
            x.max(1),
            x[:, -1] - x[:, 0],
            np.abs(np.diff(x, axis=1)).mean(1),
        ]
    )


def summarize(x: np.ndarray) -> dict:
    return {
        name: {"min": int(col.min()), "max": int(col.max()), "delta": int(col[-1]) - int(col[0])}
        for name, col in zip(CHANNELS, x.T, strict=True)
    }


class Development:
    @classmethod
    def current(cls):
        from .profiles import CURRENT

        live = cls(LIVE_ARTIFACTS)
        if live.profile is not CURRENT or live.fixture:
            raise ValueError("实时工件与本版不符")
        return live

    def __init__(self, path: Path = ARTIFACTS):
        from .profiles import CURRENT, profile_for

        self.path = path
        info = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.version = info["db_version"]
        self.model_version = info["model_version"]
        self.profile = profile_for(self.model_version)
        if self.profile is CURRENT and (
            info.get("policy_version") != CURRENT.policy
            or info.get("train_count") != 102
            or info.get("validation_fold") != 1
            or info.get("seed") != 42
        ):
            raise ValueError("当前策略与训练配置不一致")
        self.allowed = frozenset(info["allowed_events"])
        self.fixture = info["fixture"]
        if sklearn.__version__ != info["sklearn"]:
            raise ValueError("请使用当前锁定环境重新训练开发模型")
        # Only local build output is supported. Never accept an uploaded joblib file.
        source = path / "models.joblib"
        if sha256(source.read_bytes()).hexdigest() != info["model_sha256"]:
            raise ValueError("开发模型校验失败，请重新训练")
        self.forests = joblib.load(source)
        for n in (5, 15):
            model = self.forests[n]
            name = self.profile.estimator(n)
            if (
                tuple(model.classes_) != LABELS
                or model.n_features_in_ != (30 if name == "raw" else 36)
                or model.class_weight != ("balanced" if name == "balanced" else None)
                or model.n_estimators != 160
                or model.random_state != 42
            ):
                raise ValueError("模型与特征版本不匹配")

    def _connect(self):
        uri = (self.path / "events.sqlite").resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, timeout=1)
        db.execute("PRAGMA query_only=ON")
        if db.execute("SELECT version FROM meta").fetchone() != (self.version,):
            db.close()
            raise ValueError("Data version mismatch")
        return db

    def fetch(self, event: str, first: int, last: int) -> np.ndarray:
        if (first, last) not in {(1, 5), (6, 15), (1, 15)}:
            raise ValueError("Invalid range")
        deadline = time.monotonic() + 2.0
        with closing(self._connect()) as db:
            db.set_progress_handler(lambda: int(time.monotonic() > deadline), 50)
            rows = db.execute(
                "SELECT sample_idx,Fx,Fy,Fz,Tx,Ty,Tz FROM samples "
                "WHERE event_id=? AND sample_idx BETWEEN ? AND ? ORDER BY sample_idx",
                (event, first, last),
            ).fetchall()
        if not rows and first == 1:
            raise LookupError("No record")
        if [r[0] for r in rows] != list(range(first, last + 1)):
            raise ValueError("Missing sample")
        if any(type(v) is not int or not -(2**31) <= v < 2**31 for r in rows for v in r[1:]):
            raise ValueError("Invalid measurement")
        return np.array([r[1:] for r in rows], dtype=np.int32)

    def note(self, subject: str) -> str | None:
        if not self.fixture:
            return None
        with closing(self._connect()) as db:
            row = db.execute("SELECT note FROM test_notes WHERE subject=?", (subject,)).fetchone()
        return row[0] if row else None

    def predict(self, window: np.ndarray) -> dict[str, float]:
        from .estimators import transform

        name = self.profile.estimator(len(window))
        probs = self.forests[len(window)].predict_proba(transform(name, window[None]))[0]
        return dict(zip(LABELS, probs.tolist(), strict=True))
