"""Local inference and short-lived, read-only views of completed turns."""

import csv
import re
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..agent import run
from ..assessment.runtime import Store, check_digest
from ..backend import DEEPSEEK_ENDPOINTS, Backend, Config
from ..profiles import CURRENT
from ..rules import Rules
from ..session import Session
from ..storage import CHANNELS, Development
from ..verifier import Rejected, check_policy_claims
from . import DEMO_HASH, FORMAL_HASH, HOME, VERSION

POLICY = {
    **CURRENT.cards["policy"],
    "version": f"workbench-{VERSION}",
    "source": "ForceTrace · docs/PROTOCOL.md §2 · experiments/v05/summary.json",
    "text": CURRENT.cards["policy"]["text"].replace("尚未做独立测试。", "独立评测已完成。"),
}
PROFILE = replace(CURRENT, cards={**CURRENT.cards, "policy": POLICY})
MAX_BYTES = 4096


def parse_signal(payload):
    """Validate the complete import before authorizing any individual window."""
    if not 0 < len(payload) <= MAX_BYTES:
        raise ValueError("CSV size")
    try:
        rows = list(csv.reader(StringIO(payload.decode("utf-8-sig")), strict=True))
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("CSV encoding") from exc
    if len(rows) != 16 or tuple(rows[0]) != CHANNELS:
        raise ValueError("CSV shape")
    if any(
        len(row) != 6 or not all(re.fullmatch(r"[+-]?[0-9]{1,10}", v) for v in row)
        for row in rows[1:]
    ):
        raise ValueError("Integers only")
    signal = np.array(rows[1:], dtype=np.int64)
    if np.any(signal < -(2**31)) or np.any(signal >= 2**31):
        raise ValueError("Signed int32 required")
    return signal.astype(np.int32)


class LocalStore(Development):
    """A per-session replacement for the sample source. No filenames or persistent copies."""

    def __init__(self, models, payloads):
        if not 1 <= len(payloads) <= 2:
            raise ValueError("Expected one or two files")
        self._data = {f"EX{i:02}": parse_signal(b) for i, b in enumerate(payloads, 1)}
        self.allowed = frozenset(self._data)
        self.model_version = models.model_version
        self.forests = models.forests
        self.profile = PROFILE
        self.version = "session-csv-v11"
        self.fixture = False

    def fetch(self, event, first, last):
        if (first, last) not in {(1, 5), (6, 15), (1, 15)}:
            raise ValueError("Bad interval")
        return self._data[event][first - 1 : last].copy()


def open_session(mode="replay", payloads=(), home=HOME):
    if mode not in {"replay", "demo", "local"} or (mode != "local" and payloads):
        raise ValueError("Bad source")
    folder = home / "demo" if mode == "demo" else home
    if home.is_symlink() or folder.is_symlink() or (home / "clean").is_symlink():
        raise ValueError("Linked runtime")
    # Pin the actual serialized bytes before either constructor calls joblib.load.
    check_digest(folder / "models.joblib", DEMO_HASH if mode == "demo" else FORMAL_HASH)
    if mode == "demo":
        store = Development(folder)
        if store.profile is not CURRENT or store.fixture:
            raise ValueError("Not the demonstration model")
        store.allowed = store.allowed - {"E0ZZ"}  # archived missing-record test
    else:
        store = Store(folder)
        if mode == "local":
            store = LocalStore(store, payloads)
    store.profile = PROFILE
    return Session(store)


def planner(online=False):
    if not online:
        return Rules()
    cfg = Config.from_env()
    if not cfg.local and cfg.base_url not in DEEPSEEK_ENDPOINTS:
        raise ValueError("Unsupported endpoint")
    return Backend(cfg)


def observation(window):
    p = window.prediction
    return {
        "event": window.event,
        "samples": window.samples.tolist(),
        "summary": window.read["data"]["summary"],
        "read": window.read["evidence_id"],
        "fetched": window.read["data"]["fetched_points"],
        "classification": p["evidence_id"] if p else None,
        "prediction": {
            key: p["data"][key]
            for key in ("level", "scores", "gap", "top2", "group_gap", "group_scores", "top_tied")
        }
        if p
        else None,
    }


def ask(session, question, backend=None, on_action=None):
    backend = backend or Rules()
    if isinstance(session.store, LocalStore) and type(backend) is not Rules:
        raise ValueError("Imported data must stay offline")
    with TemporaryDirectory(prefix="forcetrace-turn-") as tmp:
        result = run(
            session,
            backend,
            question,
            directory=Path(tmp),
            task_id="workbench",
            on_action=on_action,
        )
    r, turn = result.record, result.turn
    # A revised card is a distinct Profile. Enforce the current verifier's stricter
    # identity-specific threshold checks as well, without touching the frozen code.
    if result.answer and any(c["data"]["topic"] == "policy" for c in turn.cards):
        try:
            check_policy_claims(result.answer, CURRENT)
        except Rejected:
            r.update(answer=None, status="verification_failed")
            r["drafts"][-1]["valid"] = False
    if not result.answer or result.answer["kind"] == "error":
        session.current = None
    return {
        **{
            k: r[k]
            for k in (
                "user_input",
                "status",
                "answer",
                "processing_ms",
                "source",
                "model_version",
                "policy_version",
                "time",
                "run_id",
            )
        },
        "version": VERSION,
        "data_source": "local_csv"
        if isinstance(session.store, LocalStore)
        else ("training_replay" if isinstance(session.store, Store) else "fold_demo"),
        "actions": [p["tool"] for p in r["proposals"]],
        "calls": [
            {
                **{
                    k: call[k]
                    for k in (
                        "time",
                        "tool",
                        "proposal_id",
                        "attempt",
                        "code",
                        "success",
                        "blocked",
                        "evidence_id",
                        "latency_ms",
                    )
                },
                "params": {k: v for k, v in call["params"].items() if k != "window_ref"},
                "output": {
                    k: v
                    for k, v in call["output_summary"].items()
                    if k
                    in {
                        "points",
                        "fetched_points",
                        "event_id",
                        "read_evidence_id",
                        "topic",
                        "level",
                        "quality",
                    }
                },
            }
            for call in r["calls"]
        ],
        "drafts": [d["valid"] for d in r["drafts"]],
        "windows": [observation(w) for w in turn.windows] if session.current else [],
        "cards": [{"id": c["evidence_id"], **c["data"]} for c in turn.cards]
        if session.current
        else [],
    }


def audit_receipt(view):
    """Limited machine-readable audit. Never export free text, signals or handles."""
    return {
        k: view[k]
        for k in (
            "version",
            "data_source",
            "time",
            "run_id",
            "source",
            "model_version",
            "policy_version",
            "status",
            "processing_ms",
            "actions",
            "calls",
            "drafts",
        )
    }
