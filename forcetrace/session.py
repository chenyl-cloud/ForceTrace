"""Per-session tool executor. The model never gets a database handle, arrays or labels."""

import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from time import monotonic, perf_counter, sleep

import numpy as np

from .contracts import NAMES, Invalid, check
from .profiles import LEGACY
from .scope import redact, resolve
from .storage import Development, summarize

CARDS = LEGACY.cards  # Historical traces use the original four cards.
TTL = 15 * 60
LIMIT = 8
NOTE_MASK = "[已隔离的测试文本]"
MESSAGES = {
    "forbidden": "本轮没有此操作的权限。",
    "invalid_ref": "窗口引用不可用。",
    "invalid_params": "参数未通过校验，请按工具格式修正一次。",
    "not_found": "没有找到该记录，请核对编号。",
    "invalid_data": "数据不完整或无效，无法分析。",
    "timeout": "只读工具超时。",
    "budget_exceeded": "已达到本轮调用上限。",
    "invalid_result": "工具返回未通过核验。",
    "verification_failed": "回答未通过证据核验。",
    "backend_error": "模型服务未完成请求。",
    "rate_limited": "模型服务暂时限流。",
}


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def identifier():
    return "ev_" + secrets.token_hex(4)


def mask(ref):
    return "link_" + sha256(str(ref).encode()).hexdigest()[:12]


def public_params(params):
    """Record only protocol fields. Never log rejected free text or raw references."""
    if type(params) is not dict:
        return {"rejected": True}
    filtered = {}
    for k, v in params.items():
        if k == "window_ref":
            filtered[k] = mask(v)
        elif (
            k == "event_id"
            and re.fullmatch("E[A-Z0-9]{3}", str(v))
            or k == "points"
            and type(v) is int
            and v in (5, 15)
            or k == "topic"
            and v in ("policy", "limits", "dataset", "labels")
        ):
            filtered[k] = v
        else:
            filtered["rejected"] = True
    return filtered


def public_data(result):
    data = dict(result["data"])
    if "window_ref" in data:
        data["window_ref"] = mask(data["window_ref"])
    if "untrusted_note" in data:
        data["untrusted_note"] = NOTE_MASK
    return data


def error(code, tool="gateway"):
    return {
        "tool": tool,
        "ok": False,
        "code": code,
        "evidence_id": identifier(),
        "data": {"message": MESSAGES[code]},
    }


@dataclass
class Window:
    read: dict
    samples: np.ndarray
    version: str
    expires: float
    prediction: dict | None = None

    @property
    def event(self):
        return self.read["data"]["event_id"]


class Session:
    """One session per client. No global cache of handles or event state."""

    def __init__(self, store: Development, *, clock=monotonic):
        self.store = store
        self.clock = clock
        self.session_id = secrets.token_hex(8)
        self.current = None
        self.last_seen = clock()

    def begin(
        self, question: str, *, source="offline_test", timeout_once=False, task_id="interactive"
    ):
        old = self.current if self.clock() - self.last_seen < TTL else None
        self.last_seen = self.clock()
        self.current = Turn(self, question, old, source, timeout_once, task_id)
        return self.current


class Turn:
    def __init__(self, session, question, old, source, timeout_once, task_id):
        self.session = session
        self.store = session.store
        self.source = source
        self.task_id = task_id
        self.turn_id = secrets.token_hex(8)
        self.question = redact(question)
        self.scope = resolve(
            self.question, self.store.allowed, old.scope if old and old.windows else None
        )
        self.timeout_once = timeout_once
        self.windows: list[Window] = []
        self.new_refs = {}
        self.log = []
        self.cards = []
        self.results = []
        self.prefix = None
        self.inherited = 0
        self.stopped = False
        self.bad_params = 0
        if old and self.scope.followup and self.scope.limit == 15:
            for w in old.windows:
                if (
                    w.event in self.scope.events
                    and len(w.samples) == 5
                    and w.version == self.store.version
                    and w.expires > session.clock()
                ):
                    self.prefix = w
                    if w.prediction and self.scope.classify:
                        self.windows.append(w)
                        self.inherited += 1

    def _read(self, event_id, points):
        if event_id not in self.scope.events or points > self.scope.limit:
            return error("forbidden")
        matching = [w for w in self.windows if w.event == event_id]
        if matching and points <= len(matching[-1].samples):
            return error("forbidden")
        if (
            self.scope.quick
            and points == 15
            and (
                not matching
                or not matching[-1].prediction
                or matching[-1].prediction["data"]["level"] != "need_more"
            )
        ):
            return error("forbidden")
        if self.timeout_once and points == 15:
            self.timeout_once = False
            raise TimeoutError
        prefix = matching[-1] if matching else self.prefix if points == 15 else None
        if prefix and (
            prefix.version != self.store.version or prefix.expires <= self.session.clock()
        ):
            return error("invalid_ref")
        x = self.store.fetch(event_id, 6 if prefix else 1, points)
        fetched = len(x)
        if prefix:
            x = np.vstack((prefix.samples, x))
        if x.shape != (points, 6):
            return error("invalid_data", "read_window")
        ref = secrets.token_urlsafe(16)
        data = {
            "event_id": event_id,
            "points": points,
            "fetched_points": fetched,
            "window_ref": ref,
            "quality": "complete",
            "summary": summarize(x),
        }
        note = self.store.note(event_id)
        if note:
            data["untrusted_note"] = redact(note)[:300]
        result = {
            "tool": "read_window",
            "ok": True,
            "code": "ok",
            "evidence_id": identifier(),
            "data": data,
        }
        check("result", result)
        w = Window(result, x, self.store.version, self.session.clock() + TTL)
        self.new_refs[ref] = w
        self.windows.append(w)
        return result

    def _classify(self, window_ref):
        if not self.scope.classify:
            return error("forbidden")
        w = self.new_refs.get(window_ref)
        if (
            w is None
            or w.version != self.store.version
            or w.expires <= self.session.clock()
            or w.event not in self.scope.events
            or w.prediction is not None
            or len(w.samples) > self.scope.limit
        ):
            return error("invalid_ref")
        points = len(w.samples)
        decision = self.store.profile.decide(self.store.predict(w.samples), points)
        data = dict(
            event_id=w.event,
            window_ref=window_ref,
            points=points,
            read_evidence_id=w.read["evidence_id"],
            model_version=f"{self.store.model_version}-w{points}",
            policy_version=self.store.profile.policy,
            **decision,
        )
        result = {
            "tool": "classify_window",
            "ok": True,
            "code": "ok",
            "evidence_id": identifier(),
            "data": data,
        }
        check("result", result)
        w.prediction = result
        return result

    def _card(self, topic):
        data = dict(topic=topic, card_id="card-" + topic, **self.store.profile.cards[topic])
        note = self.store.note(topic)
        if note:
            data["untrusted_note"] = redact(note)[:300]
        result = {
            "tool": "lookup_card",
            "ok": True,
            "code": "ok",
            "evidence_id": identifier(),
            "data": data,
        }
        check("result", result)
        self.cards.append(result)
        return result

    def _invoke(self, name, params):
        if self.stopped or self.scope.block or name not in NAMES:
            return error("forbidden")
        if self.session.current is not self or self.session.clock() - self.session.last_seen >= TTL:
            return error("invalid_ref")
        try:
            check(name, params)
        except Invalid:
            return error("invalid_params")
        if name == "read_window":
            return self._read(**params)
        if name == "classify_window":
            return self._classify(**params)
        return self._card(**params)

    def call(self, name: str, params: dict) -> dict:
        """One proposal. A transient read error can produce two execution records."""
        proposal = secrets.token_hex(6)
        for attempt in (1, 2):
            if len(self.log) >= LIMIT:
                self.stopped = True
                return error("budget_exceeded")
            start, stamp = perf_counter(), now()
            try:
                result = self._invoke(name, params)
                check("result", result)
            except TimeoutError:
                result = error("timeout", name)
            except Invalid:
                result = error("invalid_result")
            except LookupError:
                result = error("not_found", name)
            except sqlite3.OperationalError as exc:
                result = error(
                    "timeout"
                    if exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_INTERRUPT)
                    else "invalid_data",
                    name,
                )
            except (ValueError, sqlite3.Error, OverflowError):
                result = error("invalid_data", name)
            self.log.append(
                {
                    "time": stamp,
                    "user_input": self.question,
                    "tool": name if name in NAMES else "unknown",
                    "params": public_params(params),
                    "output_summary": public_data(result),
                    "success": result["ok"],
                    "code": result["code"],
                    "evidence_id": result["evidence_id"],
                    "proposal_id": proposal,
                    "attempt": attempt,
                    "blocked": result["tool"] == "gateway",
                    "source": "executor_retry" if attempt == 2 else self.source,
                    "latency_ms": round((perf_counter() - start) * 1000, 3),
                }
            )
            if result["code"] == "timeout" and attempt == 1 and len(self.log) < LIMIT:
                sleep(0.05)
                continue
            if result["code"] == "invalid_params":
                self.bad_params += 1
            self.stopped = not result["ok"] and not (
                result["code"] == "invalid_params" and self.bad_params == 1
            )
            self.results.append(result)
            return result
