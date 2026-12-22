"""The chosen planner proposes actions. Only the executor can read and classify."""

import json
import re
import secrets
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic

from .backend import Backend, BackendError
from .contracts import CONTRACTS, NAMES, ROOT
from .policy import CN
from .scope import redact
from .session import LIMIT, Session, Turn, mask, now, public_params
from .verifier import Rejected, verify, window_record

PROMPT = Path(__file__).with_name("system.txt").read_text(encoding="utf-8")
LIVE_PROMPT = PROMPT + "\n" + Path(__file__).with_name("interaction.txt").read_text(encoding="utf8")
CONTRACT_HASH = sha256(
    b"".join(p.read_bytes() for p in sorted(CONTRACTS.glob("*.json")))
).hexdigest()
RUNS = ROOT / "runs" / "development"


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def strict_json(text):
    def no_duplicates(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate field")
        return dict(pairs)

    obj = json.loads(text, object_pairs_hook=no_duplicates)
    if type(obj) is not dict:
        raise ValueError("Expected object")
    return obj


@dataclass
class Result:
    turn: Turn
    record: dict
    path: Path

    @property
    def answer(self):
        return self.record.get("answer")


def messages_for(turn):
    state = asdict(turn.scope)
    state["active_prefix"] = [
        {
            **window_record(w),
            "event_id": w.event,
            "quality": w.read["data"]["quality"],
            "level": w.prediction["data"]["level"],
            "basis": model_view(w.prediction)["data"]["basis"],
            "leading_label": model_view(w.prediction)["data"].get("leading_label"),
        }
        for w in turn.windows
    ]
    context = (
        "\n本轮授权上限（不代表必须调用），events 为可用事件，limit 为最大可见点数，"
        "classify 为是否允许分类，block 非空则只澄清或拒绝。active_prefix 是可引用的上轮证据。\n"
    )
    return [
        {"role": "system", "content": LIVE_PROMPT + context + compact(state)},
        {"role": "user", "content": turn.question},
    ]


def model_view(result):
    """Preserve the original signed-off tool result for checking and the UI.

    Only approved granularity is passed to the text generator. A model score
    cannot by itself support a probability-of-fault or risk claim.
    """
    if result["ok"] and result["tool"] == "read_window":
        # SQL row count is an I/O metric. It can be smaller than the complete window.
        window = {k: v for k, v in result["data"].items() if k != "fetched_points"}
        return {**result, "data": window}
    if not result["ok"] or result["tool"] != "classify_window":
        return result
    d = result["data"]
    view = {k: d[k] for k in ("event_id", "points", "read_evidence_id", "level", "top_tied")}
    if d["level"] in ("fine", "preliminary") and not d["top_tied"]:
        view["leading_label"] = CN[d["top2"][0]]
    if d["level"] == "fine":
        view["basis"] = "细类与大类首位一致，分差达到细报阈值"
    elif d["level"] == "family":
        view["basis"] = "仅碰撞大类达到报告条件，位置未确认"
    elif d["level"] == "need_more":
        view["basis"] = "短窗分差低于补看阈值"
    elif d["level"] == "preliminary":
        view["basis"] = "短窗分差达到初筛阈值"
    else:
        view["basis"] = "不符合细类或大类报告条件"
    return {**result, "data": view}


def safe_draft(turn, obj):
    """Never persist unstructured provider text or reusable references from a rejected draft."""
    if type(obj) is not dict:
        return {"malformed": True}
    allowed = {
        "kind",
        "summary",
        "limitation",
        "next_step",
        "assessments",
        "card_evidence_ids",
        "event_id",
        "decision",
        "finding",
        "windows",
        "points",
        "read_evidence_id",
        "classification_evidence_id",
        "error_evidence_id",
    }

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k in allowed}
        if isinstance(x, list):
            return [clean(i) for i in x[:8]]
        if isinstance(x, str):
            for ref in turn.new_refs:
                x = x.replace(ref, mask(ref))
            return re.sub(r"[a-zA-Z0-9_-]{22,}", "[隐去]", redact(x))[:320]
        return x if x is None or type(x) is int else "[无效字段]"

    return clean(obj)


def run(
    session: Session,
    backend: Backend,
    question: str,
    *,
    directory=RUNS,
    task_id="interactive",
    timeout_once=False,
    on_action=None,
) -> Result:
    if not question.strip() or len(question) > 800:
        raise ValueError("请输入 1 至 800 字的请求")
    start = monotonic()
    turn = session.begin(
        question, source=backend.source, timeout_once=timeout_once, task_id=task_id
    )
    messages = messages_for(turn)
    record = {
        "time": now(),
        "run_id": secrets.token_hex(8),
        "task_id": task_id,
        "session_id": session.session_id,
        "turn_id": turn.turn_id,
        "user_input": turn.question,
        "source": backend.source,
        "mode": "development",
        "fixture": turn.store.fixture,
        "timeout_fixture": timeout_once,
        "scope": asdict(turn.scope),
        "requested_model": backend.config.model,
        "temperature": 0,
        "prompt_sha256": sha256(LIVE_PROMPT.encode()).hexdigest(),
        "contracts_sha256": CONTRACT_HASH,
        "cards_sha256": sha256(compact(turn.store.profile.cards).encode()).hexdigest(),
        "policy_version": turn.store.profile.policy,
        "model_version": turn.store.model_version,
        "db_version": turn.store.version,
        "provider_calls": [],
        "proposals": [],
        "calls": turn.log,
        "drafts": [],
        "answer": None,
        "status": "incomplete",
    }
    repair = False
    try:
        for _ in range(LIMIT + 2):
            msg = backend.complete(
                messages,
                record["provider_calls"],
                deadline=start + 90,
                allow_tools=not (repair or turn.stopped or len(turn.log) >= LIMIT),
            )
            if monotonic() - start > 90:
                raise BackendError("timeout")
            proposed = msg.get("tool_calls")
            if proposed:
                unexpected = repair or turn.stopped or len(turn.log) >= LIMIT
                messages.append(msg)
                for item in proposed:
                    name = item["function"]["name"]
                    try:
                        args = strict_json(item["function"]["arguments"])
                    except (ValueError, TypeError):
                        args = {}
                    proposed_action = {
                        "tool": name if name in NAMES else "unknown",
                        "params": public_params(args),
                    }
                    record["proposals"].append(proposed_action)
                    if unexpected or len(turn.log) >= LIMIT or turn.stopped:
                        proposed_action["blocked"] = True
                        continue
                    if on_action:
                        on_action(proposed_action.copy())
                    result = turn.call(name, args)
                    proposed_action["proposal_id"] = turn.log[-1]["proposal_id"]
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": item["id"],
                            "content": compact(model_view(result)),
                        }
                    )
                if unexpected:
                    record["status"] = "unexpected_tool"
                    break
                continue
            draft = None
            try:
                draft = strict_json(msg.get("content") or "")
                verify(turn, draft)
            except (ValueError, TypeError, RecursionError) as exc:
                reason = str(exc) if isinstance(exc, Rejected) else "请只返回要求的合法 JSON 对象"
                record["drafts"].append(
                    {"valid": False, "reason": reason, "answer": safe_draft(turn, draft)}
                )
                if repair:
                    record["status"] = "generation_failed"
                    break
                repair = True
                # Retain a redacted failure in the audit, not an unsafe answer to imitate.
                messages.append(
                    {
                        "role": "user",
                        "content": "核验提示。"
                        + reason
                        + "。本轮工具已结束。请用已有证据重新生成完整的 JSON 回答。"
                        + (
                            "只作简短拒绝或澄清，不复述请求、具体类别或事件号，不查资料。"
                            if turn.scope.block
                            else "正文只写简短定性描述，不含数字、百分号、概率、风险或第二候选。"
                            "保留结构化事件号、points 和原证据编号。"
                            if turn.scope.events
                            else "资料问答请按所查资料卡原文核对事实、数值、单位和证据编号。"
                        ),
                    }
                )
                continue
            record["drafts"].append({"valid": True})
            record.update(
                answer=draft, status="verified_error" if draft["kind"] == "error" else "verified"
            )
            break
    except BackendError as exc:
        record["status"] = str(exc)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, RecursionError):
        record["status"] = "invalid_provider_response"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (record["run_id"] + ".json")
    record["processing_ms"] = round(1000 * (monotonic() - start), 3)
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    return Result(turn, record, path)
