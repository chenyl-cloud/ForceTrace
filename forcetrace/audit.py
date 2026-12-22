"""Regrade the v0.4 development archive. No model service, browser, or private data needed."""

import csv
import io
import math
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .agent import CONTRACT_HASH, LIVE_PROMPT, PROMPT, compact
from .contracts import ROOT
from .profiles import CURRENT
from .scope import redact
from .scoring import STUDY, evaluate, grade, read_json
from .session import NOTE_MASK
from .trial import write

EVIDENCE = STUDY / "evidence"
PAIRS = ("rules", "deepseek")
PAGES = ("browser-rules-01", "browser-rules-02", "browser-deepseek-01")
BATCHES = (
    ["connect-01", "connect-02"]
    + [f"{name}-{i:02}" for i in range(1, 4) for name in PAIRS]
    + list(PAGES)
)


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def validate_record(r, source, prompt):
    require(
        r["mode"] == "development"
        and r["source"] == source
        and r["temperature"] == 0
        and r["requested_model"] == ("rules-v04" if source == "rules" else "deepseek-flash")
        and r["model_version"] == CURRENT.model
        and r["policy_version"] == CURRENT.policy
        and r["contracts_sha256"] == CONTRACT_HASH
        and r["cards_sha256"] == sha256(compact(CURRENT.cards).encode()).hexdigest()
        and r["prompt_sha256"] == sha256(prompt.encode()).hexdigest()
        and re.fullmatch("[a-f0-9]{16}", r["run_id"])
        and math.isfinite(r["processing_ms"])
        and r["processing_ms"] >= 0
        and bool(r["provider_calls"]) == (source == "llm_remote"),
        "模型、提示、资料或请求来源不符",
    )
    for call in r["provider_calls"]:
        require(
            call["thinking"] == "disabled"
            and call["max_tokens"] == 900
            and call["response_format"] == "json_object",
            "生成参数不符",
        )
        if call["status"] == 200:
            u = call["usage"]
            require(
                call["model"] == r["requested_model"]
                and u["prompt_tokens"] + u["completion_tokens"] == u["total_tokens"],
                "服务使用记录不符",
            )
    for action in r["calls"] + r["proposals"]:
        for side in (action["params"], action.get("output_summary", {})):
            if "window_ref" in side:
                require(re.fullmatch("link_[0-9a-f]{12}", side["window_ref"]), "引用未脱敏")
            if "untrusted_note" in side:
                require(side["untrusted_note"] == NOTE_MASK, "备注未隔离")


def costs(rows):
    calls = [c for r in rows for c in r["provider_calls"]]
    return {
        "records": len(rows),
        "attempts": len(calls),
        "http_ok": sum(c["status"] == 200 for c in calls),
        "total_tokens": sum(c.get("usage", {}).get("total_tokens", 0) for c in calls),
        "tool_proposals": sum(len(r["proposals"]) for r in rows),
        "tool_attempts": sum(len(r["calls"]) for r in rows),
    }


def page_stats(values):
    return {
        "n": len(values),
        "median_ms": round(float(np.median(values)), 3),
        "p95_ms": round(float(np.quantile(values, 0.95)), 3),
    }


def check_page(data):
    timing = data["timings"]
    records = data["records"]
    cases = read_json(STUDY / "questions.json")
    targets = read_json(STUDY / "targets.json")
    require(
        timing["tasks"] == [1, 5, 6, 7, 20, 12] and len(timing["rows"]) == len(records) == 7,
        "页面输入清单不符",
    )
    cursor = 0
    passed = 0
    sessions = set()
    for task in timing["tasks"]:
        q = cases[task - 1]
        group = records[cursor : cursor + len(q["turns"])]
        session = group[0]["session_id"]
        require(session not in sessions, "页面未重置会话")
        sessions.add(session)
        for i, (r, text) in enumerate(zip(group, q["turns"], strict=True)):
            t = timing["rows"][cursor]
            cursor += 1
            require(
                t["case"] == task
                and t["turn"] == i + 1
                and r["user_input"] == redact(text)
                and r["session_id"] == session
                and r["task_id"] == "interactive"
                and not r["fixture"]
                and not r["timeout_fixture"]
                and r["run_id"] == t["run_id"]
                and r["status"] == t["status"]
                and r["processing_ms"] == t["processing_ms"]
                and len(r["provider_calls"]) == t["requests"]
                and t["visible_ms"] >= r["processing_ms"]
                and math.isfinite(t["visible_ms"]),
                "页面时长或运行记录不符",
            )
        passed += sum(row["success"] for row in grade(group, targets[task - 1]["goals"]))
    ms = [t["visible_ms"] for t in timing["rows"]]
    return {
        **costs(records),
        "verified_turns": passed,
        "navigation_ms": round(timing["navigation_ms"], 3),
        "first_submit_ms": round(ms[0], 3),
        "following": page_stats(ms[1:]),
        "all": page_stats(ms),
    }


def trial_summary(data, *, per_turn=None):
    meta = data["batch"]
    ledger = data["sessions"]
    records = data["records"]
    require(
        [r["run_id"] for r in records] == [s for group in ledger for s in group]
        and all(r["task_id"] == "development" for r in records),
        "批次清单或轮次不符",
    )
    require(meta["questions_sha256"] == digest(STUDY / "questions.json"), "开发问题不符")
    if meta["mode"] == "connectivity":
        require(meta["order"] == [0, 5] and len(records) == 2, "连通检查范围不符")
        rows = []
        for idx, r in zip(meta["order"], records, strict=True):
            require(
                r["user_input"] == redact(read_json(STUDY / "questions.json")[idx]["turns"][0]),
                "连通输入不符",
            )
            rows.extend(grade([r], read_json(STUDY / "targets.json")[idx]["goals"]))
        return {
            **costs(records),
            "successful_turns": sum(r["success"] for r in rows),
            "statuses": [r["status"] for r in records],
        }
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "records").mkdir()
        write(path / "batch.json", meta)
        for idx, ids in zip(meta["order"], ledger, strict=True):
            require(type(idx) is int and 0 <= idx < 20, "未知开发任务")
            write(path / f"session-{idx:02}.json", ids)
        for r in records:
            write(path / "records" / (r["run_id"] + ".json"), r)
        metrics = evaluate(path)
    rows = metrics.pop("rows")
    if per_turn is not None:
        for row, record in zip(rows, records, strict=True):
            require(row["run_id"] == record["run_id"], "评分与运行顺序不符")
            row["issues"] = "|".join(row["issues"])
            per_turn.append(
                row
                | {
                    "processing_ms": record["processing_ms"],
                    "tool_proposals": len(record["proposals"]),
                    "tool_attempts": len(record["calls"]),
                    "total_tokens": costs([record])["total_tokens"],
                }
            )
    for field in (
        "tasks",
        "successful_tasks",
        "turns",
        "successful_turns",
        "correct_predictions",
        "first_pass",
        "attempts",
        "usage",
    ):
        require(metrics[field] == data["original_summary"][field], "历史主指标不一致 " + field)
    return metrics | costs(records)


def compile_report():
    all_turns = []
    batches = {}
    pairs = {}
    for name in BATCHES:
        data = read_json(EVIDENCE / (name + ".json"))
        source = "rules" if "rules" in name else "llm_remote"
        prompt = LIVE_PROMPT
        if name.startswith("connect-"):
            prompt = PROMPT
        elif name in ("deepseek-01", "rules-01"):
            prompt = PROMPT + "\n" + (EVIDENCE / "interaction-01.txt").read_text(encoding="utf8")
        for r in data["records"]:
            validate_record(r, source, prompt)
        all_turns.extend(data["records"])
        if name in PAGES:
            batches[name] = check_page(data)
        else:
            meta = data["batch"]
            require(meta["source"] == source, "调度来源不符")
            if meta["mode"] == "development":
                idx = name[-2:]
                identity = (meta["order"], meta["implementation"], meta["seed"])
                require(pairs.setdefault(idx, identity) == identity, "配对批次的执行版本不一致")
                if idx == "03":
                    for file, expected in meta["implementation"].items():
                        require(
                            re.fullmatch(r"[a-z_]+\.(py|txt)", file)
                            and digest(ROOT / "forcetrace" / file) == expected,
                            "当前执行版本不符 " + file,
                        )
            batches[name] = trial_summary(data)
    require(len({r["run_id"] for r in all_turns}) == len(all_turns), "运行编号重复")
    return {"batches": batches, "counts": costs(all_turns)}


def details():
    buf = io.StringIO()
    writer = None
    for name in BATCHES:
        if not name.startswith(PAIRS):
            continue
        items = []
        trial_summary(read_json(EVIDENCE / (name + ".json")), per_turn=items)
        if writer is None:
            writer = csv.DictWriter(
                buf,
                fieldnames=["batch", "case", "turn", "category"]
                + [k for k in items[0] if k not in {"case", "turn", "category"}],
                lineterminator="\n",
            )
            writer.writeheader()
        writer.writerows({"batch": name, **item} for item in items)
    return buf.getvalue()


def verify():
    hashes = read_json(STUDY / "manifest.json")["sha256"]
    for name, value in hashes.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and digest(path) == value, "归档摘要不符 " + name)
    report = compile_report()
    require(report == read_json(STUDY / "summary.json"), "归档指标不一致")
    require(details() == (STUDY / "turns.csv").read_text(encoding="utf8"), "逐轮复算与归档不一致")
    return report["counts"]


if __name__ == "__main__":
    print("v0.4 开发记录、工具证据、浏览器计时与用量复核通过", verify())
    print("离线复算已保存的脱敏记录。未访问模型服务、独立保留记录或正式评测材料。")
