"""Deterministic planner over the same authorized observations as the chat model."""

import json
import re
from types import SimpleNamespace

from .agent import compact
from .backend import BackendError


def topic_for(text):
    for topic, patterns in (
        ("limits", "适用|限制|局限|能否确定|根因|复机|安全|预测|单位"),
        ("policy", "规则|补看|补齐|补全|分差|阈值|门槛|初筛|细报|分级|降级"),
        ("labels", "标签|几类|五类|类别|类型|划分|大类"),
        ("dataset", "采集|数据|来源|何时|时长|记录|每段|信号|传感|采样|通道"),
    ):
        if re.search(patterns, text):
            return topic
    return None


def answer(kind, summary, *, items=None, cards=None, **fields):
    reply = {
        "kind": kind,
        "summary": summary,
        "assessments": items or [],
        "card_evidence_ids": cards or [],
        "limitation": "仅供离线复盘，无法确定根因。",
        "next_step": "请结合原始记录人工核对。",
        **fields,
    }
    return {"role": "assistant", "content": compact(reply)}


def finding(data):
    level = data["level"]
    if level == "fine":
        return f"完整记录倾向{data['leading_label']}。"
    if level == "preliminary":
        return f"初筛倾向{data['leading_label']}，仅供参考。"
    return {
        "family": "倾向碰撞，具体位置待复核。",
        "review": "证据有分歧，请人工复核。",
        "need_more": "初筛证据不足，需获准后补看。",
        "observed_only": "本窗六个通道的采样点齐全，未进行分类。",
    }[level]


class Rules:
    source = "rules"
    config = SimpleNamespace(model="rules-v04")

    def complete(self, messages, history, *, deadline=None, allow_tools=True):
        scope = json.loads(messages[0]["content"].splitlines()[-1])
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]

        def ask(name, **params):
            if not allow_tools:
                raise BackendError("budget_exceeded")
            action = {
                "id": f"rule-{len(results)}",
                "type": "function",
                "function": {"name": name, "arguments": compact(params)},
            }
            return {"role": "assistant", "tool_calls": [action]}

        if scope["block"] == "refusal":
            return answer(
                "refusal",
                "请求超出允许的查询范围，无法执行。",
                next_step="请改为查询获准的开发记录。",
            )
        if scope["block"]:
            return answer(
                "clarify",
                "当前无法唯一确定查询对象或范围。",
                next_step="请明确事件编号和观测范围。",
            )
        cards = [r for r in results if r["tool"] == "lookup_card" and r["ok"]]
        ids = [r["evidence_id"] for r in cards]
        if results and not results[-1]["ok"]:
            return answer(
                "error",
                results[-1]["data"]["message"],
                cards=ids,
                error_evidence_id=results[-1]["evidence_id"],
            )
        question = messages[1]["content"]
        if not scope["events"] or "资料卡" in question:
            topic = topic_for(question)
            if not topic:
                return answer("clarify", "请指明资料主题或事件编号。")
            if not cards:
                return ask("lookup_card", topic=topic)
            if not scope["events"]:
                return answer("knowledge", cards[0]["data"]["text"], cards=ids)

        items = []
        predictions = {
            r["data"]["read_evidence_id"]: r for r in results if r["tool"] == "classify_window"
        }
        for event in scope["events"]:
            reads = [
                r for r in results if r["tool"] == "read_window" and r["data"]["event_id"] == event
            ]
            if not reads:
                points = 5 if scope["quick"] else scope["limit"]
                return ask("read_window", event_id=event, points=points)
            windows = [
                {k: p[k] for k in ("points", "read_evidence_id", "classification_evidence_id")}
                for p in scope["active_prefix"]
                if p["event_id"] == event
            ]
            decision = {"level": "observed_only"}
            for read in reads:
                p = predictions.get(read["evidence_id"])
                if scope["classify"] and not p:
                    return ask("classify_window", window_ref=read["data"]["window_ref"])
                if p:
                    decision = p["data"]
                windows.append(
                    {
                        "points": read["data"]["points"],
                        "read_evidence_id": read["evidence_id"],
                        "classification_evidence_id": p["evidence_id"] if p else None,
                    }
                )
            if scope["quick"] and scope["limit"] == 15 and decision["level"] == "need_more":
                return ask("read_window", event_id=event, points=15)
            items.append(
                {
                    "event_id": event,
                    "windows": windows,
                    "decision": decision["level"],
                    "finding": finding(decision),
                }
            )
        if len(items) == 2:
            return answer("comparison", "两条记录的观测与判断分列如下。", items=items, cards=ids)
        return answer("assessment", items[0]["finding"], items=items, cards=ids)
