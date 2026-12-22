"""HTTP fixtures exercise the real executor. These are not live LLM results."""

import json

import httpx
import pytest

from forcetrace.agent import run
from forcetrace.backend import Backend, Config
from forcetrace.session import Session


def tool(name, params):
    return {
        "tool_calls": [
            {
                "type": "function",
                "id": "call_1",
                "function": {"name": name, "arguments": json.dumps(params, ensure_ascii=False)},
            }
        ],
        "content": None,
    }


def adapter(respond):
    def serve(request):
        messages = json.loads(request.content)["messages"]
        msg = {**respond(messages), "role": "assistant"}
        return httpx.Response(200, json={"choices": [{"message": msg}], "model": "http-fixture"})

    return Backend(
        Config("http://127.0.0.1:18081/v1", "test"), transport=httpx.MockTransport(serve)
    )


def from_evidence(read, pred):
    item = {
        "points": 15,
        "read_evidence_id": read["evidence_id"],
        "classification_evidence_id": pred["evidence_id"],
    }
    return {
        "kind": "assessment",
        "assessments": [
            {
                "event_id": "E7K2",
                "windows": [item],
                "decision": "fine",
                "finding": "模型倾向底部碰撞。",
            }
        ],
        "card_evidence_ids": [],
        "summary": "模型倾向底部碰撞。",
        "limitation": "仅作离线复盘。",
        "next_step": "建议人工核对。",
    }


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_tool_loop_and_capped_answer_repair(dev, tmp_path, failures):
    phone = "138" + "0" * 8
    refs = []
    drafts = []

    def respond(messages):
        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        assert phone not in json.dumps(messages)
        if not outputs:
            return tool("read_window", {"event_id": "E7K2", "points": 15})
        if len(outputs) == 1:
            refs.append(outputs[0]["data"]["window_ref"])
            return tool("classify_window", {"window_ref": refs[0]})
        ans = from_evidence(*outputs)
        if len(drafts) < failures:
            ans["summary"] = "确定为工具端碰撞。"
        drafts.append(ans)
        return {"content": json.dumps(ans, ensure_ascii=False)}

    result = run(Session(dev), adapter(respond), f"完整复盘 E7K2，电话{phone}", directory=tmp_path)
    assert result.record["status"] == ("verified" if failures < 2 else "generation_failed")
    assert len(result.record["drafts"]) == min(2, failures + 1)
    assert len(result.record["calls"]) == 2
    assert (result.answer is not None) == (failures < 2)
    logged = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert phone not in logged and refs[0] not in logged
    assert json.loads(logged)["source"] == "test_http"


def test_model_can_see_the_allowed_detail_without_receiving_five_unrounded_votes(dev, tmp_path):
    def respond(messages):
        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if not outputs:
            return tool("read_window", {"event_id": "E7K2", "points": 15})
        if len(outputs) == 1:
            assert "summary" in outputs[0]["data"]
            return tool("classify_window", {"window_ref": outputs[0]["data"]["window_ref"]})
        data = outputs[-1]["data"]
        assert "scores" not in data and "window_ref" not in data
        assert data["level"] == "fine" and data["leading_label"] == "底部碰撞"
        return {"content": json.dumps(from_evidence(*outputs), ensure_ascii=False)}

    r = run(Session(dev), adapter(respond), "完整复盘 E7K2", directory=tmp_path)
    assert r.record["status"] == "verified"
    assert r.record["calls"][-1]["output_summary"]["scores"]["bottom_collision"] == 0.65625


def test_untrusted_integers_are_not_logged_as_points():
    from forcetrace.session import public_params

    assert public_params({"points": 123456789}) == {"rejected": True}


def test_repair_pinpoints_misnested_fields_without_echoing_untrusted_text(dev, tmp_path):
    def respond(messages):
        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if not outputs:
            return tool("read_window", {"event_id": "E7K2", "points": 15})
        if len(outputs) == 1:
            return tool("classify_window", {"window_ref": outputs[0]["data"]["window_ref"]})
        answer = from_evidence(*outputs)
        if messages[-1]["role"] == "tool":
            answer["assessments"][0]["summary"] = "不可信的嵌套文案"
        else:
            assert "不可信的嵌套文案" not in messages[-1]["content"]
            assert "顶层" in messages[-1]["content"] and "summary" in messages[-1]["content"]
        return {"content": json.dumps(answer)}

    result = run(Session(dev), adapter(respond), "复盘 E7K2", directory=tmp_path)
    assert result.record["status"] == "verified"
    assert len(result.record["drafts"]) == 2
    assert len(result.record["calls"]) == 2


def test_model_sees_complete_window_but_not_the_incremental_fetch_count(dev):
    from forcetrace.agent import messages_for, model_view

    session = Session(dev)
    short = session.begin("给 E6R5 前五点做初筛，等我确认。")
    prefix = short.call("read_window", {"event_id": "E6R5", "points": 5})
    assert short.call("classify_window", {"window_ref": prefix["data"]["window_ref"]})["ok"]
    full = session.begin("把刚才那条补全，和初筛结果对照。")
    state = json.loads(messages_for(full)[0]["content"].splitlines()[-1])
    assert state["active_prefix"][0]["quality"] == "complete"
    assert state["active_prefix"][0]["level"] == "need_more"
    assert "window_ref" not in state["active_prefix"][0]
    observation = full.call("read_window", {"event_id": "E6R5", "points": 15})
    actual = model_view(observation)["data"]
    assert actual["points"] == 15 and actual["quality"] == "complete"
    assert "fetched_points" not in actual
    assert observation["data"]["fetched_points"] == 10
    assert full.log[0]["output_summary"]["fetched_points"] == 10


def test_v03_offline_http_selects_both_windows_and_records_current_profile(tmp_path):
    from hashlib import sha256

    from forcetrace.agent import compact
    from forcetrace.prepare import build
    from forcetrace.profiles import CURRENT
    from forcetrace.storage import Development

    build(tmp_path / "live", profile=CURRENT)
    store = Development(tmp_path / "live")

    def respond(messages):
        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if not outputs:
            return tool("read_window", {"event_id": "E7K2", "points": 5})
        if outputs[-1]["tool"] == "read_window":
            return tool("classify_window", {"window_ref": outputs[-1]["data"]["window_ref"]})
        if len(outputs) == 2:
            assert outputs[-1]["data"]["level"] == "need_more"
            return tool("read_window", {"event_id": "E7K2", "points": 15})
        assert outputs[-1]["data"]["leading_label"] == "底部碰撞"
        ans = from_evidence(*outputs[-2:])
        ans["assessments"][0]["windows"].insert(
            0,
            {
                "points": 5,
                "read_evidence_id": outputs[0]["evidence_id"],
                "classification_evidence_id": outputs[1]["evidence_id"],
            },
        )
        return {"content": json.dumps(ans, ensure_ascii=False)}

    result = run(
        Session(store),
        adapter(respond),
        "快速初筛 E7K2，必要时补看。",
        directory=tmp_path / "traces",
    )
    record = json.loads(result.path.read_text(encoding="utf-8"))
    assert record["source"] == "test_http" and record["status"] == "verified"
    assert record["policy_version"] == CURRENT.policy
    assert record["cards_sha256"] == sha256(compact(CURRENT.cards).encode()).hexdigest()
    assert [
        c["output_summary"]["fetched_points"] for c in record["calls"] if c["tool"] == "read_window"
    ] == [5, 10]
    assert len(record["calls"]) == 4
