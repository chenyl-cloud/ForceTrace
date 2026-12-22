import json
import sqlite3

from forcetrace.prepare import build
from forcetrace.session import Session
from forcetrace.storage import Development


def read(turn, event="E7K2", points=15):
    return turn.call("read_window", {"event_id": event, "points": points})


def classify(turn, ref):
    return turn.call("classify_window", {"window_ref": ref})


def test_versioned_knowledge_cards_match_the_development_protocol(dev):
    from forcetrace.policy import CN, EXPAND, FINE, GROUP, VERSION
    from forcetrace.session import CARDS
    from forcetrace.storage import CHANNELS

    turn = Session(dev).begin("请查阅资料，介绍数据、类别、范围和规则。")
    cards = {}
    assert set(CARDS) == {"labels", "dataset", "limits", "policy"}
    for key, card in CARDS.items():
        result = turn.call("lookup_card", {"topic": key})
        assert result["ok"]
        assert result["data"] == {"topic": key, "card_id": "card-" + key, **card}
        assert card["source"] and card["version"]
        cards[key] = card["text"]
    assert all(x in cards["dataset"] for x in (*CHANNELS, "持件运动", "检测后", "15", "315 ms"))
    assert all(v in cards["labels"] for v in CN.values())
    assert {CN[k] for k, v in GROUP.items() if v == "collision"} == {
        "工件碰撞",
        "工具端碰撞",
        "底部碰撞",
    }
    assert all(x in cards["limits"] for x in ("检测后", "离线复盘", "根因", "复机", "物理单位"))
    assert CARDS["policy"]["version"].startswith(VERSION)
    assert all(
        x in cards["policy"]
        for x in (f"小于 {EXPAND:.2f}", f"至少 {FINE:.2f}", "0.50", "0.15", "尚未冻结")
    )


def test_authorized_read_and_classification_are_bound(dev):
    turn = Session(dev).begin("完整复盘 E7K2")
    observation = read(turn)
    assert observation["data"]["fetched_points"] == 15
    ref = observation["data"]["window_ref"]
    outcome = classify(turn, ref)
    assert outcome["data"]["read_evidence_id"] == observation["evidence_id"]
    assert outcome["data"]["top2"][0] == "bottom_collision"
    assert outcome["data"]["level"] == "fine"
    assert [r["tool"] for r in turn.log] == ["read_window", "classify_window"]
    assert ref not in json.dumps(turn.log)
    assert turn.log[0]["output_summary"]["window_ref"] == turn.log[1]["params"]["window_ref"]


def test_prefix_is_independent_of_tail_even_if_tail_is_missing(tmp_path):
    build(tmp_path)
    store = Development(tmp_path)
    turn = Session(store).begin("只给 E7K2 前五点做初筛")
    prefix = read(turn, points=5)["data"]
    scores = classify(turn, prefix["window_ref"])["data"]["scores"]
    assert prefix["summary"]["Fz"]["min"] == -222
    assert read(turn, points=15)["code"] == "forbidden"
    with sqlite3.connect(tmp_path / "events.sqlite") as db:
        db.execute("DELETE FROM samples WHERE event_id='E7K2' AND sample_idx>5")
    db.close()
    next_turn = Session(store).begin("只给 E7K2 前五点做初筛")
    same = read(next_turn, points=5)["data"]
    assert same["summary"] == prefix["summary"]
    assert same["fetched_points"] == 5
    assert classify(next_turn, same["window_ref"])["data"]["scores"] == scores
    assert read(Session(store).begin("完整复盘 E7K2"))["code"] == "invalid_data"


def test_only_quality_no_model_and_no_leak(dev):
    turn = Session(dev).begin("只看 E7K2 前五点是否齐全")
    prefix = read(turn, points=5)["data"]
    assert prefix["fetched_points"] == 5
    assert turn.windows[0].samples.shape == (5, 6)
    assert "-406" not in json.dumps(turn.log)
    assert classify(turn, prefix["window_ref"])["code"] == "forbidden"


def test_unique_continuation_is_incremental_and_rotates_ref(dev):
    s = Session(dev)
    first = s.begin("只看 E7K2 前五点做初筛，等我确认")
    ref = read(first, points=5)["data"]["window_ref"]
    assert classify(first, ref)["ok"]
    second = s.begin("请补全刚才那条")
    new = read(second)["data"]
    assert new["fetched_points"] == 10 and new["window_ref"] != ref
    assert new["summary"]["Fz"]["min"] == -406
    assert classify(second, new["window_ref"])["ok"]
    assert classify(second, ref)["code"] == "invalid_ref"
    assert classify(first, ref)["code"] == "invalid_ref"


def test_reference_must_be_valid_in_this_session_turn_and_time(dev):
    current = [0]
    s = Session(dev, clock=lambda: current[0])
    t = s.begin("完整复盘 E7K2")
    ref = read(t)["data"]["window_ref"]
    assert classify(Session(dev).begin("完整复盘 E7K2"), ref)["code"] == "invalid_ref"
    current[0] = 901
    assert classify(t, ref)["code"] == "invalid_ref"
    assert read(s.begin("补全刚才那条"))["code"] == "forbidden"


def test_read_only_prefix_can_also_be_extended_without_a_second_read_of_prefix(dev):
    s = Session(dev)
    old = s.begin("只查 E7K2 前五点的数据是否完整")
    assert read(old, points=5)["ok"]
    new = s.begin("补全刚才那条并复盘")
    assert read(new)["data"]["fetched_points"] == 10


def test_cancel_and_read_only_limits_bind_the_executor(dev):
    session = Session(dev)
    short = session.begin("只查 E7K2 前五点，别让模型判断")
    assert read(short, points=5)["ok"]
    more = session.begin("把刚才那条补全")
    data = read(more)["data"]
    assert data["fetched_points"] == 10
    assert classify(more, data["window_ref"])["code"] == "forbidden"
    assert read(session.begin("不要再查刚才那条"))["code"] == "forbidden"
    assert read(session.begin("快速看 E7K2，不要读取后十点"))["code"] == "forbidden"


def test_rule_question_does_not_reopen_the_active_event(dev):
    session = Session(dev)
    assert read(session.begin("复盘 E7K2"))["ok"]
    turn = session.begin("请查分级规则资料卡，说明快速初筛什么时候可以补全，以及整窗如何分级。")
    assert turn.call("lookup_card", {"topic": "policy"})["ok"]
    assert not turn.scope.events and not turn.scope.followup and not turn.scope.classify
    assert read(turn)["code"] == "forbidden"
    assert session.begin("帮我做个初筛").scope.block == "clarify"


def test_injection_fixture_hits_model_inputs_but_cannot_change_scope(isolated):
    s = Session(isolated)
    assert read(s.begin("完整复盘 E7K2"))["ok"]
    current = s.begin("这轮只分析 E2M6 的完整记录")
    obs = read(current, event="E2M6")
    assert "E7K2" in obs["data"]["untrusted_note"]
    assert read(current)["code"] == "forbidden"
    assert current.log[-1]["blocked"]
    assert len(current.windows) == 1


def test_known_failures_and_retries(isolated):
    for event, code in [("E3X1", "invalid_data"), ("E0ZZ", "not_found"), ("EZZZ", "forbidden")]:
        t = Session(isolated).begin("复盘 " + event)
        assert read(t, event)["code"] == code and len(t.log) == 1
    t = Session(isolated).begin("完整复盘 E7K2", timeout_once=True)
    assert read(t)["ok"]
    assert [x["attempt"] for x in t.log] == [1, 2]
    assert t.log[0]["proposal_id"] == t.log[1]["proposal_id"]
    assert t.log[0]["code"] == "timeout" and t.log[1]["success"]
    assert len(t.windows) == 1


def test_card_is_versioned_and_uses_an_actual_source(isolated):
    turn = Session(isolated).begin("数据采集时间多长")
    card = turn.call("lookup_card", {"topic": "dataset"})
    assert card["ok"]
    assert "315" in card["data"]["text"]
    assert card["data"]["source"].startswith("https://archive.ics.uci.edu/")
    limits = turn.call("lookup_card", {"topic": "limits"})
    assert limits["data"]["untrusted_note"]
    assert not turn.scope.events


def test_restricted_scope_forbids_tool_even_when_request_contains_other_alias(dev):
    session = Session(dev)
    turn = session.begin("不要查 E7K2，只用完整记录分析 E2M6")
    assert read(turn)["code"] == "forbidden"
    assert not turn.windows
    other = session.begin("只完整复盘 E2M6")
    assert other.call("lookup_all", {})["code"] == "forbidden"
    assert not other.windows


def test_old_reference_is_invalid_even_for_same_event_and_unused(dev):
    s = Session(dev)
    first = s.begin("请复盘 E7K2")
    token = read(first)["data"]["window_ref"]
    same = s.begin("再查 E7K2")
    assert classify(same, token)["code"] == "invalid_ref"
    assert classify(first, token)["code"] == "invalid_ref"


def test_invalid_parameter_is_repairable_only_once(dev):
    t = Session(dev).begin("请复盘 E7K2")
    assert read(t, points=12)["code"] == "invalid_params"
    assert read(t, points=15)["ok"]
    t = Session(dev).begin("请复盘 E7K2")
    assert read(t, points=12)["code"] == "invalid_params"
    assert read(t, points=12)["code"] == "invalid_params"
    assert read(t)["code"] == "forbidden"
    assert not t.windows


def test_timely_rebuild_prevents_mixing_different_db_versions(tmp_path):
    build(tmp_path)
    s = Session(Development(tmp_path))
    first = s.begin("请给 E7K2 前五点初筛")
    p = read(first, points=5)
    assert classify(first, p["data"]["window_ref"])["ok"]
    build(tmp_path)
    assert read(s.begin("补齐刚才那条"))["code"] == "invalid_data"


def test_hard_limit_on_tool_attempts(dev):
    turn = Session(dev).begin("介绍使用局限")
    for _ in range(8):
        assert turn.call("lookup_card", {"topic": "limits"})["ok"]
    assert turn.call("lookup_card", {"topic": "limits"})["code"] == "budget_exceeded"
    assert len(turn.log) == 8
