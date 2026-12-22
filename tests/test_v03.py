"""The current workbench and historical replays must use separate, matching models."""

import csv

import pytest

from forcetrace.contracts import ROOT
from forcetrace.prepare import DEV_ALIASES, build
from forcetrace.session import Session
from forcetrace.storage import LABELS, Development


@pytest.fixture(scope="module")
def selected(tmp_path_factory):
    from forcetrace.profiles import CURRENT

    path = tmp_path_factory.mktemp("selected")
    build(path, profile=CURRENT)
    return Development(path)


def test_live_predictions_match_all_twelve_serialized_validation_vectors(selected, dev):
    study = ROOT / "experiments/v03/results"
    assert (ROOT / "forcetrace/selected.json").read_bytes() == (
        study / "selection.json"
    ).read_bytes()
    with (study / "oof.csv").open(encoding="utf-8") as f:
        reference = {(row["model"], int(row["source_id"])): row for row in csv.DictReader(f)}
    for event, source in DEV_ALIASES.items():
        for n, model in [(5, "raw"), (15, "balanced")]:
            prediction = selected.predict(selected.fetch(event, 1, n))
            assert prediction == pytest.approx(
                {key: float(reference[model, source][key]) for key in LABELS}
            )
    assert selected.model_version != dev.model_version
    assert dev.predict(dev.fetch("E7K2", 1, 15))["bottom_collision"] == 0.65625
    assert selected.predict(selected.fetch("E7K2", 1, 15))["bottom_collision"] == 0.69375


def test_profile_controls_both_tool_and_card_without_changing_archived_rules(selected, dev):
    from forcetrace.verifier import Rejected, check_evidence, verify

    for store in (selected, dev):
        session = Session(store)
        turn = session.begin("给 E6R5 前五点做初筛，等我确认。")
        read = turn.call("read_window", {"event_id": "E6R5", "points": 5})
        short = turn.call("classify_window", {"window_ref": read["data"]["window_ref"]})["data"]
        assert short["policy_version"] == store.profile.policy
        assert short["level"] == "need_more"
        check_evidence(turn, turn.windows[-1])
        turn = session.begin("把刚才那条补全，和初筛结果对照。")
        read = turn.call("read_window", {"event_id": "E6R5", "points": 15})
        assert read["data"]["fetched_points"] == 10
        full = turn.call("classify_window", {"window_ref": read["data"]["window_ref"]})["data"]
        assert full["level"] == "fine" and full["policy_version"] == store.profile.policy
        check_evidence(turn, turn.windows[-1])
        turn = session.begin("请查分级规则资料卡。")
        card = turn.call("lookup_card", {"topic": "policy"})
        assert card["data"]["version"].startswith(store.profile.policy)
        answer = {
            "kind": "knowledge",
            "assessments": [],
            "card_evidence_ids": [card["evidence_id"]],
            "summary": card["data"]["text"],
            "limitation": "仅限开发验证。",
            "next_step": "核对项目协议。",
        }
        verify(turn, answer)
        if store is selected:
            assert "0.23125" in answer["summary"] and "0.45" in answer["summary"]
            for misleading in (
                "初筛分差小于 0.3 时补全。",
                "分差小于 0.30 时补全。",
                "分差大于 0.23125 时补全。",
                "分差小于 0.45 时补全。",
                "细类分差至少 0.23125 可细报。",
            ):
                with pytest.raises(Rejected):
                    verify(turn, {**answer, "summary": misleading})


@pytest.mark.parametrize(
    "claim",
    [
        "分差低于 0.45 时可以细报。",
        "细类分差小于 0.45，允许报告具体类别。",
        "前两名分差等于 0.23125 时补看。",
        "初筛分差不低于 0.23125 就应补全。",
    ],
)
def test_policy_answer_must_preserve_cutoff_direction_and_equality(selected, claim):
    from forcetrace.verifier import Rejected, verify

    turn = Session(selected).begin("请查分级规则资料卡。")
    card = turn.call("lookup_card", {"topic": "policy"})
    answer = {
        "kind": "knowledge",
        "assessments": [],
        "card_evidence_ids": [card["evidence_id"]],
        "summary": "初筛分差等于 0.23125 时不补看。细类分差低于 0.45 时不能细报。",
        "limitation": "仅适用于当前开发版。",
        "next_step": "请核对观察权限。",
    }
    verify(turn, answer)
    with pytest.raises(Rejected):
        verify(turn, {**answer, "summary": claim})


def test_assessment_citing_policy_must_follow_the_same_rules(selected):
    from forcetrace.verifier import Rejected, verify, window_record

    turn = Session(selected).begin("完整复盘 E7K2 并查阅分级规则。")
    card = turn.call("lookup_card", {"topic": "policy"})
    read = turn.call("read_window", {"event_id": "E7K2", "points": 15})
    turn.call("classify_window", {"window_ref": read["data"]["window_ref"]})
    item = {
        "event_id": "E7K2",
        "windows": [window_record(turn.windows[0])],
        "decision": "fine",
        "finding": "模型倾向底部碰撞。",
    }
    answer = {
        "kind": "assessment",
        "assessments": [item],
        "card_evidence_ids": [card["evidence_id"]],
        "summary": "首位唯一且一致，细类分差达到 0.45，可细报底部碰撞倾向。",
        "limitation": "仅作离线复盘。",
        "next_step": "请人工核查。",
    }
    verify(turn, answer)
    with pytest.raises(Rejected):
        verify(turn, {**answer, "next_step": "分差大于 0.23125 时补全。"})


def test_workbench_new_profile_uses_prefix_before_expansion_and_no_llm(selected, dev, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from forcetrace import storage

    for name in ("LLM_BASE_URL", "LLM_API_KEY", "DEEPSEEK_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(storage, "LIVE_ARTIFACTS", selected.path)
    monkeypatch.setattr(storage, "ARTIFACTS", dev.path)
    page = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not page.exception
    for event, n in (("E7K2", 2), ("E2M6", 1)):
        page.selectbox(key="local_event").select(event).run()
        page.button(key="local_model").click().run()
        assert not page.exception
        assert len(page.metric) == 3 * n and len(page.get("vega_lite_chart")) == 2 * n
        assert "session" not in page.session_state and "last" not in page.session_state
        text = " ".join(x.value for x in page.caption)
        assert "0.23125" in text and "0.45" in text and selected.profile.policy in text
        if n == 2:
            assert "取回 10 点" in text
            assert page.table[2].value.iloc[0]["模型得分"] == "0.69375"
    page.button(key="demo_D3").click().run()
    assert page.table[0].value.iloc[0]["模型得分"] == "0.65625"


def test_guard_blocks_premature_full_read_even_before_answer_review(selected):
    t = Session(selected).begin("快速初筛 E2M6，必要时补看。")
    assert t.call("read_window", {"event_id": "E2M6", "points": 15})["code"] == "forbidden"
    t = Session(selected).begin("快速初筛 E2M6，必要时补看。")
    w = t.call("read_window", {"event_id": "E2M6", "points": 5})["data"]
    assert (
        t.call("classify_window", {"window_ref": w["window_ref"]})["data"]["level"] == "preliminary"
    )
    assert t.call("read_window", {"event_id": "E2M6", "points": 15})["code"] == "forbidden"


def test_incompatible_model_policy_is_refused_before_use(tmp_path):
    import json

    from forcetrace.profiles import CURRENT, LEGACY

    info = build(tmp_path, profile=CURRENT)
    info["policy_version"] = LEGACY.policy
    (tmp_path / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="策略"):
        Development(tmp_path)
