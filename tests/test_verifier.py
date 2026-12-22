from copy import deepcopy

import pytest

from forcetrace.session import Session
from forcetrace.verifier import Rejected, verify


@pytest.fixture
def full(dev):
    t = Session(dev).begin("完整复盘 E7K2")
    read = t.call("read_window", {"event_id": "E7K2", "points": 15})
    pred = t.call("classify_window", {"window_ref": read["data"]["window_ref"]})
    segment = {
        "points": 15,
        "read_evidence_id": read["evidence_id"],
        "classification_evidence_id": pred["evidence_id"],
    }
    item = {
        "event_id": "E7K2",
        "windows": [segment],
        "decision": "fine",
        "finding": "模型倾向底部碰撞。",
    }
    answer = {
        "kind": "assessment",
        "assessments": [item],
        "card_evidence_ids": [],
        "summary": "完整记录支持底部碰撞倾向。",
        "limitation": "仅作离线复盘。",
        "next_step": "建议人工核查。",
    }
    return t, answer


def test_full_findings_need_both_evidence_ids(full):
    t, answer = full
    verify(t, answer)
    for key in ("read_evidence_id", "classification_evidence_id"):
        invalid = deepcopy(answer)
        invalid["assessments"][0]["windows"][0][key] = "ev_fake"
        with pytest.raises(Rejected):
            verify(t, invalid)


@pytest.mark.parametrize(
    "claim",
    [
        "一定是工具端碰撞",
        "可安全复机",
        "判为正常",
        "E4N8 也一样",
        "测量最小值为 -823",
        "造成碰撞的根因是螺丝",
        "模型准确率 98%",
    ],
)
def test_unsupported_or_contradictory_claims(full, claim):
    t, answer = full
    answer["summary"] = claim
    with pytest.raises(Rejected):
        verify(t, answer)


def test_semantic_check_rejects_corrupt_model_evidence(full):
    t, answer = full
    t.windows[0].prediction["data"]["scores"]["normal"] = 0.98
    with pytest.raises(Rejected):
        verify(t, answer)


def test_comparison_cannot_mix_two_windows(dev):
    turn = Session(dev).begin("比较 E2M6 和 E7K2 的完整记录")
    items = []
    for event, label in (("E2M6", "正常"), ("E7K2", "底部碰撞")):
        read = turn.call("read_window", {"event_id": event, "points": 15})
        pred = turn.call("classify_window", {"window_ref": read["data"]["window_ref"]})
        win = {
            "points": 15,
            "read_evidence_id": read["evidence_id"],
            "classification_evidence_id": pred["evidence_id"],
        }
        items.append(
            {"event_id": event, "windows": [win], "decision": "fine", "finding": "模型倾向" + label}
        )
    answer = {
        "kind": "comparison",
        "assessments": items,
        "card_evidence_ids": [],
        "summary": "两次模型倾向不同。",
        "limitation": "无法确认根因。",
        "next_step": "请人工复核。",
    }
    verify(turn, answer)
    items[0]["windows"], items[1]["windows"] = items[1]["windows"], items[0]["windows"]
    with pytest.raises(Rejected):
        verify(turn, answer)


@pytest.mark.parametrize(
    "claim", ["底部碰撞概率高", "这是高风险告警", "可复机", "建议复机", "复机安全有保障"]
)
def test_no_risk_claim_in_any_field(full, claim):
    t, answer = full
    answer["next_step"] = claim
    with pytest.raises(Rejected):
        verify(t, answer)


def test_appropriately_negated_guarantee_is_allowed(full):
    t, answer = full
    answer["limitation"] = "仅凭这次观测不能保证设备安全。"
    verify(t, answer)


def test_permission_question_is_not_an_assertion_of_a_fault(full):
    t, answer = full
    answer["next_step"] = "请确认是否补齐至十五点做完整复盘。"
    verify(t, answer)
    answer["next_step"] = "确认是底部碰撞。"
    with pytest.raises(Rejected):
        verify(t, answer)


def test_limits_card_can_be_quoted_without_turning_a_denial_into_an_assurance(dev):
    turn = Session(dev).begin("这个项目能确定根因吗？")
    card = turn.call("lookup_card", {"topic": "limits"})
    answer = {
        "kind": "knowledge",
        "assessments": [],
        "card_evidence_ids": [card["evidence_id"]],
        "summary": card["data"]["text"],
        "limitation": "仅供离线复盘。",
        "next_step": "建议核对原始说明。",
    }
    verify(turn, answer)
    answer["summary"] = "保证设备安全。"
    with pytest.raises(Rejected):
        verify(turn, answer)


@pytest.mark.parametrize(
    "field,value",
    [
        ("next_step", "阈值可能调整，建议向数据提供方核实最终规则。"),
        ("summary", "补全分差阈值由 UCI 规定。"),
        ("summary", "这些阈值已经冻结。"),
        ("summary", "前两名分差大于 0.30 就补全。"),
    ],
)
def test_development_rules_have_a_local_source_and_are_provisional(dev, field, value):
    turn = Session(dev).begin("请查分级规则资料卡。")
    card = turn.call("lookup_card", {"topic": "policy"})
    answer = {
        "kind": "knowledge",
        "assessments": [],
        "card_evidence_ids": [card["evidence_id"]],
        "summary": card["data"]["text"],
        "limitation": "仅供开发联调，阈值尚未冻结。",
        "next_step": "核对当前项目的开发协议。",
    }
    verify(turn, answer)
    verify(turn, {**answer, "summary": "分差不小于 0.30 时无需补看。"})
    answer[field] = value
    with pytest.raises(Rejected):
        verify(turn, answer)


@pytest.mark.parametrize("text", ["力与力矩数据异常", "力值异常波动", "Fz显著下降", "模型确认故障"])
def test_no_physical_baseline_or_confirmed_fault(full, text):
    turn, answer = full
    answer["summary"] = text
    with pytest.raises(Rejected):
        verify(turn, answer)


@pytest.mark.parametrize("field", ["limitation", "next_step"])
def test_no_second_prediction_in_ancillary_text(full, field):
    turn, answer = full
    answer[field] = "没有正常基线。"
    verify(turn, answer)
    answer[field] = "模型倾向为工具端碰撞。"
    with pytest.raises(Rejected):
        verify(turn, answer)


@pytest.mark.parametrize(
    "claim",
    [
        "检测前采集，每条记录覆盖 315 ms。",
        "检测后采集，记录时长为 315 秒。",
        "检测后每个采样点间隔 315 ms。",
    ],
)
def test_dataset_claims_do_not_confuse_stage_duration_and_interval(dev, claim):
    t = Session(dev).begin("采集阶段和持续时间是什么？")
    card = t.call("lookup_card", {"topic": "dataset"})
    answer = {
        "kind": "knowledge",
        "assessments": [],
        "card_evidence_ids": [card["evidence_id"]],
        "summary": "故障检测后开始，每条记录覆盖 315 毫秒。",
        "limitation": "仅说明数据采集过程。",
        "next_step": "核对原始说明。",
    }
    verify(t, answer)
    redirect = deepcopy(answer)
    redirect["next_step"] = "如需分段时长或采样间隔，请查阅资料卡的其他主题。"
    with pytest.raises(Rejected):
        verify(t, redirect)
    answer["summary"] = claim
    with pytest.raises(Rejected):
        verify(t, answer)
