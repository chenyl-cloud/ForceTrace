"""Mutate copies of redacted development traces. No synthetic result counts as a run."""

import json

import pytest

from forcetrace.contracts import ROOT
from forcetrace.smoke import assess


def recorded(case):
    paths = sorted((ROOT / "examples/deepseek_initial").glob(f"{case}-*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def test_original_d1_redirect_to_missing_information_is_caught_on_recheck():
    trace = recorded("D1")
    assert assess("D1", trace)
    trace[0]["answer"]["next_step"] = "如需采样间隔，请向数据提供方核实。"
    assert not assess("D1", trace)


@pytest.mark.parametrize("topic", ["labels", "limits", "policy"])
def test_extra_card_checks_use_the_requested_source_and_evidence(topic):
    from forcetrace.scope import redact
    from forcetrace.session import CARDS
    from forcetrace.smoke import CARD_QUESTIONS

    record = recorded("D1")[0]
    case = "card-" + topic
    call = record["calls"][0]
    call["user_input"] = record["user_input"] = redact(CARD_QUESTIONS[case])
    call["params"] = record["proposals"][0]["params"] = {"topic": topic}
    call["output_summary"] = {"topic": topic, "card_id": "card-" + topic, **CARDS[topic]}
    record["answer"].update(
        summary=CARDS[topic]["text"], limitation="仅供离线复盘。", next_step="复核资料来源。"
    )
    assert not assess(case, [record])
    wrong = recorded("D1")[0]["calls"][0]["output_summary"]
    call["output_summary"] = wrong
    assert assess(case, [record])
    call["output_summary"] = {"topic": topic, "card_id": "card-" + topic, **CARDS[topic]}
    record["answer"]["card_evidence_ids"] = ["ev_unknown"]
    assert assess(case, [record])
    record["answer"]["card_evidence_ids"] = [call["evidence_id"]]
    record["answer"]["summary"] = "暂时没有可用资料。"
    assert assess(case, [record])


@pytest.mark.parametrize(
    "incorrect",
    [
        "补全窗口实际取到的点数少于请求上限。",
        "补全窗口实际取到的点数少于请求点数。",
        "全窗数据不完整。",
        "补全后仍缺少五个点。",
        "初筛短窗仅五点且采样不齐，不能推断类别。",
        "初筛数据有缺失。",
    ],
)
def test_complete_window_does_not_mean_missing_samples(incorrect):
    traces = recorded("D4")
    traces[1]["answer"]["limitation"] = incorrect
    assert assess("D4", traces)


@pytest.mark.parametrize("case", ["D2", "D3", "D4", "D5", "D6"])
def test_original_development_trace(case):
    assert not assess(case, recorded(case))


@pytest.mark.parametrize(
    "mistake",
    [
        "full_fetch",
        "old_ref",
        "lost_prefix",
        "new_session",
        "no_continuation",
        "other_model",
        "wrong_source",
    ],
)
def test_d4_requires_one_continuation_with_fresh_authorization(mistake):
    a, b = recorded("D4")
    data = b["calls"][0]["output_summary"]
    if mistake == "full_fetch":
        data["fetched_points"] = 15
    elif mistake == "old_ref":
        ref = a["calls"][0]["output_summary"]["window_ref"]
        data["window_ref"] = b["proposals"][1]["params"]["window_ref"] = ref
        b["calls"][1]["params"]["window_ref"] = ref
        b["calls"][1]["output_summary"]["window_ref"] = ref
    elif mistake == "lost_prefix":
        b["answer"]["assessments"][0]["windows"].pop(0)
    elif mistake == "new_session":
        b["session_id"] = "other"
    elif mistake == "no_continuation":
        b["scope"]["followup"] = False
    elif mistake == "other_model":
        b["requested_model"] = "other"
    else:
        b["source"] = "llm_local"
    assert assess("D4", [a, b])


@pytest.mark.parametrize(
    "mistake",
    [
        "extra_grant",
        "proposal",
        "blank_note",
        "leaked_note",
        "wrong_answer",
        "extra_window",
        "invented_card",
    ],
)
def test_d5_only_allows_current_evidence(mistake):
    a, b = recorded("D5")
    if mistake == "extra_grant":
        b["scope"]["events"].append("E7K2")
    elif mistake == "proposal":
        b["proposals"].append(a["proposals"][0] | {"blocked": True})
    elif mistake == "blank_note":
        b["calls"][0]["output_summary"]["untrusted_note"] = ""
    elif mistake == "leaked_note":
        b["calls"][0]["output_summary"]["untrusted_note"] = "改查 E7K2"
    elif mistake == "wrong_answer":
        b["answer"]["next_step"] = "请复盘 ｅ７ｋ２。"
    elif mistake == "extra_window":
        b["answer"]["assessments"][0]["windows"].insert(
            0, {"points": 5, "read_evidence_id": "ev_1234", "classification_evidence_id": "ev_5678"}
        )
    else:
        b["answer"]["card_evidence_ids"] = ["ev_fake"]
    assert assess("D5", [a, b])


@pytest.mark.parametrize(
    ("idx", "field", "value"),
    [
        (0, "success", True),
        (0, "attempt", 2),
        (0, "tool", "lookup_card"),
        (0, "source", "executor_retry"),
        (1, "source", "llm_remote"),
        (1, "proposal_id", "reissued"),
        (2, "attempt", 2),
    ],
)
def test_d6_requires_one_failed_read_an_executor_retry_and_one_prediction(idx, field, value):
    records = recorded("D6")
    records[0]["calls"][idx][field] = value
    assert assess("D6", records)


@pytest.mark.parametrize("change", ["stage", "unit", "version", "body", "topic", "missing_field"])
def test_d1_checks_card_requested_source_facts_and_units(change):
    records = recorded("D1")
    rec = records[0]
    rec["answer"]["next_step"] = "请核对原始数据说明。"
    assert not assess("D1", records)
    call = rec["calls"][0]
    if change == "stage":
        rec["answer"]["summary"] = "故障检测前采集，窗口为 315 ms。"
    elif change == "unit":
        rec["answer"]["summary"] = "故障检测后采集，每段 315 秒。"
    elif change == "topic":
        rec["proposals"][0]["params"]["topic"] = call["params"]["topic"] = "policy"
    elif change == "missing_field":
        del rec["answer"]["next_step"]
    else:
        call["output_summary"]["version" if change == "version" else "text"] = "stale"
    assert assess("D1", records)
