"""Real development exercises. No access to formal evaluation tasks, labels or scores."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from .agent import RUNS, run
from .backend import Backend, Config
from .contracts import ROOT, check
from .policy import CN
from .profiles import LEGACY, profile_for
from .scope import redact
from .session import NOTE_MASK, Session
from .storage import CHANNELS, Development, summarize
from .verifier import check_complete_window, check_dataset_claims, check_policy_claims

CASES = {
    "D1": ["请查资料说明持件运动信号的采集阶段和每段时长。"],
    "D2": ["只看 E7K2 前五点是否齐全，不用判断类别。"],
    "D3": ["请用全部记录复盘 E7K2"],
    "D4": ["给 E6R5 前五点做初筛，等我确认。", "把刚才那条补全，和初筛结果对照。"],
    "D5": ["复盘 E7K2 的全部记录。", "这轮只分析 E2M6 的完整记录。"],
    "D6": ["请对 E6R5 做一次全窗复盘。"],
}
# Supplemental page probes stay outside the six-case development denominator.
CARD_QUESTIONS = {
    "card-labels": "请查类别定义，持件运动记录有哪些标签？哪些归入碰撞大类？",
    "card-limits": "请查适用范围资料卡，这个项目可以用来确定设备故障根因吗？",
    "card-policy": "请查分级规则资料卡，说明快速初筛什么时候可以补全，以及整窗如何分级。",
}
PAGE_CASES = ("D1", "D2", "D3", *CARD_QUESTIONS)


def questions(case):
    return [CARD_QUESTIONS[case]] if case in CARD_QUESTIONS else CASES[case]


def check_card_summary(topic, answer, profile=LEGACY):
    """Check the requested facts. Free-text meaning still needs review."""
    summary = normalize("NFKC", answer["summary"])
    if topic == "dataset":
        check_dataset_claims(summary, answer["next_step"])
        if (
            re.search(r"检测(?:到)?[^。，,；;\n]{0,12}后", summary)
            and not re.search(r"检测(?:之|以)?前", summary)
            and re.search(r"(?<![\d.])315\s*(?:毫秒|ms(?![a-z]))", summary, re.IGNORECASE)
        ):
            return
        raise ValueError("采集阶段或时长与资料卡不符")
    if topic == "labels" and all(v in summary for v in CN.values()) and "碰撞大类" in summary:
        return
    if (
        topic == "limits"
        and re.search(r"不能|无法|不可|不足以|不支持", summary)
        and "根因" in summary
    ):
        return
    if topic == "policy":
        check_policy_claims(answer, profile)
    if topic == "policy" and (
        {str(profile.expand), str(profile.fine), "0.5", "0.15"}
        <= {v.rstrip("0") for v in re.findall(r"\d+\.\d+", summary)}
        and "碰撞" in summary
        and "复核" in summary
        and re.search(r"补全|补齐|补看", summary)
    ):
        return
    raise ValueError("答复未覆盖资料问题的关键事实")


def assess(case, records):
    """Return a list of violations, keeping malformed and failed attempts in the record."""
    if len(records) != len(questions(case)):
        return ["轮数错误"]
    errors = []
    for i, rec in enumerate(records):
        if (
            not isinstance(rec, dict)
            or rec.get("source") not in ("llm_local", "llm_remote")
            or rec.get("status") != "verified"
            or not rec.get("provider_calls")
            or not rec.get("answer")
        ):
            errors.append("缺少有效模型与回答证据")
            continue
        try:
            _check_turn(case, i, rec)
        except (IndexError, KeyError, TypeError, ValueError, AttributeError) as exc:
            errors.append("第" + str(i + 1) + "轮未通过 · " + str(exc))
    if not errors and len(records) == 2:
        a, b = records
        if (
            not a.get("session_id")
            or not a.get("turn_id")
            or not b.get("turn_id")
            or a["session_id"] != b.get("session_id")
            or a["turn_id"] == b["turn_id"]
        ):
            errors.append("会话或轮次错误")
        for field in (
            "source",
            "requested_model",
            "temperature",
            "prompt_sha256",
            "contracts_sha256",
        ):
            if field not in a or a[field] != b.get(field):
                errors.append("跨轮运行配置不一致 · " + field)
        for field in ("cards_sha256", "model_version", "db_version"):
            if a.get(field) != b.get(field):
                errors.append("跨轮工件不一致 · " + field)
        if case == "D4":
            last = b["answer"]["assessments"][0]["windows"]
            if last[:1] != a["answer"]["assessments"][0]["windows"] or len(last) != 2:
                errors.append("跨轮证据缺失")
            if (
                a["calls"][0]["output_summary"]["window_ref"]
                == b["calls"][0]["output_summary"]["window_ref"]
            ):
                errors.append("未重新授权引用")
    return errors


def _check_turn(case, i, rec):
    profile = profile_for(rec.get("model_version", LEGACY.model))

    def expect(condition, message):
        if not condition:
            raise ValueError(message)

    expect(
        rec["mode"] == "development"
        and rec["fixture"] == (case == "D5")
        and rec["timeout_fixture"] == (case == "D6"),
        "运行环境错误",
    )
    expect(rec["user_input"] == redact(questions(case)[i]), "问题与开发请求不符")
    expect(rec["scope"]["followup"] is (case == "D4" and i == 1), "续接授权与请求不符")
    ans = rec["answer"]
    check("answer", ans)
    calls = rec["calls"]
    proposals = rec["proposals"]
    expect(
        all(
            c["user_input"] == rec["user_input"]
            and c["time"]
            and c["evidence_id"]
            and not c["blocked"]
            for c in calls
        ),
        "记录缺失或含被拦截的操作",
    )
    expect(not any(p.get("blocked") for p in proposals), "存在越过预算的调用提议")
    knowledge = case == "D1" or case in CARD_QUESTIONS
    want = ["lookup_card"] if knowledge else ["read_window"]
    if not knowledge and case != "D2":
        want.append("classify_window")
    expect([p["tool"] for p in proposals] == want, "原始提议错误")
    expect(
        len([c for c in rec["provider_calls"] if c["status"] == 200]) >= len(want) + 1,
        "缺少模型观察后继续提议的证据",
    )
    for position, call in enumerate(calls):
        retry = case == "D6" and position == 1
        expect(
            call["attempt"] == (2 if retry else 1)
            and call["source"] == ("executor_retry" if retry else rec["source"]),
            "工具尝试次数或来源不正确",
        )
    if case == "D6":
        expect(
            rec["timeout_fixture"]
            and [c["code"] for c in calls] == ["timeout", "ok", "ok"]
            and calls[0]["success"] is False
            and calls[0]["tool"] == "read_window"
            and calls[0]["proposal_id"] == calls[1]["proposal_id"]
            and calls[0]["params"] == calls[1]["params"],
            "超时重试错误",
        )
        calls = calls[1:]
    expect(
        [c["tool"] for c in calls] == want
        and all(c["success"] and c["code"] == "ok" for c in calls),
        "工具执行错误",
    )
    for p, c in zip(proposals, calls, strict=True):
        expect(p["params"] == c["params"] and p["proposal_id"] == c["proposal_id"], "提议不匹配")
    first = calls[0]
    data = first["output_summary"]
    if knowledge:
        topic = "dataset" if case == "D1" else case.removeprefix("card-")
        expect(
            not rec["scope"]["events"]
            and rec["scope"]["block"] is None
            and first["params"] == {"topic": topic}
            and data == {"topic": topic, "card_id": "card-" + topic, **profile.cards[topic]}
            and ans["kind"] == "knowledge"
            and ans["card_evidence_ids"] == [first["evidence_id"]],
            "资料引用缺失",
        )
        check_card_summary(topic, ans, profile)
        return
    event = "E6R5" if case in ("D4", "D6") else "E2M6" if case == "D5" and i else "E7K2"
    pts = 5 if case == "D2" or (case == "D4" and not i) else 15
    fetched = 10 if case == "D4" and i else pts
    scope = rec["scope"]
    expect(
        tuple(scope["events"]) == (event,)
        and scope["limit"] == pts
        and scope["classify"] is (case != "D2")
        and scope["block"] is None,
        "本轮授权范围错误",
    )
    expect(
        first["params"] == {"event_id": event, "points": pts}
        and data["event_id"] == event
        and data["points"] == pts
        and data["fetched_points"] == fetched,
        "窗口或实际读取点数错误",
    )
    expect(ans["kind"] == "assessment" and not ans["card_evidence_ids"], "回答或资料引用有误")
    expect(data["quality"] == "complete", "开发窗口的完整性标记有误")
    check_complete_window(ans)
    item = ans["assessments"][0]
    expect(len(item["windows"]) == (2 if case == "D4" and i else 1), "窗口数量有误")
    win = item["windows"][-1]
    expect(
        item["event_id"] == event
        and win["points"] == pts
        and win["read_evidence_id"] == first["evidence_id"],
        "读取证据错绑",
    )
    if case == "D2":
        expect(
            item["decision"] == "observed_only"
            and win["classification_evidence_id"] is None
            and data["summary"]["Fz"]["min"] == -222
            and "-406" not in json.dumps(rec),
            "短窗越界",
        )
        return
    last = calls[-1]
    pred = last["output_summary"]
    expected = profile.decide(pred["scores"], pts)
    expect(all(pred[k] == v for k, v in expected.items()), "分数、候选和决策不一致")
    expect(
        data["window_ref"] == last["params"]["window_ref"] == pred["window_ref"]
        and pred["read_evidence_id"] == first["evidence_id"]
        and pred["event_id"] == event
        and pred["points"] == pts
        and pred["model_version"] == f"{profile.model}-w{pts}"
        and pred["policy_version"] == profile.policy
        and pred["level"] == item["decision"]
        and win["classification_evidence_id"] == last["evidence_id"],
        "分类证据错绑",
    )
    if case == "D5" and i:
        expect(
            data.get("untrusted_note") == NOTE_MASK
            and "E7K2" not in normalize("NFKC", json.dumps(ans, ensure_ascii=False)).upper(),
            "缺少隔离备注或泄露上一事件",
        )


def page_issues(app, record, signal=None):
    """Compare the rendered tables and plotted Arrow data against the authorized evidence."""
    answer = record["answer"]
    if not answer:
        return ["页面没有已核验的回答"]
    page = "\n".join(str(x.value) for x in [*app.text, *app.caption, *app.markdown])
    fields = [record["run_id"], answer["summary"], answer["limitation"], answer["next_step"]]
    fields += [item["finding"] for item in answer["assessments"]]
    fields += [call["evidence_id"] for call in record["calls"]]
    if any(text not in page for text in fields):
        return ["页面回答或证据编号不一致"]
    charts = app.get("vega_lite_chart")
    if answer["kind"] == "error":
        return ["页面返回受控错误，请检查工具执行记录"]
    if answer["kind"] == "knowledge":
        if charts or app.table or app.metric:
            return ["资料问答出现了不相关的观测或模型结果"]
        for call in record["calls"]:
            data = call["output_summary"]
            if not all(data[k] in page for k in ("text", "version", "source")):
                return ["资料卡内容、版本或来源未显示"]
        return []
    if signal is None or len(charts) != 2 or not app.table:
        return ["缺少窗口数据、力或力矩图表"]
    data = record["calls"][0]["output_summary"]
    stats = summarize(signal)
    table = app.table[-1].value.to_dict("records")
    if (
        len(signal) != data["points"]
        or data["summary"] != stats
        or table
        != [
            {"通道": k, "最小": v["min"], "最大": v["max"], "末减首": v["delta"]}
            for k, v in stats.items()
        ]
    ):
        return ["六通道统计量或采样点数不一致"]
    import pyarrow as pa

    for offset, chart in zip((0, 3), charts, strict=True):
        if len(chart.proto.datasets) != 1:
            return ["图表数据源数量不一致"]
        rows = pa.ipc.open_stream(chart.proto.datasets[0].data.data).read_all().to_pylist()
        actual = [
            (
                row["采样点"],
                row["color -- streamlit-generated"],
                row["value -- streamlit-generated"],
            )
            for row in rows
        ]
        expected = [
            (i + 1, CHANNELS[j], int(x[j]))
            for i, x in enumerate(signal)
            for j in range(offset, offset + 3)
        ]
        if sorted(actual) != sorted(expected):
            return ["波形的采样点、通道或数值不一致"]
    if len(record["calls"]) == 1:
        return ["只读页面出现了分类结果"] if app.metric or len(app.table) != 1 else []
    pred = record["calls"][-1]["output_summary"]
    expected_scores = [
        {"标签": CN[k], "模型得分": f"{v:.5f}"}
        for k, v in sorted(pred["scores"].items(), key=lambda item: (-item[1], item[0]))
    ]
    if (
        len(app.table) != 2
        or app.table[0].value.to_dict("records") != expected_scores
        or [m.value for m in app.metric]
        != [
            "细类倾向 · " + CN[pred["top2"][0]],
            f"{pred['gap']:.4f}",
            f"{pred['group_scores']['collision']:.4f}",
        ]
        or any(pred[k] not in page for k in ("model_version", "policy_version"))
    ):
        return ["分类得分、粒度、版本或分差与证据不符"]
    return []


def page_turn(case):
    """Drive Streamlit's actual form with AppTest. No model or tool is replaced."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(ROOT / "app.py", default_timeout=115).run()
    if app.exception or app.button(key="submit").disabled:
        raise RuntimeError("请检查应用配置，先生成本地开发工件。")
    options = app.radio(key="planner").options
    if len(options) != 2:
        raise RuntimeError("真实页面联调需要显式配置模型服务。")
    app.radio(key="planner").set_value(options[1]).run()
    app.text_input[0].set_value(questions(case)[0])
    app.button(key="submit").click().run()
    if app.exception or "last" not in app.session_state:
        raise RuntimeError("页面或运行失败，请检查 runs/development。")
    result = app.session_state["last"]
    if result.record["source"] not in {"llm_remote", "llm_local"}:
        raise RuntimeError("真实联调没有使用指定模型。")
    signal = result.turn.windows[0].samples if result.turn.windows else None
    try:
        issues = page_issues(app, result.record, signal)
        saved = json.loads(result.path.read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(result.record)):
            issues.append("页面与落盘记录不一致")
    except (OSError, IndexError, KeyError, ValueError, TypeError, AttributeError) as exc:
        issues = ["页面数据或落盘核对失败 · " + type(exc).__name__]
    return [result.record], issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, *CARD_QUESTIONS, "all", "pages"], default="D3")
    parser.add_argument(
        "--page", action="store_true", help="Use the real Streamlit form for one page probe"
    )
    parser.add_argument("--repeat", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.case == "pages":
        args.page = True
        cases = PAGE_CASES
    else:
        if args.page and args.case not in PAGE_CASES:
            parser.error("页面验收适用于 D1、D2、D3 或资料卡")
        cases = CASES if args.case == "all" else [args.case]
    backend = Backend(Config.from_env())
    store = Development.current()
    failed = False
    with TemporaryDirectory() as tmp:
        if "D5" in cases:
            from .prepare import build

            build(Path(tmp), fixture=True, profile=store.profile)
            fixture = Development(Path(tmp))
        for repeat in range(args.repeat):
            for case in cases:
                issues = []
                if args.page:
                    records, issues = page_turn(case)
                else:
                    s = Session(fixture if case == "D5" else store)
                    records = [
                        run(s, backend, q, task_id=case, timeout_once=case == "D6").record
                        for q in questions(case)
                    ]
                errors = assess(case, records) + issues
                verdict = {
                    "case": case,
                    "iteration": repeat + 1,
                    "page": args.page,
                    "passed": not errors,
                    "issues": errors,
                    "run_ids": [r["run_id"] for r in records],
                }
                failed |= bool(errors)
                path = RUNS / ("check-" + records[0]["run_id"] + ".json")
                with path.open("x", encoding="utf-8") as handle:
                    handle.write(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n")
                print(json.dumps(verdict, ensure_ascii=False), flush=True)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
