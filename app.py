"""Single Streamlit entry. One session per tab, no shared window or request cache."""

from html import escape
from pathlib import Path
from time import monotonic

import streamlit as st

from forcetrace import agent
from forcetrace.backend import Backend, Config
from forcetrace.policy import CN
from forcetrace.profiles import CURRENT
from forcetrace.rules import Rules
from forcetrace.selfcheck import replay
from forcetrace.session import TTL, Session
from forcetrace.storage import ARTIFACTS, CHANNELS, LIVE_ARTIFACTS, Development

st.set_page_config(page_title="力迹 · 告警复盘", layout="wide")
st.html(Path(__file__).with_name("workbench.css"))
LEVELS = {
    "fine": "细类倾向",
    "family": "碰撞倾向，位置待复核",
    "review": "转人工复核",
    "need_more": "初筛证据不足",
    "preliminary": "初筛",
    "observed_only": "仅检查完整性",
}


def action_text(action):
    params = action["params"]
    if action["tool"] == "read_window":
        return f"申请读取 {params.get('event_id', '')} 的 {params.get('points', '?')} 个采样点"
    if action["tool"] == "classify_window":
        return "申请调用本地随机森林，校验窗口引用"
    if action["tool"] == "lookup_card":
        return f"申请查看资料卡 · {params.get('topic', '')}"
    return "检查未注册工具请求"


def draw_window(read, samples, prediction):
    d = read["data"]
    n = len(samples)
    st.markdown(f"#### {d['event_id']}　·　{n} 点观测")
    st.caption(f"读取证据 {read['evidence_id']}　·　取回 {d['fetched_points']} 点　·　6 通道齐全")
    if prediction:
        p = prediction["data"]
        level = LEVELS[p["level"]]
        if p["level"] == "fine":
            level += " · " + CN[p["top2"][0]]
        a, b, c = st.columns(3)
        a.metric("允许报告的粒度", level)
        b.metric("前两名分差", f"{p['gap']:.4f}")
        c.metric("碰撞大类合计得分", f"{p['group_scores']['collision']:.4f}")
        st.caption(
            f"模型证据 {prediction['evidence_id']}　·　{p['model_version']}　·　{p['policy_version']}"
        )
        with st.expander("五类原始得分 · 仅供核对模型输出"):
            if p["top_tied"]:
                st.info("首位并列，顺序不能用于定位。")
            st.table(
                [
                    {"标签": CN[k], "模型得分": f"{v:.5f}"}
                    for k, v in sorted(p["scores"].items(), key=lambda v: (-v[1], v[0]))
                ]
            )
    for col, offset, title in zip(st.columns(2), (0, 3), ("力", "力矩")):
        names = CHANNELS[offset : offset + 3]
        with col:
            st.caption(f"{title} · 原始读数")
            series = {name: samples[:, i].tolist() for i, name in enumerate(names, offset)}
            st.line_chart(
                {"采样点": list(range(1, n + 1)), **series},
                x="采样点",
                y=list(names),
                height=225,
                color=["#0f62fe", "#007d79", "#8a3ffc"],
            )
    with st.expander("核对本窗统计量"):
        st.table(
            [
                {"通道": key, "最小": x["min"], "最大": x["max"], "末减首": x["delta"]}
                for key, x in d["summary"].items()
            ]
        )


def present(record, windows, cards, *, historical=False):
    answer = record["answer"]
    if not historical:
        title = "已核验" if answer else "核验未通过"
        if answer and answer["kind"] == "error":
            title = "受控错误"
        st.html(
            f'<div class="ft-status" data-ft-run="{escape(record["run_id"])}">'
            f"<strong>{title}</strong><span>运行 {escape(record['run_id'])}</span>"
            f"<span>工具尝试 {len(record['calls'])} 次</span>"
            f"<span>后端 {record['processing_ms']:.0f} ms</span></div>"
        )
    st.text(f"请求　{record['user_input']}")
    if answer:
        if answer["kind"] == "error":
            st.warning("工具返回受控错误，未给出诊断。")
        with st.container(key="verified"):
            items = answer["assessments"]
            if len(items) == 1 and items[0]["finding"] == answer["summary"]:
                st.text(items[0]["event_id"] + "　" + answer["summary"])
            else:
                st.text(answer["summary"])
                for item in items:
                    st.text(item["event_id"] + "　" + item["finding"])
            st.text("局限　" + answer["limitation"])
            st.text("建议　" + answer["next_step"])
    else:
        st.error(
            "本轮未得到可核验的回答。状态为 " + record["status"] + "，请检查模型服务或调用日志。"
        )
    for read, samples, prediction in windows:
        draw_window(read, samples, prediction)
    for card in cards:
        d = card["data"]
        st.markdown(f"**资料依据 · {card['evidence_id']}**")
        st.text(d["text"])
        st.caption(d["version"] + " · " + d["source"])
    st.divider()
    if historical:
        st.caption("下列请求数、工具尝试和耗时均来自原始运行。")
    st.caption(
        f"运行 {record['run_id']}　·　模型请求 {len(record['provider_calls'])} 次　·　"
        f"工具尝试 {len(record['calls'])} 次　·　后端处理 {record['processing_ms'] / 1000:.2f} 秒"
    )
    with st.expander("工具调用与核验日志"):
        for row in record["calls"]:
            st.text(
                f"{row['tool']} · {row['code']} · 第 {row['attempt']} 次 · {row['evidence_id']}"
            )
        # Rejected drafts can contain untrusted prose. Only show reasons in the UI.
        view = dict(
            record, drafts=[{k: v for k, v in d.items() if k != "answer"} for d in record["drafts"]]
        )
        st.json(view, expanded=2)


def local_preview(event):
    """Explicit local policy demonstration, kept separate from model-driven conversations."""
    turn = Session(Development.current()).begin(f"快速初筛 {event}，必要时补看。")
    for n in (5, 15):
        read = turn.call("read_window", {"event_id": event, "points": n})
        if not read["ok"]:
            raise ValueError("读取失败")
        result = turn.call("classify_window", {"window_ref": read["data"]["window_ref"]})
        if not result["ok"]:
            raise ValueError("预测失败")
        if result["data"]["level"] != "need_more":
            break
    return turn.windows


def clear_context():
    for key in ("session", "last", "demo", "preview", "request"):
        st.session_state.pop(key, None)


def preset(q):
    st.session_state.request = q


if "session" in st.session_state and monotonic() - st.session_state.session.last_seen >= TTL:
    clear_context()
config = None
try:
    config = Config.from_env()
except ValueError:
    pass
ready = (LIVE_ARTIFACTS / "manifest.json").is_file()
historical_ready = (ARTIFACTS / "manifest.json").is_file()
events = ["E7K2", "E2M6", "E4N8", "E5T4", "E6R5", "E9P3"]
with st.sidebar:
    st.html("""
    <div class="ft-brand"><span aria-hidden="true"></span>ForceTrace<small>v0.4</small></div>""")
    options = ["本地规则"]
    if config:
        options.append("本地模型" if config.local else "在线模型")
    mode = st.radio("调度方式", options, key="planner", horizontal=True, on_change=clear_context)
    offline = mode == "本地规则"
    if offline:
        st.caption("离线执行 · 无需密钥" if not config else "离线执行 · 不发送模型请求")
    else:
        st.caption(
            f"{config.model} · " + ("本机接口" if config.local else "提交将发送脱敏请求并产生用量")
        )
    st.button("清空当前会话", key="clear", on_click=clear_context, width="stretch")
    st.divider()
    st.markdown("**可用事件**")
    st.html('<div class="ft-ids">' + "".join(f"<span>{e}</span>" for e in events) + "</div>")
    st.caption("仅在明确追问时沿用上一条记录。切换模式会结束当前会话。")
    st.divider()
    with st.expander("v0.3 本地模型验证"):
        st.caption(
            f"五点展平 · 补看分差 < {CURRENT.expand}　/　全窗加权 · 细报分差 ≥ {CURRENT.fine}，还需满足分组条件。"
        )
        event = st.selectbox("验证事件", events, key="local_event")
        if st.button("观察初筛与按需补看", key="local_model", disabled=not ready):
            clear_context()
            try:
                st.session_state.preview = local_preview(event)
            except (OSError, KeyError, ValueError):
                st.error("当前工件校验或执行失败，请检查开发数据和版本。")
    with st.expander("历史回放 · Qwen"):
        st.caption("核对旧版波形与预测，保留当时的模型和阈值。")
        for case, label in (("D3", "完整复盘 · 15 点"), ("D2", "仅查完整性 · 5 点")):
            if st.button(label, key="demo_" + case, disabled=not historical_ready, width="stretch"):
                clear_context()
                st.session_state.demo = case
    st.caption("进入验证或回放会清空当前会话。")

st.html(f'<div class="ft-path"><span>UCI LP5　 /　 持件运动　 /　 开发集</span><b>{mode}</b></div>')
st.title("力迹 · 机器人告警复盘")
st.caption("核查检测后的力与力矩记录，追溯每条判断的证据。仅供离线分析，不能作为复机依据。")
if not ready:
    st.warning("请先在项目目录运行 uv run --locked python -m forcetrace.prepare")
with st.form("review", clear_on_submit=True, border=False):
    left, right = st.columns([5, 1], vertical_alignment="bottom", gap="small")
    question = left.text_input(
        "本轮要核查什么？",
        key="request",
        placeholder="输入问题，例如「请用全部记录复盘 E7K2」",
        max_chars=800,
        label_visibility="collapsed",
    )
    with right:
        submitted = st.form_submit_button(
            "开始复盘", key="submit", type="primary", disabled=not ready, width="stretch"
        )
if submitted:
    for key in ("demo", "preview", "last"):
        st.session_state.pop(key, None)
    if not question.strip():
        st.warning("请输入核查请求。")
    elif ready:
        status = st.empty()
        with status.status("正在核查记录", expanded=True) as box:
            try:
                if "session" not in st.session_state:
                    st.session_state.session = Session(Development.current())
                result = agent.run(
                    st.session_state.session,
                    Rules() if offline else Backend(config),
                    question,
                    directory=agent.RUNS,
                    on_action=lambda action: box.text(action_text(action)),
                )
                st.session_state.last = result
            except (OSError, ValueError):
                box.update(label="本地工件或服务配置有误，请检查准备步骤。", state="error")
        if "last" in st.session_state:
            status.empty()
if "last" in st.session_state:
    live = st.session_state.last
    present(
        live.record, [(w.read, w.samples, w.prediction) for w in live.turn.windows], live.turn.cards
    )
elif "preview" in st.session_state and st.session_state.preview[0].event == event:
    st.info(
        "v0.3 本地模型验证 · 本次只运行 SQLite、随机森林和决策规则，不调用大模型，不计入智能体评测。"
    )
    for w in st.session_state.preview:
        draw_window(w.read, w.samples, w.prediction)
elif "demo" in st.session_state and historical_ready:
    st.info("离线回放 · 历史回答来自本地 Qwen，本次不会向大模型发送请求或记录新成绩。")
    try:
        record, samples = replay(Development(ARTIFACTS), st.session_state.demo)
        for proposal in record["proposals"]:
            st.text("原始提议　" + action_text(proposal))
        calls = record["calls"]
        read = {"data": calls[0]["output_summary"], "evidence_id": calls[0]["evidence_id"]}
        prediction = (
            {"data": calls[1]["output_summary"], "evidence_id": calls[1]["evidence_id"]}
            if len(calls) > 1
            else None
        )
        present(record, [(read, samples, prediction)], [], historical=True)
    except (OSError, KeyError, ValueError):
        st.error("样例与本地工件核对失败，请重新运行离线自检。")
else:
    st.html('<div class="ft-section">选择问题填入上方输入框，确认后提交</div>')
    examples = [
        ("快速初筛", "请快速初筛 E7K2，必要时补看。"),
        ("检查完整性", "只看 E7K2 前五点是否齐全，不用判断类别。"),
        ("对比两条记录", "请分别分析 E4N8 和 E5T4 的完整记录，给我对比。"),
        ("了解数据", "这些信号从什么阶段开始记录？"),
    ]
    for i, (col, (name, q)) in enumerate(zip(st.columns(4), examples, strict=True)):
        col.button(name, key=f"preset_{i}", on_click=preset, args=(q,), width="stretch", help=q)
    st.html("""
    <div class="ft-flow">
      <article><small>01　/　观测</small><h3>读取信号</h3>
      <p>每条记录有 15 个采样点。可以只看前 5 点，先检查六个通道是否齐全。</p></article>
      <article><small>02　/　判断</small><h3>比较模型得分</h3>
      <p>需要分类时，由本机随机森林判断。初筛证据不足且获得授权时，再读取余下 10 点。</p></article>
      <article><small>03　/　核验</small><h3>核对结论</h3>
      <p>按事件查看波形和证据编号。若只能确认碰撞倾向，系统会保留位置疑问，交给人工复核。</p></article>
    </div>""")
