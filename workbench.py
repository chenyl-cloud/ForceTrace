"""Streamlit entry point for the daily ForceTrace workbench."""

import json
from html import escape
from pathlib import Path
from time import monotonic

import streamlit as st

from forcetrace.contracts import ROOT
from forcetrace.session import MESSAGES, TTL
from forcetrace.workbench import VERSION
from forcetrace.workbench.plots import lane, pictures, reasoning, scores, trace
from forcetrace.workbench.runtime import MAX_BYTES, ask, audit_receipt, open_session, planner

MODES = {
    "正式模型 · 训练内回放": "replay",
    "正式模型 · 本地 CSV": "local",
    "折外模型 · 六例演示": "demo",
}
INFO = {
    "replay": ("128 条训练", "内置记录均参与过训练，仅供检查流程。"),
    "demo": ("102 条训练", "六条样例来自开发折 1，未参与本模型训练。"),
    "local": ("128 条训练", "本机导入，限离线规则。请确认采样条件与 LP5 可比。"),
}
TOOLS = {"read_window": "读取窗口", "classify_window": "随机森林分类", "lookup_card": "查询资料"}
FIGURES = {
    "复盘流程": "architecture",
    "模型对照": "baselines",
    "分类混淆": "confusion",
    "观测成本": "cost",
    "分级取舍": "coverage",
    "任务与耗时": "agents",
}
state = st.session_state


def clear():
    for key in (
        "runtime",
        "history",
        "view",
        "source_id",
        "intent",
        "event_a",
        "event_b",
        "last_action",
    ):
        state.pop(key, None)
    state.epoch = state.get("epoch", 0) + 1


def heading(title, status, online=False):
    st.html(f"""<div class="ft-banner"><div><span class="ft-over">FORCETRACE　/　LP5</span>
        <h1>{title}</h1></div><div class="ft-status {"remote" if online else ""}">{status}</div></div>""")


def welcome():
    grid = "".join(f'<path d="M0 {y}H320" stroke="#2a4465"/>' for y in range(20, 145, 30))
    grid += "".join(f'<path d="M{x} 0V156" stroke="#2a4465"/>' for x in range(10, 321, 30))
    st.html(
        pictures(f"""<div class="ft-welcome">
    <div class="ft-illustration"><div>
    <span class="ft-over">SIGNAL REVIEW　/　06 CHANNELS</span>
    <h2>从一条告警开始复盘</h2>
    <p>提交上方问题，查看检测后的六通道波形、模型判断与依据。可在侧栏切换事件、比较两条记录，或导入自己的采样文件。</p></div>
    <svg viewBox="0 0 320 156" aria-label="装饰性波形示意，未读取数据">{grid}
    <path d="M5 84L42 81L62 87L87 69L103 93L130 22L149 134L171 60L186 97L212 73L232 83L251 76L279 81L315 80" stroke="#70b1ff" fill="none" stroke-width="2.6"/>
    <path d="M5 105L47 105L68 98L93 114L126 90L143 110L165 36L179 135L204 87L221 113L241 100L270 108L315 103" stroke="#56dbc5" fill="none" stroke-width="2.6"/>
    <circle cx="130" cy="22" r="5" fill="#b6d6ff"/><circle cx="165" cy="36" r="5" fill="#7cf5df"/></svg></div>
    <div class="ft-guide">
    <div><span class="ft-over">01　/　15 PT</span><b>完整复盘</b><p>一次查看全部采样点。建议优先使用，区分具体类别与待复核情形。</p></div>
    <div><span class="ft-over">02　/　05 PT</span><b>快速初筛</b><p>先看五点。分差不足且获准时，才补看后十点。初筛有漏判风险。</p></div>
    <div><span class="ft-over">03　/　A + B</span><b>事件对比</b><p>分别展示两条记录的证据。对比后请明确下一条要查询的编号。</p></div>
    </div></div>""")
    )


def research():
    heading("研究结果", "只读归档")
    st.html("""<div class="ft-kpis">
        <div><small>全窗命中 · 独立记录</small><b>26 / 33</b><small>Macro-F1　0.769</small></div>
        <div><small>按需补看 · 独立记录</small><b>24 / 33</b><small>285 个观测点</small></div>
        <div><small>本地规则 · 任务通过</small><b>72 / 72</b><small>中位耗时　267 ms</small></div>
        <div><small>DeepSeek · 任务通过</small><b>71 / 72</b><small>中位耗时　2,981 ms</small></div></div>""")
    with st.container(key="overview"):
        name = st.selectbox("图表", list(FIGURES), index=2)
        path = ROOT / "docs" / "figures" / (FIGURES[name] + ".svg")
        st.image(path.read_text(encoding="utf8"), width="stretch")
        st.caption(
            "分类与任务通过率是不同指标。24 道题重复三轮，不增加独立样本量。交互耗时来自 v0.5，未重新测量新版。"
        )
        st.caption(
            "v0.5 独立评测仅执行一次。样本少且设备独立性未知。未评估人工语义指标，未做 Windows 真机验收。"
        )


def evidence(item, windows):
    st.html(lane(item, windows))
    if len(windows) > 1:
        st.caption("先展示末窗判断。展开下方初筛证据可核对补看前的读数。")
    render_window(windows[-1])
    for w in windows[:-1]:
        with st.expander("回看初筛证据 · 前五点"):
            st.caption(f"读取 {w['read']}　分类 {w['classification']}")
            render_window(w, compact=True)


def render_window(w, compact=False):
    n = len(w["samples"])
    plot = trace(w["samples"])
    foot = f"采样序号 1–{n}　·　悬停查看同步读数。纵轴独立，单位未标注。"
    values = ""
    if pred := w["prediction"]:
        values = (
            '<div class="ft-scores"><div class="ft-brief"><b>模型得分</b>　未经概率校准</div>'
            + scores(pred)
            + f'<div class="ft-brief">{reasoning(pred, n)}</div></div>'
        )
    st.html(
        f'<div class="ft-split"><div class="ft-readings">{plot}<div class="ft-caption">{foot}</div></div>{values}</div>'
    )
    if not compact:
        with st.expander("通道统计与可见读数"):
            st.table(
                [
                    {"通道": k, "最小": v["min"], "最大": v["max"], "末减首": v["delta"]}
                    for k, v in w["summary"].items()
                ]
            )
            st.table(
                [
                    {"序号": i, **dict(zip(w["summary"], row, strict=True))}
                    for i, row in enumerate(w["samples"], 1)
                ]
            )


def show(v):
    answer = v["answer"]
    if answer and answer["assessments"]:
        cols = st.columns(len(answer["assessments"]))
        for i, item in enumerate(answer["assessments"]):
            with cols[i], st.container(key=f"evidence_{i}"):
                evidence(item, [w for w in v["windows"] if w["event"] == item["event_id"]])
    if answer:
        with st.container(key="overview"):
            summary = answer["summary"]
            if not answer["assessments"] or summary != answer["assessments"][0]["finding"]:
                st.html(f'<div class="ft-brief"><b>{escape(summary)}</b></div>')
            st.html(
                f'<div class="ft-brief"><b>适用边界　</b>{escape(answer["limitation"])}'
                f"<br><b>下一步　　</b>{escape(answer['next_step'])}</div>"
            )
    else:
        st.error(
            MESSAGES.get(
                v["status"], "请求未完成或证据核验未通过。请查看调用记录，简化问题后重试。"
            )
        )
    with st.expander(
        f"查看执行记录　·　{len(v['calls'])} 次工具执行　·　{v['processing_ms']:.0f} ms"
    ):
        st.caption(f"运行 {v['run_id']}　{v['time']}　调度 {v['source']}　状态 {v['status']}")
        st.text(v["user_input"])
        st.caption(f"{v['model_version']}　/　{v['policy_version']}")
        st.write(
            "提议顺序　"
            + (" → ".join(TOOLS.get(k, "未登记工具") for k in v["actions"]) or "无工具提议")
        )
        if v["calls"]:
            st.table(
                [
                    {
                        "执行": TOOLS.get(a["tool"], "拦截"),
                        "尝试": a["attempt"],
                        "结果": a["code"],
                        "证据": a["evidence_id"],
                        "毫秒": a["latency_ms"],
                    }
                    for a in v["calls"]
                ]
            )
        for w in v["windows"]:
            st.caption(
                f"{w['event']}　可见 {len(w['samples'])} 点　读取 {w['read']} 时新增 {w['fetched']} 点"
            )
        for c in v["cards"]:
            st.text(c["text"])
            st.caption(f"{c['id']}　{c['source']}　{c['version']}")
        st.caption(
            "回答核验　"
            + (" → ".join("通过" if ok else "未通过" for ok in v["drafts"]) or "未产生回答")
        )
        st.caption(
            "程序核验只检查证据与结构。耗时不含浏览器渲染。导出的 JSON 排除问答原文、原始读数和窗口引用。"
        )
        st.download_button(
            "导出本轮执行记录",
            json.dumps(audit_receipt(v), ensure_ascii=False, indent=2),
            f"trace-{v['run_id']}.json",
            mime="application/json",
            on_click="ignore",
        )


def controls(events):
    actions = ["完整复盘", "快速初筛", "只看前五点", "先初筛再确认", "分级规则", "续接上条"]
    if len(events) > 1:
        actions.insert(2, "事件对比")
    action = st.selectbox("复盘方式", actions, key="intent")
    a = st.selectbox("事件 A", events, key="event_a", disabled=action in actions[-2:])
    b = None
    if action == "事件对比":
        b = st.selectbox("事件 B", [e for e in events if e != a], key="event_b")
    return {
        "完整复盘": f"请用全部记录复盘 {a}。",
        "快速初筛": f"快速初筛 {a}，必要时补看。",
        "只看前五点": f"只看 {a} 前五点是否齐全，不用判断类别。",
        "先初筛再确认": f"先给 {a} 前五点做初筛，等我确认。",
        "分级规则": "分级规则和补看门槛是什么？",
        "续接上条": "补全刚才那条。",
        "事件对比": f"对比 {a} 与 {b} 的完整记录。",
    }[action]


def main():
    st.set_page_config(page_title="力迹 · ForceTrace", layout="wide", initial_sidebar_state="auto")
    st.html(Path(__file__).parent / "forcetrace/workbench/theme.css")
    if "epoch" not in state:
        clear()
    if "runtime" in state and monotonic() - state.runtime.last_seen >= TTL:
        clear()
        st.info("上次请求已超过 15 分钟，已清除会话。请重新选择记录。")
    with st.sidebar:
        st.html(
            pictures(f"""<div class="ft-brand">
        <svg viewBox="0 0 40 40"><rect width="40" height="40" rx="11" fill="#1558da"/>
        <path d="M5 21H11L15 12L20 30L25 8L29 21H35" stroke="#fff" fill="none" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
        <div><strong>力迹 ForceTrace</strong><small>WORKBENCH　{VERSION}</small></div></div>""")
        )
        tab = st.segmented_control(
            "视图",
            ["事件复盘", "研究结果"],
            default="事件复盘",
            required=True,
            width="stretch",
            label_visibility="collapsed",
            on_change=clear,
        )
    if tab == "研究结果":
        research()
        return
    payloads = []
    with st.sidebar:
        choice = st.selectbox("数据来源", list(MODES), key="mode", on_change=clear)
        mode = MODES[choice]
        if mode == "local":
            files = st.file_uploader(
                "本地 CSV · 1 至 2 条",
                type=["csv"],
                accept_multiple_files=True,
                key=f"csv_{state.epoch}",
                max_upload_size=1,
            )
            st.caption(
                "每份 15 行整数，表头 Fx,Fy,Fz,Tx,Ty,Tz。最多 4 KiB。按上传顺序编号 EX01、EX02。"
            )
            st.download_button(
                "下载合成 CSV 样例",
                (ROOT / "examples/workbench/synthetic.csv").read_bytes(),
                "synthetic.csv",
                mime="text/csv",
                on_click="ignore",
            )
            if len(files) <= 2 and all(f.size <= MAX_BYTES for f in files):
                payloads = [f.getvalue() for f in files]
            new_id = tuple(f.file_id for f in files)
            if new_id != state.get("source_id"):
                for key in ("runtime", "history", "view", "intent", "event_a", "event_b"):
                    state.pop(key, None)
                state.source_id = new_id
                state.csv_change = state.get("csv_change", 0) + 1
            if files and not payloads:
                st.error("仅支持 1 至 2 份 CSV，每份最多 4 KiB。")
        online = (
            st.toggle("使用大模型调度", key="online", on_change=clear) if mode != "local" else False
        )
        st.button("清空会话", width="stretch", on_click=clear)
    backend = None
    if online:
        try:
            backend = planner(True)
        except ValueError:
            st.error("未配置可用接口。关闭「使用大模型调度」即可继续离线复盘。")
            st.info(
                "如已在本机 .env 配置接口，请停止服务，在项目目录用下列命令重启。请勿在页面输入密钥。"
            )
            st.code("uv run --locked --env-file .env streamlit run workbench.py", language="bash")
            return
    status = (
        ("本地模型调度" if backend.config.local else "DeepSeek · 按调用计费")
        if online
        else "本地规则 · 离线"
    )
    heading("告警复盘工作台", status, online)
    title, detail = INFO[mode]
    st.html(
        f'<div class="ft-strip"><span class="ft-tag">{title}</span><b>{choice.split(" · ")[1]}</b>{detail}</div>'
    )
    if online:
        st.text(f"已选调度模型　{backend.config.model}")
        st.warning("提交后，脱敏问题和必要证据会发送给所选接口。不要填写个人信息、令牌或其他秘密。")
    if mode == "local" and not payloads:
        st.info("请从侧栏选择 1 至 2 份 CSV。导入时校验全表，查询与绘图只使用本轮授权窗口。")
        return
    if "runtime" not in state:
        try:
            state.runtime = open_session(mode, payloads)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            st.error(
                "数据或模型校验失败。请检查 CSV 的列序、行数与整数范围，或在锁定环境中重新准备本地模型。"
            )
            st.code("uv run --locked python -m forcetrace.workbench.prepare", language="shell")
            return
        state.history = []
    with st.sidebar:
        events = sorted(
            state.runtime.store.allowed,
            key=lambda e: (e not in ("E7K2", "E2M6", "E4N8", "E5T4"), e != "E7K2", e),
        )
        query = controls(events)
        st.caption("侧栏用于填入示例，提交以问题框为准。切换来源、调度或视图会清空会话。")
    with st.form("request", border=False):
        left, right = st.columns([5, 1], vertical_alignment="bottom")
        text = left.text_input(
            "复盘问题",
            value=query,
            max_chars=800,
            key=f"question_{state.epoch}_{state.get('csv_change', 0)}_{query}",
            label_visibility="collapsed",
            placeholder="输入事件编号或资料问题",
        )
        submit = right.form_submit_button("开始复盘", type="primary", width="stretch")
    if submit and text.strip():
        with st.spinner("正在读取获准证据并核验回答…"):
            v = ask(state.runtime, text, backend)
        state.history = [v, *state.history[:7]]
    elif submit:
        st.warning("请输入问题。")
    if not state.history:
        welcome()
    else:
        entries = {}
        for i, view in enumerate(state.history):
            prefix = "本轮" if i == 0 else f"前 {i} 轮"
            status_text = "程序核验通过" if view["status"] == "verified" else "请检查状态"
            entries[f"{prefix}  ·  {view['user_input'][:56]}  ·  {status_text}"] = view
        selected = st.selectbox(
            "会话历史",
            list(entries),
            key=f"history_{state.history[0]['run_id']}",
            label_visibility="collapsed",
        )
        if entries[selected] is not state.history[0]:
            st.info("这是只读历史。新问题仍按最近一次请求确定续接范围。")
        show(entries[selected])
    st.caption(
        "仅供检测后离线研究，不能用于预测故障或决定复机。会话仅保留最近 8 次结果，空闲 15 分钟后再次操作时清除。"
    )


main()
