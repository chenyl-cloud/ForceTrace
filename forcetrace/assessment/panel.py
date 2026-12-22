"""Bound to scheduled submissions only. Compiled after the locked presentation functions."""

import os
import secrets
import sys

from forcetrace.agent import run
from forcetrace.assessment.runtime import Store, read, schedule
from forcetrace.backend import DEEPSEEK_ENDPOINTS, Backend, Config
from forcetrace.contracts import ROOT
from forcetrace.rules import Rules
from forcetrace.session import Session


def render(st, present):
    if not secrets.compare_digest(st.query_params.get("access", ""), os.environ["FT_ACCESS"]):
        st.stop()
    if any(
        name in sys.modules
        for name in [
            "forcetrace.scoring",
            "forcetrace.assessment.analysis",
            "forcetrace.assessment.study",
            "forcetrace.prepare",
            "forcetrace.research",
        ]
    ):
        raise RuntimeError("Unexpected import")
    arm = os.environ["FT_ARM"]
    output = ROOT / "runs" / arm
    state = st.session_state
    if "queue" not in state:
        questions = read(ROOT / "questions.json")
        state.questions = questions
        state.queue = schedule(questions, output)
        state.stores = {k: Store(ROOT, k) for k in (False, True)}
        state.client = Rules()
        if arm == "deepseek":
            cfg = Config.from_env()
            if cfg.model != "deepseek-flash" or cfg.base_url not in DEEPSEEK_ENDPOINTS:
                raise ValueError("Unexpected backend")
            state.client = Backend(cfg)
        run(
            Session(state.stores[False]),
            Rules(),
            "介绍采集信号的来源",
            directory=output / "warmup",
            task_id="warmup",
        )
        state.step = 0
    st.title("力迹 · 复盘评测")
    if state.step < len(state.queue):
        r, i, j = state.queue[state.step]
        entry = state.questions[i]
        text = entry["turns"][j]
        st.caption("按预先登记的次序提交，逐题重置会话。")
        if st.button("提交复盘", key=f"submit_{state.step}"):
            slot = output / f"{r}-{i}-{j}"
            slot.mkdir(exist_ok=False)
            if j == 0:
                state.session = Session(state.stores[entry["fixture"]])
            state.last = run(
                state.session,
                state.client,
                text,
                directory=slot,
                task_id="assessment",
                timeout_once=j == 0 and entry["timeout_once"],
            )
            state.step += 1
            st.rerun()
    else:
        st.text("本批已结束")
    if "last" in state:
        live = state.last
        present(
            live.record,
            [(w.read, w.samples, w.prediction) for w in live.turn.windows],
            live.turn.cards,
        )
        st.html(f'<div data-finished="{live.record["run_id"]}"></div>')


if __name__ == "__main__":
    render(globals()["st"], globals()["present"])
