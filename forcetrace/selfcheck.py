"""Recheck saved development traces offline without opening a network connection or a scored case."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .contracts import ROOT
from .smoke import assess
from .storage import Development, summarize


def replay(store: Development, case: str, *, second=False):
    """Recompute one saved window. No live session, new trace or model server."""
    if case not in ("D2", "D3"):
        raise ValueError("无此离线开发样例")
    suffix = "_2" if second else ""
    path = ROOT / "examples" / f"dev_{case.lower()}{suffix}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    issues = assess(case, [record])
    if issues:
        raise ValueError(f"{path.name} · {issues}")
    window = record["calls"][0]["output_summary"]
    x = store.fetch(window["event_id"], 1, window["points"])
    if summarize(x) != window["summary"]:
        raise ValueError(f"{path.name} · 窗口统计量不符")
    if case == "D3":
        pred = record["calls"][1]["output_summary"]
        actual = store.predict(x)
        if pred["model_version"] != store.model_version + "-w15" or any(
            abs(actual[k] - pred["scores"][k]) > 1e-9 for k in actual
        ):
            raise ValueError(f"{path.name} · 模型版本或五类得分不同，请记录平台及版本")
    return record, x


def recheck(store: Development):
    counts = {"traces": 0, "windows": 0, "predictions": 0}
    for case in ("D2", "D3"):
        for second in (False, True):
            record, _ = replay(store, case, second=second)
            counts["traces"] += 1
            for call in record["calls"]:
                counts["windows"] += int(call["tool"] == "read_window")
                counts["predictions"] += int(call["tool"] == "classify_window")
    return counts


if __name__ == "__main__":
    from .prepare import build

    with TemporaryDirectory() as directory:
        build(Path(directory))
        print("本地重训与脱敏日志复核通过", recheck(Development(Path(directory))))
        print("离线复核 · 未调用大模型，未评测保留集。")
