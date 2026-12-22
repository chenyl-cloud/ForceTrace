"""Recompute the archived v0.2 development evidence offline. No API or holdout access."""

import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .agent import CONTRACT_HASH, PROMPT, compact
from .contracts import ROOT
from .scope import resolve
from .session import CARDS
from .smoke import CASES, PAGE_CASES, assess
from .storage import Development, summarize
from .verifier import require


def check_backend(record):
    for call in record["provider_calls"]:
        require(
            call["status"] == 200
            and call["model"] == "deepseek-flash"
            and call["response_format"] == "json_object"
            and call["thinking"] == "disabled"
            and call["max_tokens"] == 900,
            "模型响应或参数与归档批次不一致",
        )
        usage = call["usage"]
        require(
            usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
            and usage["prompt_cache_hit_tokens"] + usage["prompt_cache_miss_tokens"]
            == usage["prompt_tokens"],
            "请求用量不一致",
        )


def recompute(store, turns, counts):
    """Re-read allowed numeric ranges only. D5's isolated note is checked by assess()."""
    previous, prefix = None, None
    for turn in turns:
        scope = resolve(turn["user_input"], store.allowed, previous)
        require(json.loads(compact(asdict(scope))) == turn["scope"], "授权范围无法重现")
        previous = scope
        samples = None
        for call in turn["calls"]:
            counts["retries"] += int(call["source"] == "executor_retry")
            if not call["success"]:
                continue
            data = call["output_summary"]
            if call["tool"] == "lookup_card":
                counts["cards"] += 1
            elif call["tool"] == "read_window":
                first = 6 if scope.followup else 1
                samples = store.fetch(data["event_id"], first, data["points"])
                require(len(samples) == data["fetched_points"], "增量读取不符")
                if scope.followup:
                    require(prefix is not None, "缺少可补全的前缀")
                    samples = np.vstack((prefix, samples))
                prefix = samples if len(samples) == 5 else None
                require(summarize(samples) == data["summary"], "重算的六通道观测值不符")
                counts["windows"] += 1
            elif call["tool"] == "classify_window":
                require(samples is not None, "分类前缺少读取证据")
                expected = store.predict(samples)
                require(
                    data["model_version"] == f"{store.model_version}-w{len(samples)}"
                    and all(abs(data["scores"][k] - v) <= 1e-9 for k, v in expected.items()),
                    "重训模型的版本或五类得分不符",
                )
                counts["predictions"] += 1


def audit(store, groups):
    expected = {(False, case, i) for case in CASES for i in (1, 2)}
    expected.update((True, case, 1) for case in PAGE_CASES)
    profile = {
        "source": "llm_remote",
        "requested_model": "deepseek-flash",
        "temperature": 0,
        "prompt_sha256": sha256(PROMPT.encode()).hexdigest(),
        "contracts_sha256": CONTRACT_HASH,
        "cards_sha256": sha256(compact(CARDS).encode()).hexdigest(),
        "model_version": store.model_version,
    }
    sessions, runs, turn_ids = set(), set(), set()
    databases = {}
    counts = Counter()
    for group in groups:
        check, turns = group["check"], group["turns"]
        key = (check["page"], check["case"], check["iteration"])
        require(
            key in expected and check["passed"] is True and not check["issues"],
            f"缺项、重复或失败 · {key}",
        )
        expected.remove(key)
        issues = assess(check["case"], turns)
        require(not issues, f"{key} · {issues}")
        require([r["run_id"] for r in turns] == check["run_ids"], "运行编号错绑")
        session = turns[0]["session_id"]
        require(session and session not in sessions, "独立任务复用了会话")
        sessions.add(session)
        counts["pages" if check["page"] else "cases"] += 1
        for r in turns:
            require(
                all(r.get(k) == v for k, v in profile.items()), "模型、提示、资料卡或协议版本不符"
            )
            require(r["run_id"] not in runs and r["turn_id"] not in turn_ids, "运行或轮次重复")
            require(
                databases.setdefault(r["fixture"], r["db_version"]) == r["db_version"],
                "批次中途更换数据源",
            )
            runs.add(r["run_id"])
            turn_ids.add(r["turn_id"])
            check_backend(r)
            require(r["drafts"][-1]["valid"] is True, "缺少核验通过的草稿")
            counts["first_pass"] += int(len(r["drafts"]) == 1)
            counts["requests"] += len(r["provider_calls"])
            counts["turns"] += 1
        recompute(store, turns, counts)
    require(not expected, f"缺少验收项 · {expected}")
    require(databases[True] != databases[False], "隔离测试与普通运行必须使用不同的库")
    return dict(counts)


if __name__ == "__main__":
    from .prepare import build

    archive = ROOT / "examples/deepseek_v02"
    groups = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(archive.glob("*.json"))]
    with TemporaryDirectory() as path:
        build(Path(path))
        result = audit(Development(Path(path)), groups)
        print("v0.2 开发轨迹离线复核通过", result)
        print("仅重算本地观测和分类，未调用 API，未重新渲染页面，未评测保留集。")
