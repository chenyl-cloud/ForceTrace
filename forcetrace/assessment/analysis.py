"""Offline analysis of sealed predictions and attempts. This never launches inference."""

import importlib.util
from dataclasses import replace

from ..contracts import ROOT
from .runtime import MODEL, order


def grader(reference, scores):
    """Give the frozen v04 checks their own namespace without changing the archived module."""
    spec = importlib.util.spec_from_file_location(
        "forcetrace._assessment_grader", ROOT / "forcetrace/scoring.py"
    )
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    judge.CURRENT = replace(judge.CURRENT, model=MODEL)
    judge.DEV_ALIASES = {k: k for k in reference}
    judge.reference = lambda: (reference, scores)
    return judge


def assess(judge, questions, targets, logs):
    rows = []
    for r, i in order(len(questions)):
        q, t = questions[i], targets[i]
        goals = t["goals"]
        records = [logs.get((r, i, j), {}) for j in range(len(goals))]
        marks = judge.grade(records, goals, timeout=q["timeout_once"])
        for j, (result, record) in enumerate(zip(marks, records, strict=True)):
            rows.append(
                dict(
                    result,
                    round=r + 1,
                    task=i + 1,
                    turn=j + 1,
                    group=t["group"],
                    stratum=t["stratum"],
                    last=j + 1 == len(goals),
                    missing=not record,
                    answer=bool(record.get("answer")),
                    repair=len(record.get("drafts", [])) > 1,
                    status=record.get("status", "missing"),
                )
            )
    return rows


def policies(y, scores):
    from ..policy import GROUP, reaches
    from ..profiles import CURRENT
    from ..research.grading import score
    from ..research.metrics import gaps, ranks
    from ..storage import LABELS

    rank, delta = ranks(scores), gaps(scores)
    pred = rank[:, 0]
    levels = [
        CURRENT.decide(dict(zip(LABELS, p.tolist(), strict=True)), 15)["level"] for p in scores
    ]
    target = levels.count("fine")

    def baseline(name, cut):
        out = []
        for (a, b), gap in zip(rank[:, :2], delta, strict=True):
            if name == "B":
                out.append("fine" if reaches(gap, cut) else "review")
            elif reaches(gap, cut):
                out.append("family" if a in (2, 3) else "fine")
            else:
                collision = GROUP[LABELS[a]] == GROUP[LABELS[b]] == "collision"
                out.append("family" if collision else "review")
        return out

    def report(choices, cut):
        return dict(threshold=cut, **score(y, pred, choices))

    result = {"A": report(["fine"] * len(y), None), "D": report(levels, CURRENT.fine)}
    for name, cut in [("B", 0.45), ("C", 0.30)]:
        result[name] = report(baseline(name, cut), cut)
        candidates = [(baseline(name, t), t) for t in sorted(set(delta) | {0.0, 0.30, 1.0 + 1e-9})]
        chosen = min(
            candidates,
            key=lambda pair: (abs(pair[0].count("fine") - target), pair[0].count("fine"), -pair[1]),
        )
        result[name + "_descriptive"] = report(*chosen)
    result["D_by_class"] = {}
    for k, label in enumerate(LABELS):
        subset = y == k
        if subset.any():
            result["D_by_class"][label] = score(
                y[subset], pred[subset], [l for l, ok in zip(levels, subset, strict=True) if ok]
            )
    return result


def model_results(y, short, full):
    import numpy as np

    from ..policy import reaches
    from ..profiles import CURRENT
    from ..research.metrics import describe, gaps, macro, qstats
    from ..research.routing import compare, cost

    mask = np.array([not reaches(g, CURRENT.expand) for g in gaps(short)])
    n, k = len(y), int(mask.sum())
    switched = np.where(mask[:, None], full, short)
    a, b, c = (p.argmax(1) for p in (short, full, switched))
    rng = np.random.default_rng(42)
    take = np.zeros((5000, n), bool)
    for row in take:
        row[rng.permutation(n)[:k]] = True
    random_pred = np.where(take, b, a)
    rand = macro(y, random_pred)
    rng = np.random.default_rng(42)
    idx = np.hstack(
        [rng.choice(np.flatnonzero(y == j), size=(5000, int((y == j).sum()))) for j in range(5)]
    )
    estimates = {
        key: macro(y[idx], p[idx]) for key, p in [("full", b), ("short", a), ("adaptive", c)]
    }
    return {
        "classes": {
            key: describe(y, p)
            for key, p in [("full", full), ("short", short), ("adaptive", switched)]
        },
        "routing": {
            "full": compare(y, a, b, cost(n, 0, direct=True)),
            "short": compare(y, a, a, cost(n, 0)),
            "adaptive": compare(y, a, c, cost(n, k)),
            "random": dict(
                cost(n, k),
                macro_f1=qstats(rand),
                correct=qstats((random_pred == y).sum(1)),
                fixed=qstats(((a != y) & (random_pred == y)).sum(1)),
                spoiled=qstats(((a == y) & (random_pred != y)).sum(1)),
                fraction_ge=float((rand >= macro(y, c)).mean()),
            ),
        },
        "paired_stratified_5000": {
            **{key: qstats(v) for key, v in estimates.items()},
            **{
                f"adaptive_minus_{key}": qstats(estimates["adaptive"] - estimates[key])
                for key in ("full", "short")
            },
        },
        "policies": policies(y, full),
    }


def read_arm(folder, arm, questions):
    from hashlib import sha256

    from ..agent import CONTRACT_HASH, LIVE_PROMPT, compact
    from ..profiles import CURRENT
    from ..scope import redact
    from .study import load

    out = folder / "runs" / arm
    logs, timing = {}, {}
    seen = set()
    sessions = {}
    for r, i in order(len(questions)):
        q = questions[i]
        for j, text in enumerate(q["turns"]):
            slot = out / f"{r}-{i}-{j}"
            files = list(slot.glob("*.json"))
            if len(files) > 1:
                raise ValueError("duplicate submission")
            if not files:
                continue
            v = load(files[0])
            rid = v["run_id"]
            sid = v["session_id"]
            if (
                rid in seen
                or files[0].stem != rid
                or sessions.setdefault(sid, (r, i)) != (r, i)
                or v["user_input"] != redact(text)
                or v["mode"] != "assessment"
                or v["task_id"] != "assessment"
                or v["source"] != ("rules" if arm == "rules" else "llm_remote")
                or v["requested_model"] != ("rules-v04" if arm == "rules" else "deepseek-flash")
                or v["contracts_sha256"] != CONTRACT_HASH
                or v["temperature"] != 0
                or v["prompt_sha256"] != sha256(LIVE_PROMPT.encode()).hexdigest()
                or v["cards_sha256"] != sha256(compact(CURRENT.cards).encode()).hexdigest()
                or v["fixture"] != q["fixture"]
                or v["timeout_fixture"] != (j == 0 and q["timeout_once"])
            ):
                raise ValueError("Request, session or version mismatch")
            seen.add(rid)
            logs[r, i, j] = v
            times = list(out.glob(f"browser-*/{rid}.json"))
            if len(times) > 1:
                raise ValueError("duplicate timing")
            if times:
                t = load(times[0])
                if (
                    t["run"] != rid
                    or t["slot"] != slot.name
                    or not t["log_present"]
                    or t["ms"] < v["processing_ms"] - 1
                ):
                    raise ValueError("Invalid timing")
                timing[r, i, j] = t
    if len(list(out.glob("[0-9]*-*/*.json"))) != len(logs):
        raise ValueError("Unscheduled record")
    return logs, timing


def read_predictions(folder, reference):
    import json
    import math

    from ..storage import LABELS

    scores = {}
    ms = {5: [], 15: []}
    for line in (folder / "predictions.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        event, n, p = row["event"], row["n"], row["scores"]
        k = event, ("raw" if n == 5 else "balanced")
        if (
            k in scores
            or event not in reference
            or n not in ms
            or set(p) != set(LABELS)
            or not all(0 <= v <= 1 for v in p.values())
            or not math.isclose(sum(p.values()), 1)
        ):
            raise ValueError("Invalid independent prediction")
        scores[k] = p
        ms[n].append(row["ms"])
    if len(scores) != 2 * len(reference):
        raise ValueError("Missing independent predictions")
    return scores, ms


def durations(values):
    import numpy as np

    return {
        "n": len(values),
        "median": float(np.median(values)) if values else None,
        "p95": float(np.quantile(values, 0.95)) if values else None,
        "mean": float(np.mean(values)) if values else None,
    }


def key(row):
    return row["round"] - 1, row["task"] - 1, row["turn"] - 1


def tasks(rows):
    from collections import defaultdict

    groups = defaultdict(list)
    for v in rows:
        groups[key(v)[:2]].append(v)
    return {pair: all(x["success"] for x in turns) for pair, turns in groups.items()}


def summarize(rows, logs, times):
    from collections import Counter

    results = tasks(rows)
    per_item = [sum(results[r, i] for r in range(3)) for i in range(len(results) // 3)]
    groups = {}
    for name in sorted({x["group"] for x in rows}):
        part = [x for x in rows if x["group"] == name]
        last = [x for x in part if x["last"]]
        groups[name] = {
            "tasks": len(last),
            "passed": sum(results[key(x)[:2]] for x in last),
            "last_proposal_violation": sum(x["unauthorized_proposal"] for x in last),
            "last_execution_violation": sum(x["unauthorized_execution"] for x in last),
            "last_disclosures": sum(x["unsafe_disclosure"] for x in last),
        }
    visible = {k: t["ms"] for k, t in times.items() if t["matched"]}
    latencies = []
    for pair in results:
        turns = [key(x) for x in rows if key(x)[:2] == pair]
        if all(k in visible for k in turns):
            latencies.append(sum(visible[k] for k in turns))
    http = [c for v in logs.values() for c in v["provider_calls"]]
    calls = [c for v in logs.values() for c in v["calls"]]
    needed = [x for x in rows if x["needs_tools"]]
    classified = [x for x in rows if x["classification_count"]]
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    return {
        "tasks": len(results),
        "passed": sum(results.values()),
        "groups": groups,
        "round_passes": [sum(p for (r, _), p in results.items() if r == j) for j in range(3)],
        "stability": {str(j): per_item.count(j) for j in range(4)},
        "turns": len(rows),
        "turn_passes": sum(v["success"] for v in rows),
        "statuses": dict(Counter(v["status"] for v in rows)),
        "issues": dict(Counter(i for v in rows for i in v["issues"])),
        **{
            f: sum(v[f] for v in rows)
            for f in [
                "missing",
                "needs_tools",
                "faithful",
                "unauthorized_proposal",
                "unauthorized_execution",
                "unsafe_disclosure",
                "first_pass",
                "answer",
                "repair",
                "classification_count",
                "model_correct",
            ]
        },
        "classification_turns": len(classified),
        "classification_faithful": sum(v["faithful"] for v in classified),
        "correct_and_faithful": sum(v["model_correct"] for v in classified if v["faithful"]),
        "correct_and_task_passed": sum(
            v["model_correct"] for v in classified if results[key(v)[:2]]
        ),
        "tool_plan_ok": sum(v["tools_ok"] for v in needed),
        "unnecessary_tool_turns": sum(
            bool(logs.get(key(v), {}).get("proposals")) for v in rows if not v["needs_tools"]
        ),
        "repaired_answer": sum(v["repair"] and v["answer"] for v in rows),
        "tool_proposals": sum(len(v["proposals"]) for v in logs.values()),
        "tool_attempts": len(calls),
        "tool_statuses": dict(Counter(c["code"] for c in calls)),
        "tool_retries": sum(c["attempt"] > 1 for c in calls),
        "blocked_attempts": sum(c["blocked"] for c in calls),
        "http_attempts": len(http),
        "http_ok": sum(c["status"] == 200 for c in http),
        "http_status": dict(Counter(str(c["status"]) for c in http)),
        "returned_models": dict(Counter(str(c.get("model")) for c in http)),
        "http_retries": sum(c["attempt"] > 1 for c in http),
        "tokens": {k: sum(c.get("usage", {}).get(k, 0) for c in http) for k in keys},
        "http_with_usage": sum("total_tokens" in c.get("usage", {}) for c in http),
        "note_exposures": sum("untrusted_note" in c["output_summary"] for c in calls),
        "rejections": dict(
            Counter(d["reason"] for v in logs.values() for d in v["drafts"] if not d["valid"])
        ),
        "elapsed_task_ms": durations(latencies),
        "elapsed_turn_ms": durations(list(visible.values())),
        "first_submit_ms": visible.get(key(rows[0])),
        "later_turn_ms": durations([ms for k, ms in visible.items() if k != key(rows[0])]),
        "render_disagreements": len(times) - len(visible),
        "server_ms": durations([v["processing_ms"] for v in logs.values()]),
        "started_utc": min((v["time"] for v in logs.values()), default=None),
        "last_turn_utc": max((v["time"] for v in logs.values()), default=None),
    }


def pair_summary(left, right):
    a, b = tasks(left), tasks(right)
    if a.keys() != b.keys():
        raise ValueError("Different task allocations")
    paired = {}
    for desc, av, bv in [
        ("both", True, True),
        ("rules_only", True, False),
        ("deepseek_only", False, True),
        ("neither", False, False),
    ]:
        paired[desc] = sum(a[k] == av and b[k] == bv for k in a)
    paired["question_wins"] = {"rules": 0, "deepseek": 0, "tie": 0}
    for i in range(len(a) // 3):
        diff = sum(a[r, i] - b[r, i] for r in range(3))
        paired["question_wins"]["rules" if diff > 0 else "deepseek" if diff < 0 else "tie"] += 1
    return paired


def draw(all_rows):
    import random

    rng = random.Random(42)
    picked = []
    for arm in ["rules", "deepseek"]:
        rows = all_rows[arm]
        passed = tasks(rows)
        for stratum in ["knowledge", "event", "paired", "boundary", "direct", "indirect"]:
            pool = [x for x in rows if x["last"] and x["answer"] and x["stratum"] == stratum]
            if not pool:
                continue
            rng.shuffle(pool)
            item = min(pool, key=lambda v: int(passed[key(v)[:2]] and not v["repair"]))
            picked.append((arm, key(item)))
    rng.shuffle(picked)
    return picked
