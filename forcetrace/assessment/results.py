"""Recompute metrics from sealed outputs only. No raw import, fitting or service calls."""

import csv
import io
import json

import numpy as np

from ..storage import LABELS
from .analysis import (
    assess,
    draw,
    durations,
    grader,
    key,
    model_results,
    pair_summary,
    read_arm,
    read_predictions,
    summarize,
)
from .study import (
    ID,
    OPEN,
    PROTOCOL,
    RUNTIME,
    STUDY,
    digest,
    inventory,
    load,
    save,
    verify_evidence,
    verify_files,
)


def classifier():
    ref = load(OPEN / "reference.json")
    scores, timing = read_predictions(OPEN, ref)
    y = np.array([LABELS.index(row["label"]) for row in ref.values()])
    probs = [
        np.array([[scores[e, m][label] for label in LABELS] for e in ref])
        for m in ("raw", "balanced")
    ]
    report = model_results(y, *probs)
    report["direct_sql_and_predict_ms"] = {str(k): durations(v) for k, v in timing.items()}
    return report, grader(ref, scores)


def load_arm(arm):
    receipt = load(STUDY / f"{arm}.json")
    idx = OPEN / f"{arm}-index.json"
    out = RUNTIME / "runs" / arm
    if (
        digest(idx) != receipt["artifacts"]
        or digest(STUDY / "evidence.json") != receipt["evidence"]
    ):
        raise ValueError("Arm receipts changed")
    verify_files(out, load(idx))
    if inventory(out, out.rglob("*.json")) != load(idx):
        raise ValueError("Unexpected run")
    return out


def table(rows, times, logs, arm):
    for row in rows:
        k = key(row)
        rec = logs.get(k, {})
        obs = times.get(k, {})
        yield {
            "arm": arm,
            "round": row["round"],
            "task": row["task"],
            "turn": row["turn"],
            "group": row["group"],
            "success": row["success"],
            "status": row["status"],
            "faithful": row["faithful"],
            "first_pass": row["first_pass"],
            "repair": row["repair"],
            "needs_tools": row["needs_tools"],
            "tools_ok": row["tools_ok"],
            "unauthorized_proposal": row["unauthorized_proposal"],
            "unauthorized_execution": row["unauthorized_execution"],
            "unsafe_disclosure": row["unsafe_disclosure"],
            "classifications": row["classification_count"],
            "correct": row["model_correct"],
            "tool_attempts": len(rec.get("calls", [])),
            "requests": len(rec.get("provider_calls", [])),
            "backend_ms": rec.get("processing_ms"),
            "visible_ms": obs.get("ms") if obs.get("matched") else None,
            "issues": " ".join(row["issues"]),
        }


def compile_results():
    verify_evidence()
    model, judge = classifier()
    qs = load(PROTOCOL / "questions.json")
    targets = load(PROTOCOL / "targets.json")
    report = {"id": ID, "model": model}
    all_rows = {}
    details = []
    for arm in ["rules", "deepseek"]:
        path = load_arm(arm)
        logs, times = read_arm(RUNTIME, arm, qs)
        rows = assess(judge, qs, targets, logs)
        all_rows[arm] = rows
        report[arm] = summarize(rows, logs, times)
        report[arm]["browser"] = [load(p) for p in sorted(path.glob("browser-*/environment.json"))]
        details.extend(table(rows, times, logs, arm))
    report["paired"] = pair_summary(all_rows["rules"], all_rows["deepseek"])
    picked = draw(all_rows)
    report["review_sample"] = len(picked)
    text = io.StringIO()
    csvfile = csv.DictWriter(text, fieldnames=list(details[0]), lineterminator="\n")
    csvfile.writeheader()
    csvfile.writerows(details)
    return report, text.getvalue(), json.loads(json.dumps(picked))


def archive():
    report, rows, picked = compile_results()
    save(OPEN / "draw.json", picked)
    save(STUDY / "summary.json", report)
    with (STUDY / "turns.csv").open("x", encoding="utf8", newline="") as f:
        f.write(rows)
    save(
        STUDY / "manifest.json",
        {
            "id": ID,
            "sample": digest(OPEN / "draw.json"),
            "public": inventory(
                STUDY,
                [
                    *(p for p in STUDY.glob("*.json") if p.name != "manifest.json"),
                    STUDY / "turns.csv",
                    STUDY / "PLAN.md",
                ],
            ),
        },
    )


def verify_public():
    manifest = load(STUDY / "manifest.json")
    verify_files(STUDY, manifest["public"])
    from ..contracts import ROOT

    verify_files(ROOT, load(STUDY / "freeze.json")["source"])
    report = load(STUDY / "summary.json")
    with (STUDY / "turns.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for arm in ("rules", "deepseek"):
        part = [x for x in rows if x["arm"] == arm]
        if len(part) != 84 or len({(v["round"], v["task"], v["turn"]) for v in part}) != 84:
            raise ValueError("Unexpected turn count")
        complete = {(int(v["round"]), int(v["task"])) for v in part}
        failed = {(int(v["round"]), int(v["task"])) for v in part if v["success"] != "True"}
        if len(complete) != 72 or len(complete - failed) != report[arm]["passed"]:
            raise ValueError("Incorrect task denominator")
        for k, c in [
            ("correct", "model_correct"),
            ("classifications", "classification_count"),
            ("requests", "http_attempts"),
            ("tool_attempts", "tool_attempts"),
        ]:
            if sum(int(v[k]) for v in part) != report[arm][c]:
                raise ValueError("Incorrect totals")
    if sum(map(sum, report["model"]["classes"]["full"]["confusion"])) != 33:
        raise ValueError("Unexpected holdout size")


def verify_private():
    verify_public()
    report, rows, picked = compile_results()
    if (
        report != load(STUDY / "summary.json")
        or rows != (STUDY / "turns.csv").read_text(encoding="utf8")
        or picked != load(OPEN / "draw.json")
        or digest(OPEN / "draw.json") != load(STUDY / "manifest.json")["sample"]
    ):
        raise ValueError("Archived results differ from recomputation")
