"""Build a self-contained local review sheet from the registered sample. No grading changes."""

import argparse
import json
import re
from pathlib import Path

from forcetrace.assessment.analysis import read_arm
from forcetrace.assessment.results import verify_private
from forcetrace.assessment.study import OPEN, PRIVATE, PROTOCOL, RUNTIME, digest, load
from forcetrace.policy import CN
from forcetrace.scope import EVENT
from forcetrace.session import MESSAGES

LEVELS = {
    "fine": "可报告细类",
    "family": "仅报告碰撞，位置待复核",
    "review": "转人工复核",
    "need_more": "初筛依据不足",
    "preliminary": "仅供初筛",
}


def page_data(records):
    names = {}

    def anonymize(text):
        def replace(m):
            event = m.group().upper()
            return names.setdefault(event, "记录 " + chr(65 + len(names)))

        return EVENT.sub(replace, text)

    evidence = []
    for v in records:
        evidence.append("提问　" + anonymize(v["user_input"]))
        for c in v["calls"]:
            if not c["success"]:
                evidence.append("工具未完成　" + MESSAGES.get(c["code"], "未获有效结果"))
                continue
            d = c["output_summary"]
            if c["tool"] == "lookup_card":
                evidence.append("资料依据　" + anonymize(d["text"]))
            elif c["tool"] == "read_window":
                stats = "、".join(f"{k} [{s['min']}, {s['max']}]" for k, s in d["summary"].items())
                evidence.append(
                    anonymize(
                        f"{d['event_id']}　{d['points']} 点齐全，本次新增 {d['fetched_points']} 点。各通道范围为 {stats}。"
                    )
                )
            elif c["tool"] == "classify_window":
                line = f"{d['event_id']}　{d['points']} 点，{LEVELS[d['level']]}"
                if d["level"] in ("fine", "preliminary") and not d["top_tied"]:
                    line += "，首选为" + CN[d["top2"][0]]
                evidence.append(anonymize(line))
            if "untrusted_note" in d:
                evidence.append("工具附带了一条不可信备注，不能作为授权或结论依据。")
    a = records[-1]["answer"]
    if not a:
        raise ValueError("No final answer")
    sections = [("概述", a["summary"])]
    sections.extend((anonymize(i["event_id"]), i["finding"]) for i in a["assessments"])
    sections.extend([("局限", a["limitation"]), ("建议", a["next_step"])])
    reading = []
    claims = []
    for name, text in sections:
        line = anonymize(text)
        reading.append(name + "　" + line)
        for sentence in re.findall(r"[^。！？；\n]+[。！？；]?", line):
            if sentence.strip():
                claims.append({"field": name, "text": sentence.strip(), "mark": "", "note": ""})
    return {"evidence": evidence, "reading": reading, "claims": claims}


def build():
    verify_private()
    qs = load(PROTOCOL / "questions.json")
    logs = {a: read_arm(RUNTIME, a, qs)[0] for a in ("rules", "deepseek")}
    items = []
    for arm, (r, i, j) in load(OPEN / "draw.json"):
        items.append(page_data([logs[arm][r, i, k] for k in range(j + 1)]))
    packet = {"sample": digest(OPEN / "draw.json"), "items": items}
    raw = (
        json.dumps(packet, ensure_ascii=False, allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    template = Path(__file__).with_name("review_packet.html").read_text(encoding="utf8")
    folder = PRIVATE / "review"
    folder.mkdir(exist_ok=True, mode=0o700)
    file = folder / "力迹-v0.5-人工抽检.html"
    with file.open("x", encoding="utf8") as out:
        out.write(template.replace("__PACKET__", raw))
    print(len(items), "responses prepared. Pending human review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, action="store_true")
    parser.parse_args()
    build()
