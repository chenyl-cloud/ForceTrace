"""Responsive, script-free charts computed exclusively from a verified window."""

import re
from base64 import b64encode
from html import escape

from ..policy import CN, EPS, GROUP
from ..profiles import CURRENT
from ..storage import CHANNELS

PALETTE = ("#145dde", "#008673", "#ca5727")
LEVELS = {
    "fine": "细类倾向",
    "family": "碰撞大类",
    "review": "人工复核",
    "need_more": "待补看",
    "preliminary": "初步倾向",
    "observed_only": "仅读取",
}


def pictures(html):
    """Embed only project-generated SVG. Streamlit strips inline SVG nodes."""

    def image(match):
        svg = match.group().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        alt = re.search('aria-label="([^"]+)"', svg)
        src = b64encode(svg.encode()).decode("ascii")
        return f'<img alt="{escape(alt[1]) if alt else ""}" src="data:image/svg+xml;base64,{src}">'

    return re.sub(r"<svg .*?</svg>", image, html, flags=re.DOTALL)


def trace(samples):
    n = len(samples)
    if n not in (5, 15):
        raise ValueError("Unknown sample count")
    gap = 465 / (n - 1)
    xs = [62 + i * gap for i in range(n)]
    svg = [
        f'<svg class="ft-plot" viewBox="0 0 550 302" role="img" aria-label="当前窗口的 {n} 个采样点，力和力矩波形">'
    ]
    for i, x in enumerate(xs, 1):
        svg.append(f'<text x="{x}" y="294" text-anchor="middle">{i}</text>')
    for j, label in enumerate(("力", "力矩")):
        top = 37 + 141 * j
        series = list(zip(*samples, strict=True))[3 * j : 3 * j + 3]
        lo = min(min(v) for v in series)
        hi = max(max(v) for v in series)
        if lo == hi:
            lo -= 1
            hi += 1
        svg.append(
            f'<text x="5" y="{top - 16}" style="fill:#172b45;font-weight:bold">{label}</text>'
        )
        for i in (0, 1, 2):
            x = 87 + i * 150
            svg.append(
                f'<circle cx="{x - 11}" cy="{top - 20}" r="4" fill="{PALETTE[i]}"/>'
                f'<text x="{x}" y="{top - 16}">{CHANNELS[i + j * 3]}</text>'
            )
            y = top + i * 47
            tick = hi - i * (hi - lo) / 2
            tick_label = f"{tick:g}" if abs(tick) < 10000 else f"{tick:.0e}"
            svg.append(
                f'<path d="M62 {y}H527" stroke="#e1e9f2"/>'
                f'<text x="51" y="{y + 4}" text-anchor="end">{tick_label}</text>'
            )
        for color, values in zip(PALETTE, series, strict=True):
            coords = [(x, top + 94 * (hi - v) / (hi - lo)) for x, v in zip(xs, values, strict=True)]
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
            svg.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="2.2" fill="none" stroke-linejoin="round"/>'
            )
            svg.extend(
                f'<circle cx="{x}" cy="{y:.2f}" r="2.8" fill="{color}" stroke="white" stroke-width=".9"/>'
                for x, y in coords
            )
    svg.insert(1, "<style>text{font:13px monospace;fill:#465d79}</style>")
    sheet = pictures("".join(svg) + "</svg>")
    bands = []
    for i, (x, values) in enumerate(zip(xs, samples, strict=True), 1):
        a, b = max(x - gap / 2, 57), min(x + gap / 2, 535)
        labels = "".join(
            f'<b style="left:{(113 + 150 * (k % 3)) / 5.5:.3f}%;top:{(9 + 141 * (k // 3)) / 3.02:.3f}%;color:{PALETTE[k % 3]}">{v}</b>'
            for k, v in enumerate(values)
        )
        bands.append(
            f'<div class="ft-cursor" tabindex="0" aria-label="第 {i} 点" '
            f'style="left:{a / 5.5:.3f}%;width:{(b - a) / 5.5:.3f}%"></div>'
            f'<div class="ft-indicator"><i style="left:{x / 5.5:.3f}%"></i>{labels}</div>'
        )
    return '<div class="ft-plot">' + sheet + "".join(bands) + "</div>"


def scores(pred):
    rows = []
    for label, v in sorted(pred["scores"].items(), key=lambda item: (-item[1], item[0])):
        rows.append(
            f'<div class="ft-row"><span>{CN[label]}</span>'
            f'<div><i style="width:{v * 100:.4f}%"></i></div><b>{v:.5f}</b></div>'
        )
    values = sorted(pred["scores"].values(), reverse=True)
    notes = []
    if pred["top_tied"]:
        notes.append("首位并列，无唯一首选。")
    if abs(values[1] - values[2]) <= EPS:
        notes.append("第二名边界并列。")
    if pred["level"] == "family":
        candidates = "、".join(CN[k] for k in pred["top2"] if GROUP[k] == "collision")
        if candidates:
            notes.append("前两名中的碰撞候选为" + candidates + "，位置未定。")
    label = '<div class="ft-caption">' + "".join(notes) + "</div>" if notes else ""
    return '<div class="ft-ranks">' + "".join(rows) + "</div>" + label


def reasoning(pred, n):
    gap = pred["gap"]
    if n == 5:
        if pred["level"] == "need_more":
            return f"前两名分差 {gap:.5f}，低于补看门槛 {CURRENT.expand}。需要授权才能读取后十点。"
        return f"前两名分差 {gap:.5f}，已达初筛门槛 {CURRENT.expand}。短窗判断仅供参考。"
    g = pred["group_scores"]["collision"]
    gg = pred["group_gap"]
    reason = {
        "fine": "细类与大类首位唯一且一致，细类分差达到门槛。",
        "family": "未达到细报条件。碰撞组居首且达到大类门槛，位置待复核。",
        "review": "未达到细报或仅报碰撞的条件，应人工复核。",
    }[pred["level"]]
    return f"{reason}前两名分差 {gap:.5f}（门槛 {CURRENT.fine}），碰撞合计 {g:.5f}，大类分差 {gg:.5f}。"


def lane(item, windows):
    w = windows[-1]
    tone = "amber" if item["decision"] in {"family", "review", "need_more"} else "green"
    rail = " → ".join(f"{len(o['samples'])} 点" for o in windows)
    event = escape(item["event_id"])
    return f"""<div class="ft-lane">
      <div><b>{event}</b><span class="ft-tag {tone}">{LEVELS[item["decision"]]}</span>
      <span class="ft-n">{rail}</span></div>
      <h3>{escape(item["finding"])}</h3>
      <small>读取 {escape(w["read"])}　{("分类 " + escape(w["classification"])) if w["classification"] else "未分类"}</small>
    </div>"""
