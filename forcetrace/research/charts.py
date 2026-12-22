"""Numerical SVG figures from the verified development archive, without network or plot packages."""

import argparse
import json
from html import escape
from pathlib import Path

from ..storage import CHANNELS
from .run import RESULTS, verify

INK = "#112d41"
SOFT = "#496577"
TEAL = "#007565"
BLUE = "#355aa9"
GRID = "#d9e4e9"


def text(x, y, s, size=16, color=INK, anchor="start", bold=False):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
        f'font-weight="{600 if bold else 400}">{escape(str(s))}</text>'
    )


def line(x, y, x2, y2, color=GRID, width=1, more=""):
    return (
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" '
        f'stroke-width="{width}" {more}/>'
    )


def point(x, y, color, title):
    return (
        f'<circle cx="{x}" cy="{y}" r="5.5" fill="{color}" stroke="white" stroke-width="1.4">'
        f"<title>{escape(title)}</title></circle>"
    )


def wrap(title, note, height, parts):
    return "\n".join(
        [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" width="1120" height="{height}" '
                'role="img" font-family="system-ui, PingFang SC, Microsoft YaHei, sans-serif">'
            ),
            f"<title>{title}</title><desc>{note}</desc>",
            '<rect width="100%" height="100%" fill="white"/>',
            text(
                36,
                35,
                "FORCETRACE    /    LP5    •    DEVELOPMENT  128    /    v0.3",
                14,
                TEAL,
                bold=True,
            ),
            text(35, 80, title, 30, bold=True),
            text(36, 114, note, 17, SOFT),
            *parts,
            "</svg>",
            "",
        ]
    )


def reliability(summary):
    out = []
    for index, (key, label) in enumerate(
        [
            ("default", "全窗 · 默认"),
            ("balanced", "全窗 · 类别加权"),
            ("sigmoid", "全窗 · Sigmoid"),
            ("raw", "短窗 · 顺序展平"),
            ("stats", "短窗 · 统计"),
        ]
    ):
        r = summary["models"][key]
        left = 75 + (index % 3) * 360
        bottom = 450 + int(index / 3) * 390
        side = 242
        col = TEAL if key in ("raw", "balanced") else BLUE
        out.append(text(left, bottom - side - 43, label, 19, col, bold=True))
        out.append(
            text(
                left, bottom - side - 18, f"ECE {r['ece']:.3f}    Brier {r['brier']:.3f}", 15, SOFT
            )
        )
        for i in range(6):
            x = left + side * i / 5
            y = bottom - side * i / 5
            out.extend(
                [
                    line(left, y, left + side, y),
                    line(x, bottom, x, bottom - side),
                    text(left - 10, y + 5, f"{i / 5:.1f}", 13, SOFT, "end"),
                    text(x, bottom + 20, f"{i / 5:.1f}", 13, SOFT, "middle"),
                ]
            )
        out.append(
            line(left, bottom, left + side, bottom - side, SOFT, 1.5, 'stroke-dasharray="4 4"')
        )
        for entry in r["reliability"]:
            if not entry["n"]:
                continue
            x = left + side * entry["confidence"]
            y = bottom - side * entry["accuracy"]
            out.extend(
                [
                    line(x, y, x, bottom - side * entry["confidence"], col, 2),
                    point(
                        x,
                        y,
                        col,
                        f"均分 {entry['confidence']:.4f} · 正确率 {entry['accuracy']:.4f} · {entry['n']} 条",
                    ),
                    text(x - 9, y - 6, entry["n"], 14, col, "end", True),
                ]
            )
        out.append(text(left + 121, bottom + 47, "箱内平均首选得分", 15, SOFT, "middle"))
    for j, label in enumerate(
        [
            "如何读图",
            "纵轴为箱内首选正确率。",
            "虚线表示平均分与正确率相等。",
            "点旁数字是该箱内的记录数。",
            "空箱不绘点，竖线表示两者偏差。",
            "绿色为入选模型。",
            "选型指标为合并折外 Macro-F1。",
        ]
    ):
        out.append(
            text(
                772, 566 + j * 40, label, 19 if j == 0 else 16, INK if j == 0 else SOFT, bold=j == 0
            )
        )
    return wrap(
        "首选得分与实际正确率",
        "开发集五折预测按最高分分为五个等宽区间。各图使用同一坐标范围。",
        920,
        out,
    )


def importance(summary):
    out = []

    def pos(value):
        return 187 + value * 1320

    for tick in range(5):
        x = pos(tick / 10)
        out.extend(
            [
                line(x, 172, x, 596, SOFT if not tick else GRID),
                text(x, 620, f"{tick / 10:.1f}", 15, SOFT, "middle"),
            ]
        )
    out.extend(
        [
            text(888, 162, "5 点展平", 16, BLUE, "middle", True),
            text(1020, 162, "15 点加权", 16, TEAL, "middle", True),
        ]
    )
    for i, channel in enumerate(CHANNELS):
        y = 208 + i * 69
        out.append(text(46, y + 5, channel, 20, bold=True))
        out.append(line(42, y + 34, 1074, y + 34))
        for k, (key, c) in enumerate([("raw", BLUE), ("balanced", TEAL)]):
            r = summary["importance"][key][channel]
            m, s = r["mean"], r["sd"]
            yy = y - 10 + 20 * k
            out.extend(
                [
                    line(pos(m - s), yy, pos(m + s), yy, c, 3),
                    point(pos(m), yy, c, f"{channel} · {key} · {m:.5f} ± {s:.5f}"),
                    text(888 + 132 * k, y + 5, f"{m:+.3f}", 18, c, "middle", True),
                ]
            )
    out.append(text(430, 655, "置换前 Macro-F1 减去置换后 Macro-F1", 17, INK, "middle"))
    out.append(
        text(
            38,
            705,
            "点为平均下降量，横线为 ±1 个置换样本标准差。负值表示打乱后得分提高，不能据此断定通道无用。",
            16,
            SOFT,
        )
    )
    return wrap(
        "换掉一个通道后，模型表现如何变化",
        "同一验证折内交换完整通道序列，每个窗口、每个通道重复 20 次。所有特征重新计算，模型参数保持不变。",
        742,
        out,
    )


def figures():
    verify(RESULTS)
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    return {"reliability.svg": reliability(summary), "importance.svg": importance(summary)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    destination.mkdir(parents=True, exist_ok=True)
    for name, svg in figures().items():
        with (destination / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(svg)
