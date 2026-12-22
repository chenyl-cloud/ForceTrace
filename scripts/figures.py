"""Deterministic research graphics. Input is limited to public development and summary tables."""

import argparse
import csv
import json
import math
from collections import defaultdict
from html import escape
from xml.etree import ElementTree

import numpy as np
from sklearn.metrics import f1_score

from forcetrace.contracts import ROOT
from forcetrace.policy import CN, reaches
from forcetrace.storage import LABELS

BASE = ROOT / "experiments"
DEV = BASE / "v03/results"
EVAL = BASE / "v05"
OUT = ROOT / "docs/figures"
INK, MUTED, BLUE, GREEN, ORANGE = "#122944", "#48617b", "#205be5", "#007c75", "#b14818"


def table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, index, title, subtitle):
        self.items = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="540" viewBox="0 0 1000 540" role="img">',
            f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>",
            '<g font-family="Inter,Arial,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif">',
        ]
        self.rect(0, 0, 1000, 540, "#fbfcff")
        self.rect(42, 34, 5, 52, BLUE)
        self.text(63, 54, title, 25, INK, 700)
        self.text(63, 85, subtitle, 15)
        self.text(955, 53, f"FT   /   {index:02}", 15, BLUE, 700, "end")

    def text(self, x, y, value, size=15, color=MUTED, weight=400, anchor="start"):
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}" font-size="{size}">{escape(str(value))}</text>'
        )

    def rect(self, x, y, w, h, color="#edf2f9", r=0):
        self.items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{color}"/>'
        )

    def line(self, coords, color="#dbe3ef", width=1, dash="none"):
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        self.items.append(
            f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" fill="none" stroke-linejoin="round"/>'
        )

    def dot(self, x, y, color, r=5):
        self.items.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="1.3"/>'
        )

    def done(self, caption):
        self.line([(42, 480), (958, 480)])
        self.text(43, 512, caption, 15, INK, 500)
        self.items.append("</g></svg>\n")
        return "\n".join(self.items).encode()


def architecture():
    f = Figure(
        1,
        "从告警记录到可核对的复盘",
        "每轮按用户授权读取一个或两个事件。分类器只接收当前可见的采样点。",
    )
    nodes = [
        (44, 123, "01   提问", "事件与观察范围", "本地规则 / 可选大模型"),
        (382, 123, "02   授权", "检查本轮任务范围", "事件、点数和分类权限"),
        (720, 123, "03   读取", "查询记录或资料卡", "SQLite 或会话内 CSV"),
        (720, 315, "04   分类", "本地随机森林", "5 点初筛 / 15 点全窗"),
        (382, 315, "05   核验", "检查证据与报告粒度", "细类、碰撞大类或复核"),
        (44, 315, "06   复盘", "显示结论与依据", "波形、得分、引用与轨迹"),
    ]
    for i, (x, y, k, a, b) in enumerate(nodes):
        c = BLUE if i < 3 else GREEN
        f.rect(x, y, 236, 119, "#e7efff" if i < 3 else "#e0f4ef", 10)
        f.text(x + 19, y + 29, k, 15, c, 700)
        f.text(x + 19, y + 65, a, 19, INK, 700)
        f.text(x + 19, y + 94, b, 15)
    for x, y, d in [(288, 182, 1), (626, 182, 1), (713, 375, -1), (375, 375, -1)]:
        x1 = x + d * 79
        f.line([(x, y), (x1, y)], MUTED, 2)
        f.line([(x1 - 7 * d, y - 6), (x1, y), (x1 - 7 * d, y + 6)], MUTED, 2)
    f.line([(838, 249), (838, 308)], MUTED, 2)
    f.line([(832, 300), (838, 308), (844, 300)], MUTED, 2)
    f.line([(725, 249), (725, 278), (500, 278), (500, 308)], MUTED, 1.5, "4 4")
    f.line([(494, 300), (500, 308), (506, 300)], MUTED, 2)
    f.text(480, 284, "资料问答与只读请求跳过分类", 15, MUTED, 500, "end")
    return f.done("仅限检测后离线分析。新导入的 CSV 限本地使用。独立评测库与日常工作台分离。")


def models():
    f = Figure(
        2, "不同观测窗口下的分类表现", "128 条开发记录 · 固定五折合并 Macro-F1 · 两组森林均未加权"
    )
    values = {
        (r["model"], int(r["points"])): float(r["pooled_macro_f1"])
        for r in table(BASE / "v11/baselines.csv")
    }
    for i in range(5):
        x = 200 + i * 150
        f.text(x, 130, f"{i / 5:.1f}", 14, MUTED, 400, "middle")
        f.line([(x, 141), (x, 459)])
    for x, c, name in [(835, BLUE, "5 点"), (904, GREEN, "15 点")]:
        f.dot(x, 126, c, 6)
        f.text(x + 11, 131, name, 14, c, 700)
    for i, (m, label) in enumerate(
        zip(
            ["Majority", "Logistic", "CART", "RBF SVM", "RF stats", "RF raw"],
            ["多数类", "逻辑回归", "CART", "RBF SVM", "森林 · 统计特征", "森林 · 顺序读数"],
            strict=True,
        )
    ):
        y = 169 + 52 * i
        f.text(44, y + 5, label, 16, INK, 600)
        for n, dy, c in [(5, -9, BLUE), (15, 9, GREEN)]:
            v = values[m, n]
            f.rect(200, y + dy - 6, v * 750, 12, c, 3)
            f.text(210 + v * 750, y + dy + 5, f"{v:.3f}", 14, c, 600)
    return f.done(
        "开发集补充对照。15 点正式模型使用加权森林，五折合并 Macro-F1 为 0.741。此图不用于重新选型。"
    )


def confusion(summary):
    data = summary["model"]["classes"]["full"]
    matrix = data["confusion"]
    f = Figure(
        3,
        "完整窗口的五类混淆矩阵",
        f"独立评测 · 15 点 · 真实类别按行，首选预测按列 · 正确 {data['correct']} / {data['n']} · Macro-F1 {data['macro_f1']:.3f}",
    )
    names = [CN[label] for label in LABELS]
    for j, label in enumerate([*names, "召回"]):
        f.text(245 + j * 126, 139, label, 16, INK, 600, "middle")
    f.text(44, 139, "真实类别", 15)
    for i, row in enumerate(matrix):
        y = 155 + 61 * i
        f.text(44, y + 35, names[i], 17, INK, 600)
        for j, v in enumerate(row):
            x = 245 + j * 126
            fill = (
                "#ecf0f7"
                if not v
                else (BLUE if v >= 5 else "#c5d7ff")
                if i == j
                else ("#f5b797" if v > 1 else "#ffe5d9")
            )
            f.rect(x - 60, y, 120, 55, fill, 6)
            f.text(
                x,
                y + 35,
                v,
                20,
                "white" if fill == BLUE else INK if v else "#8495aa",
                600,
                "middle",
            )
        f.text(875, y + 35, f"{row[i]}/{sum(row)}", 17, MUTED, 600, "middle")
    return f.done(
        "蓝色为命中，橙色为误判。7 次误判中，工件与工具端的双向混淆占 6 次。各类仅有 4 至 9 条。"
    )


def curve_base(index, title, subtitle, xticks, yticks, xf, yf):
    f = Figure(index, title, subtitle)
    for tick in xticks:
        x = xf(tick)
        f.line([(x, 144), (x, 424)])
        f.text(x, 448, f"{tick:g}", 14, MUTED, 400, "middle")
    for tick in yticks:
        y = yf(tick)
        f.line([(95, y), (925, y)])
        f.text(78, y + 5, f"{tick:g}", 14, MUTED, 400, "end")
    return f


def cost():
    rows = table(DEV / "routes.csv")

    def result(t):
        mask = [not reaches(float(r["short_gap"]), t) for r in rows]
        pred = [r["full"] if use else r["short"] for use, r in zip(mask, rows, strict=True)]
        score = f1_score([r["true"] for r in rows], pred, average="macro")
        if t == 0.23125 and pred != [r["adaptive"] for r in rows]:
            raise ValueError("Operating point mismatch")
        return 5 + 10 * sum(mask) / len(rows), score

    # 160 trees with hard votes. Compare only achievable budgets after tied gaps.
    points = sorted({result(i / 160) for i in range(161)})
    x0, y0 = result(0.23125)

    def x(v):
        return 95 + (v - 5) * 83

    def y(v):
        return 424 - (v - 0.55) * 1120

    f = curve_base(
        4,
        "补看策略的观测成本与表现",
        "开发集折外预测 · 按分差由低到高补看，分差相同时整组处理 · 连线仅辅助阅读",
        [5, 7, 9, 11, 13, 15],
        [0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
        x,
        y,
    )
    f.text(95, 128, "Macro-F1", 15, INK, 600)
    f.text(925, 471, "每条平均观测点数", 15, MUTED, 500, "end")
    f.line([(x(a), y(b)) for a, b in points], BLUE, 2.5)
    for a, b in points:
        f.dot(x(a), y(b), BLUE, 3)
    f.line([(x(x0), y(y0)), (x(x0), 424)], ORANGE, 2, "5 5")
    f.dot(x(x0), y(y0), ORANGE, 7)
    f.text(x(x0) + 15, 384, f"门槛 0.23125  ·  {x0:.2f} 点  ·  {y0:.3f}", 16, ORANGE, 700)
    return f.done("由同一批 128 条记录推算。点数衡量观测预算，实际响应时间还包含工具和模型调用。")


def coverage():
    rows = [r for r in table(DEV / "coverage.csv") if r["fine_error"]]

    def x(v):
        return 95 + 8.3 * v

    def y(v):
        return 424 - v * 280 / 30

    f = curve_base(
        5,
        "细报覆盖率与条件错误率",
        "开发集 · 128 条完整窗口 · 只计报告细类的记录，未细报的记录不进入错误率分母",
        [0, 20, 40, 60, 80, 100],
        [0, 5, 10, 15, 20, 25, 30],
        x,
        y,
    )
    f.text(95, 125, "细报错误率 (%)", 15, INK, 600)
    f.text(925, 471, "细报覆盖率 (%)", 15, MUTED, 500, "end")
    for k, label, c, left in [
        ("B", "仅按分差", BLUE, 429),
        ("C", "限制细类", GREEN, 582),
        ("D", "通用分级", ORANGE, 735),
    ]:
        f.dot(left, 120, c, 6)
        f.text(left + 14, 125, k + "  " + label, 15, c, 600)
        pts = sorted(
            {
                (x(100 * float(r["fine_coverage"])), y(100 * float(r["fine_error"])))
                for r in rows
                if r["name"] == k
            }
        )
        if k == "D":
            for a, b in pts:
                f.dot(a, b, c, 7)
        else:
            f.line(pts, c, 2.5, "5 4" if k == "C" else "none")
    f.line([(523, 348), (523, 245), (485, 245)], ORANGE, 1.8)
    f.text(477, 250, "D  ·  66 条细报，5 条错误", 16, ORANGE, 600, "end")
    return f.done(
        "橙点对应五个候选门槛。通用分级允许退到碰撞大类。强制首选参考为全覆盖，错误 33/128。"
    )


def agents(summary):
    tasks = defaultdict(list)
    for row in table(EVAL / "turns.csv"):
        tasks[row["arm"], row["round"], row["task"]].append(row)
    f = Figure(
        6,
        "任务通过与用户等待时间",
        "原版浏览器实测 · 每端 24 项任务 × 3 轮 · 每个点表示一次任务，含多轮对话全部轮次",
    )

    def x(t):
        return 318 + math.log10(t / 100) * 300

    f.text(45, 132, "调度方式", 15, INK, 600)
    f.text(186, 132, "通过数", 15, INK, 600)
    f.text(318, 132, "任务耗时 (ms)  ·  对数轴", 15, INK, 600)
    for t in [100, 200, 500, 1000, 2000, 5000, 10000]:
        f.line([(x(t), 154), (x(t), 409)])
        f.text(x(t), 435, t, 14, MUTED, 400, "middle")
    for i, (arm, title, c) in enumerate(
        [("rules", "本地规则", GREEN), ("deepseek", "DeepSeek", BLUE)]
    ):
        groups = [v for k, v in tasks.items() if k[0] == arm]
        delays = [sum(float(r["visible_ms"]) for r in g) for g in groups]
        passed = sum(all(r["success"] == "True" for r in g) for g in groups)
        lo, q1, med, q3, p95, hi = np.percentile(delays, [0, 25, 50, 75, 95, 100])
        if not (
            passed == summary[arm]["passed"]
            and len(delays) == 72
            and np.isclose(med, summary[arm]["elapsed_task_ms"]["median"])
            and np.isclose(p95, summary[arm]["elapsed_task_ms"]["p95"])
        ):
            raise ValueError("Task aggregate mismatch")
        y = 215 + 135 * i
        f.text(45, y + 5, title, 19, INK, 700)
        f.text(186, y + 5, f"{passed} / 72", 19, c, 700)
        for j, t in enumerate(delays):
            f.dot(x(t), y - 41 + (j * 13 % 25), c, 2.7)
        f.line([(x(lo), y), (x(hi), y)], c, 1.7)
        f.rect(x(q1), y - 10, x(q3) - x(q1), 20, c, 3)
        f.rect(x(med) - 1.5, y - 10, 3, 20, "#fff")
        f.text(318, y + 39, f"中位数 {med:.1f} ms     P95 {p95:.1f} ms", 15, c, 600)
    return f.done(
        "箱体为四分位间距，白线为中位数，须线覆盖最小至最大值。重复任务不能当作独立样本。"
    )


def render():
    summary = json.loads((EVAL / "summary.json").read_text(encoding="utf8"))
    return {
        "architecture": architecture(),
        "baselines": models(),
        "confusion": confusion(summary),
        "cost": cost(),
        "coverage": coverage(),
        "agents": agents(summary),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, svg in render().items():
        ElementTree.fromstring(svg)
        path = OUT / (name + ".svg")
        if args.write:
            path.write_bytes(svg)
        elif path.read_bytes() != svg:
            raise ValueError(f"Figure drift: {name}")
    print("Six figures verified from public files.")
