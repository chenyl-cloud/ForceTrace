"""Shared rules. Defaults preserve v0.2 replay. Live thresholds come from the selected profile."""

from math import isclose, isfinite

from .storage import LABELS

EXPAND = 0.30
FINE = 0.30
VERSION = "dev-v1.0-expand030-fine030"
GROUP = {
    "bottom_collision": "collision",
    "collision_in_part": "collision",
    "collision_in_tool": "collision",
    "bottom_obstruction": "obstruction",
    "normal": "normal",
}
CN = {
    "bottom_collision": "底部碰撞",
    "collision_in_part": "工件碰撞",
    "collision_in_tool": "工具端碰撞",
    "bottom_obstruction": "底部阻挡",
    "normal": "正常",
}
EPS = 1e-9


def reaches(value: float, cutoff: float) -> bool:
    """Allow only machine rounding at a decimal threshold, independent of tie tolerance."""
    return value >= cutoff or isclose(value, cutoff, rel_tol=0, abs_tol=1e-15)


def decide(scores: dict[str, float], points: int, *, expand=EXPAND, fine=FINE) -> dict:
    if (
        points not in (5, 15)
        or set(scores) != set(LABELS)
        or not all(isfinite(x) and 0 <= x <= 1 for x in scores.values())
        or not isclose(sum(scores.values()), 1, abs_tol=EPS)
    ):
        raise ValueError("Invalid probability vector")
    groups = {
        k: sum(scores[label] for label in LABELS if GROUP[label] == k)
        for k in ("collision", "obstruction", "normal")
    }
    ordered = sorted(scores, key=lambda label: (-scores[label], label))
    coarse = sorted(groups, key=lambda label: (-groups[label], label))
    gap = scores[ordered[0]] - scores[ordered[1]]
    group_gap = groups[coarse[0]] - groups[coarse[1]]
    if points == 5:
        level = "preliminary" if reaches(gap, expand) else "need_more"
    elif gap > EPS and group_gap > EPS and GROUP[ordered[0]] == coarse[0] and reaches(gap, fine):
        level = "fine"
    elif (
        coarse[0] == "collision" and reaches(groups["collision"], 0.50) and reaches(group_gap, 0.15)
    ):
        level = "family"
    else:
        level = "review"
    return {
        "scores": scores,
        "top2": ordered[:2],
        "top_tied": gap <= EPS,
        "gap": gap,
        "group_scores": groups,
        "group_gap": group_gap,
        "level": level,
    }
