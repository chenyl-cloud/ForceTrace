"""Compare selective decisions on the same full-window scores."""

import numpy as np

from ..policy import EPS, GROUP, decide, reaches
from ..storage import LABELS
from .data import SPEC, require
from .metrics import gaps, ranks


def score(y, pred, levels):
    fine = np.array(levels) == "fine"
    family = np.array(levels) == "family"
    collision = np.array([GROUP[LABELS[k]] == "collision" for k in y])
    n, m = int(fine.sum()), int(family.sum())
    errors = int((fine & (pred != y)).sum())
    coarse = int((family & ~collision).sum())
    return {
        "fine": n,
        "fine_coverage": n / len(y),
        "fine_wrong": errors,
        "fine_error": errors / n if n else None,
        "family": m,
        "family_wrong": coarse,
        "family_error": coarse / m if m else None,
        "review": len(y) - n - m,
        "review_rate": (len(y) - n - m) / len(y),
        "false_normal": int((fine & (pred == 4) & (y != 4)).sum()),
    }


def grade(y, probs):
    require(
        EPS == SPEC["tie_epsilon"]
        and SPEC["collision_minimum"] == 0.5
        and SPEC["collision_lead"] == 0.15
        and SPEC["roundoff"] == 1e-15,
        "Policy protocol mismatch",
    )
    rank = ranks(probs)
    pred = rank[:, 0]
    delta = gaps(probs)

    def measure(name, cut, levels):
        return dict(name=name, threshold=cut, **score(y, pred, levels))

    candidates = []
    for cut in SPEC["fine_thresholds"]:
        levels = [
            decide(dict(zip(LABELS, p.tolist(), strict=True)), 15, fine=cut)["level"] for p in probs
        ]
        candidates.append((measure("D", cut, levels), levels))
    eligible = [item for item in candidates if item[0]["fine_coverage"] >= SPEC["minimum_coverage"]]
    target, chosen = eligible[-1] if eligible else candidates[0]
    decisions = {"A": ["fine"] * len(y), "D": chosen}
    comparison = {"A": measure("A", None, decisions["A"]), "D": target}
    curve = [comparison["A"], *(r for r, _ in candidates)]
    historical = None
    for name in ("B", "C"):
        options = []
        for cut in sorted(set(delta) | {0.0, 0.3, 1.0 + 1e-9}):
            levels = []
            for (a, b), v in zip(rank[:, :2], delta, strict=True):
                if name == "B":
                    level = "fine" if reaches(v, cut) else "review"
                elif not reaches(v, cut):
                    level = (
                        "family"
                        if GROUP[LABELS[a]] == GROUP[LABELS[b]] == "collision"
                        else "review"
                    )
                else:
                    level = (
                        "family"
                        if LABELS[a] in ("collision_in_part", "collision_in_tool")
                        else "fine"
                    )
                levels.append(level)
            row = measure(name, float(cut), levels)
            if name == "C" and cut == 0.3:
                historical = row
            options.append((row, levels))
            curve.append(row)
        comparison[name], decisions[name] = min(
            options,
            key=lambda item: (
                abs(item[0]["fine"] - target["fine"]),
                item[0]["fine"],
                -item[0]["threshold"],
            ),
        )
    by_class = {}
    for j, label in enumerate(LABELS):
        idx = np.flatnonzero(y == j)
        if len(idx):
            by_class[label] = dict(n=len(idx), **score(y[idx], pred[idx], [chosen[i] for i in idx]))
    return (
        {
            "fine": target["threshold"],
            "coverage_reached": bool(eligible),
            "comparison": comparison,
            "legacy_C": historical,
            "by_class": by_class,
        },
        decisions,
        curve,
    )
