"""Two-stage selection and paired observation comparisons. Never use truth for routing."""

import numpy as np

from ..estimators import FULL, SHORT
from ..policy import reaches
from .data import SEED, SPEC, require
from .metrics import describe, gaps, macro, qstats, ranks


def budget_masks(gap, prefixes, budget):
    require(0 < budget < len(gap) == len(set(prefixes)) == len(prefixes), "Invalid fixed budget")
    cut = float(np.sort(gap)[budget])
    below = np.array([not reaches(v, cut) for v in gap])
    tied = [i for i, v in enumerate(gap) if abs(v - cut) <= SPEC["roundoff"]]
    fixed = below.copy()
    fixed[sorted(tied, key=prefixes.__getitem__)[: budget - int(below.sum())]] = True
    require(fixed.sum() == budget and below.sum() <= budget, "Inconsistent threshold")
    return fixed, below, cut


def cost(n, k, *, direct=False):
    reads = n if direct else n + k
    points = 15 * n if direct else 5 * n + 10 * k
    return {
        "supplements": k,
        "points": points,
        "extra_readings": 0 if direct else 60 * k,
        "measurements": points * 6,
        "mean_points": points / n,
        "read_calls": reads,
        "classifications": reads,
        "reduction_vs_full": 1 - points / (n * 15),
    }


def compare(y, baseline, pred, counts):
    right, after = baseline == y, pred == y
    return dict(
        correct=int(after.sum()),
        macro_f1=macro(y, pred),
        fixed=int((~right & after).sum()),
        spoiled=int((right & ~after).sum()),
        wrong_to_wrong=int((~after & ~right & (baseline != pred)).sum()),
        tool_correct=int(((pred == 3) & (y == 3)).sum()),
        **counts,
    )


def select(data, study):
    y = data.y
    scores = study.scores
    reports = {}
    for name, p in scores.items():
        r = describe(y, p)
        r["fold_macro_f1"] = [
            macro(y[data.folds == k], p[data.folds == k].argmax(1)) for k in range(SPEC["folds"])
        ]
        r["fold_sd"] = np.std(r["fold_macro_f1"], ddof=1)
        reports[name] = r
    full = max(
        FULL,
        key=lambda name: (
            reports[name]["macro_f1"],
            reports[name]["per_class"]["collision_in_tool"]["recall"],
        ),
    )
    predictions = {k: ranks(p)[:, 0] for k, p in scores.items()}
    masks = {}
    for name in SHORT:
        fixed, actual, cut = budget_masks(gaps(scores[name]), data.prefixes, SPEC["budget"])
        masks[name] = fixed, actual
        before = predictions[name]
        after = np.where(fixed, predictions[full], before)
        reports[name]["budget_result"] = compare(y, before, after, cost(len(y), int(fixed.sum())))
        reports[name]["rank57"] = cut
    short = max(
        SHORT,
        key=lambda name: (reports[name]["budget_result"]["macro_f1"], reports[name]["macro_f1"]),
    )
    return full, short, reports, masks


def observation(data, study, full, short, masks):
    y = data.y
    p, q = (study.scores[k].argmax(1) for k in (short, full))
    n = len(y)
    fixed, actual = masks[short]
    plans = {
        "short": np.zeros(n, dtype=bool),
        "full": np.ones(n, dtype=bool),
        "fixed": fixed,
        "threshold": actual,
    }
    comparisons = {
        k: compare(
            y, p, np.where(m, q, p), cost(n, 0 if k == "full" else int(m.sum()), direct=k == "full")
        )
        for k, m in plans.items()
    }
    rng = np.random.default_rng(SEED)
    order = np.array([rng.permutation(n) for _ in range(SPEC["random_draws"])])
    position = order.argsort(axis=1)
    draws = {}
    for k in sorted({int(fixed.sum()), int(actual.sum())}):
        chosen = position < k
        result = np.where(chosen, q, p)
        f = macro(y, result)
        hit = result == y
        corrected = (hit & (p != y)).sum(axis=1)
        spoiled = (~hit & (p == y)).sum(axis=1)
        other = (~hit & (p != y) & (result != p)).sum(axis=1)
        draws[k] = (chosen, f, hit.sum(axis=1), corrected, spoiled, other)
        key = f"random_{k}"
        comparisons[key] = dict(
            **cost(n, k),
            draws=len(f),
            macro_f1=qstats(f),
            correct=qstats(hit.sum(axis=1)),
            fixed=qstats(corrected),
            spoiled=qstats(spoiled),
            wrong_to_wrong=qstats(other),
            tool_correct=qstats((hit & (y == 3)).sum(axis=1)),
            at_least_observed={
                name: int((f >= comparisons[name]["macro_f1"]).sum())
                for name in ("fixed", "threshold")
                if int(plans[name].sum()) == k
            },
        )
        plans[key] = chosen[0]
    return comparisons, plans, draws


def paired(data, study, full, short, plans):
    rng = np.random.default_rng(SEED)
    n = SPEC["bootstrap_draws"]
    indices = np.column_stack(
        [
            rng.choice(ix, (n, len(ix)), replace=True)
            for k in range(5)
            for ix in [np.flatnonzero(data.y == k)]
        ]
    )
    truth = data.y[indices]
    preds = {k: v.argmax(1) for k, v in study.scores.items()}
    for name in ("fixed", "threshold"):
        preds[name] = np.where(plans[name], preds[full], preds[short])
    metrics = {k: macro(truth, p[indices]) for k, p in preds.items()}
    pairs = [
        ("balanced", "default"),
        ("sigmoid", "default"),
        ("raw", "stats"),
        ("threshold", short),
        ("threshold", full),
        ("fixed", short),
        ("fixed", full),
    ]
    return {
        a + "-" + b: dict(
            delta=macro(data.y, preds[a]) - macro(data.y, preds[b]),
            **qstats(metrics[a] - metrics[b]),
        )
        for a, b in pairs
    }
