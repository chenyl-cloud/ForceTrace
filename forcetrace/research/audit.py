"""Cross-check saved decisions and draws independently of selection and routing code."""

import json
from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix

from ..storage import LABELS
from .data import SPEC, STUDY, load_development, require
from .run import RESULTS, digest, rows


def check_levels(table, p, y, report):
    # Independent reference using label indices, without the application decision function.
    target = report["grading"]
    ranked = np.argsort(-p, axis=1, kind="stable")
    choices = target["comparison"]
    errors = {k: Counter() for k in choices}
    for row, prob, order, truth in zip(table, p, ranked, y, strict=True):
        a, b = order[:2]
        delta = prob[a] - prob[b]
        groups = np.array([prob[0] + prob[2] + prob[3], prob[1], prob[4]])
        lead = groups.max() - np.partition(groups, -2)[-2]
        basic = (0, 1, 0, 0, 2)
        if lead > 1e-9 and basic[a] == groups.argmax() and delta + 1e-15 >= target["fine"]:
            d = "fine"
        elif groups[0] + 1e-15 >= 0.50 and groups[0] - max(groups[1:]) + 1e-15 >= 0.15:
            d = "family"
        else:
            d = "review"
        if delta + 1e-15 >= choices["C"]["threshold"]:
            c = "family" if a in (2, 3) else "fine"
        else:
            c = "family" if basic[a] == basic[b] == 0 else "review"
        for k, expected in {
            "A": "fine",
            "B": "fine" if delta + 1e-15 >= choices["B"]["threshold"] else "review",
            "C": c,
            "D": d,
        }.items():
            require(row[k] == expected, "Policy assignment differs")
            errors[k][expected] += 1
            if (expected == "fine" and a != truth) or (expected == "family" and basic[truth] != 0):
                errors[k][expected + "_wrong"] += 1
    for k in choices:
        for key in ("fine", "family", "review", "family_wrong", "fine_wrong"):
            require(errors[k][key] == choices[k][key], "Policy denominator differs")


def check_draws(records, report, truth, short, full):
    masks = {}
    for n in sorted({int(r["k"]) for r in records}):
        subset = [r for r in records if int(r["k"]) == n]
        require(
            [int(r["draw"]) for r in subset] == list(range(1, SPEC["random_draws"] + 1)),
            "Missing random draw",
        )
        packed = b"".join(bytes.fromhex(r["mask_hex"][2:]) for r in subset)
        mask = (
            np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
            .reshape(len(subset), len(truth))
            .astype(bool)
        )
        require((mask.sum(1) == n).all(), "Budget exceeded")
        masks[n] = mask
        predictions = np.where(mask, full, short)
        hit = predictions == truth
        # Derive macro F1 independently from 5 x 5 confusion counts in every draw.
        idx = 25 * np.arange(len(subset))[:, None] + 5 * truth + predictions
        cm = np.bincount(idx.ravel(), minlength=25 * len(subset)).reshape(-1, 5, 5)
        f1 = (2 * cm.diagonal(axis1=1, axis2=2) / (cm.sum(1) + cm.sum(2))).mean(1)
        for key, values in {
            "correct": hit.sum(1),
            "fixed": (hit & (truth != short)).sum(1),
            "spoiled": (~hit & (truth == short)).sum(1),
            "macro_f1": f1,
            "wrong_to_wrong": (~hit & (truth != short) & (predictions != short)).sum(1),
        }.items():
            require(
                np.allclose([float(r[key]) for r in subset], values, rtol=0, atol=1e-12),
                "Random control mismatch " + key,
            )
            require(
                abs(report["observations"][f"random_{n}"][key]["mean"] - values.mean()) < 1e-12,
                "Random average mismatch",
            )
    require(np.all(~masks[min(masks)] | masks[max(masks)]), "Random draws were not paired")
    return masks


def audit_controls():
    data = load_development()
    report = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    selected = report["selection"]
    records = rows(RESULTS / "oof.csv")
    p = {}
    for name, summary in report["models"].items():
        a = np.array([[float(r[k]) for k in LABELS] for r in records if r["model"] == name])
        p[name] = a
        require(
            np.array_equal(confusion_matrix(data.y, a.argmax(1)), summary["confusion"]),
            "Confusion matrix mismatch",
        )
        brier = 1 + np.square(a).sum(axis=1) - 2 * a[np.arange(len(a)), data.y]
        require(abs(summary["brier"] - brier.mean()) < 1e-12, "Brier mismatch")
        index = np.digitize(a.max(1), [0.2, 0.4, 0.6, 0.8])
        for j, bin_info in enumerate(summary["reliability"]):
            in_bin = index == j
            require(in_bin.sum() == bin_info["n"], "Reliability denominator mismatch")
            if in_bin.any():
                require(
                    abs(a[in_bin].max(1).mean() - bin_info["confidence"]) < 1e-12
                    and abs((a[in_bin].argmax(1) == data.y[in_bin]).mean() - bin_info["accuracy"])
                    < 1e-12,
                    "Reliability coordinates mismatch",
                )
    table = rows(RESULTS / "routes.csv")
    require([r["prefix_sha256"] for r in table] == data.prefixes, "Prefix hash/order mismatch")
    for key in SPEC["short"]:
        best = np.sort(p[key])[:, -2:]
        delta = best[:, 1] - best[:, 0]
        cut = np.sort(delta)[SPEC["budget"]]
        before = set(np.flatnonzero(delta + 1e-15 < cut))
        tied = sorted(np.flatnonzero(np.abs(delta - cut) <= 1e-15), key=data.prefixes.__getitem__)
        fixed = before.union(tied[: SPEC["budget"] - len(before)])
        require(
            {i for i, r in enumerate(table) if r[key + "_56"] == "True"} == fixed,
            "Edge tie mismatch",
        )
        if key == selected["short"]:
            require(
                cut == selected["expand"]
                and before == {i for i, r in enumerate(table) if r["supplement"] == "True"},
                "Runtime supplement threshold differs",
            )
    short = p[selected["short"]]
    full = p[selected["full"]]
    check_levels(table, full, data.y, report)
    draws = rows(RESULTS / "random.csv")
    masks = check_draws(draws, report, data.y, short.argmax(1), full.argmax(1))
    folder = STUDY / "measurement"
    timing = json.loads((folder / "timing.json").read_text(encoding="utf-8"))
    require(
        timing["experiment"] == digest(RESULTS / "checksums.json")
        and timing["measurement"] == digest(folder / "timing.csv"),
        "Timing provenance mismatch",
    )
    timed = rows(folder / "timing.csv")
    for name, entry in timing["timing"].items():
        group = [r for r in timed if r["plan"] == name]
        require(
            sorted(int(r["source_id"]) for r in group) == sorted(data.ids),
            "Timing population mismatch",
        )
        for r in group:
            i = int(np.flatnonzero(data.ids == int(r["source_id"]))[0])
            if name.startswith("random_"):
                expanded = masks[int(name.split("_")[1])][0, i]
            else:
                expanded = (name == "threshold" and table[i]["supplement"] == "True") or (
                    name == "fixed" and table[i][selected["short"] + "_56"] == "True"
                )
            direct = name == "full"
            require(
                r["ranges"] == ("1-15" if direct else "1-5/6-15" if expanded else "1-5")
                and int(r["fetched"]) == (15 if direct or expanded else 5)
                and int(r["predictions"]) == 1 + int(expanded)
                and int(r["fold"]) == data.folds[i],
                "Timing path mismatch",
            )
        ms = np.array([int(r["elapsed_ns"]) for r in group]) / 1e6
        require(
            (ms > 0).all()
            and abs(ms.mean() - entry["mean_ms"]) < 1e-10
            and abs(np.median(ms) - entry["median_ms"]) < 1e-10
            and abs(np.quantile(ms, 0.95) - entry["p95_ms"]) < 1e-10
            and entry["fetched"] == report["observations"][name]["points"]
            and entry["calls"] == report["observations"][name]["classifications"],
            "Timing summary mismatch",
        )
    return {
        "rows": len(table),
        "paired_draws": len(draws),
        "timed": len(timed),
        "policies": len(report["grading"]["comparison"]),
    }
