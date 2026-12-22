"""Write an immutable deterministic study bundle. Timings are kept separate."""

import csv
import json
import tomllib
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, log_loss

from ..contracts import ROOT
from ..policy import decide
from ..storage import LABELS
from .analysis import sensitivity
from .data import SPEC, STUDY, load_development, require
from .fit import fit_oof
from .grading import grade
from .metrics import gaps, ranks
from .routing import observation, paired, select

RESULTS = STUDY / "results"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def study_lock(active=ROOT / "uv.lock"):
    """Bind the archived checksum to its original file and require the same environment today."""
    frozen = ROOT / "experiments/locks/v03.lock"

    def dependencies(path):
        tree = tomllib.loads(path.read_text(encoding="utf8"))
        roots = [
            p
            for p in tree["package"]
            if p["name"] == "forcetrace" and p.get("source") == {"virtual": "."}
        ]
        require(len(roots) == 1, "Unrecognized project lock")
        del roots[0]["version"]
        return tree

    require(
        dependencies(frozen) == dependencies(active), "Current lock differs from v0.3 dependencies"
    )
    return frozen


def dump(p, data):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        f.write("\n")


def table(p, rows):
    it = iter(rows)
    first = next(it)
    with p.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def rows(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def oof(data, study):
    for name, probs in study.scores.items():
        ranked = ranks(probs)
        delta = gaps(probs)
        for i, p in enumerate(probs):
            a, b, c = ranked[i, :3]
            yield dict(
                model=name,
                source_id=data.ids[i],
                fold=data.folds[i],
                true=LABELS[data.y[i]],
                top1=LABELS[a],
                top2=LABELS[b],
                gap=delta[i],
                top_tied=delta[i] <= SPEC["tie_epsilon"],
                second_boundary_tied=p[b] - p[c] <= SPEC["tie_epsilon"],
                **dict(zip(LABELS, p, strict=True)),
            )


def draw_rows(draws):
    for k, (masks, macro, hits, fixed, spoiled, changed) in draws.items():
        for i, m in enumerate(masks):
            yield {
                "k": k,
                "draw": i + 1,
                "mask_hex": "0x" + np.packbits(m, bitorder="big").tobytes().hex(),
                "macro_f1": macro[i],
                "correct": hits[i],
                "fixed": fixed[i],
                "spoiled": spoiled[i],
                "wrong_to_wrong": changed[i],
            }


def route_rows(data, study, selected, plans, masks, levels):
    p, q = (study.scores[selected[k]] for k in ("short", "full"))
    for i in range(len(data.y)):
        summary = decide(dict(zip(LABELS, q[i].tolist(), strict=True)), 15, fine=selected["fine"])
        first = LABELS[p[i].argmax()]
        last = LABELS[q[i].argmax()]
        flag = plans["threshold"][i]
        yield dict(
            source_id=data.ids[i],
            fold=data.folds[i],
            true=LABELS[data.y[i]],
            prefix_sha256=data.prefixes[i],
            raw_56=masks["raw"][0][i],
            stats_56=masks["stats"][0][i],
            short=first,
            short_gap=gaps(p[i : i + 1])[0],
            full=last,
            full_gap=summary["gap"],
            supplement=flag,
            points=15 if flag else 5,
            adaptive=last if flag else first,
            collision=summary["group_scores"]["collision"],
            group_gap=summary["group_gap"],
            **{k: levels[k][i] for k in "ABCD"},
        )


def reproduce(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    data = load_development()
    study = fit_oof(data)
    full, short, reports, masks = select(data, study)
    comparison, plans, draws = observation(data, study, full, short, masks)
    grade_report, levels, curve = grade(data.y, study.scores[full])
    explanation, permutations = sensitivity(data, study, short, full)
    selection = {
        "id": SPEC["id"],
        "short": short,
        "full": full,
        "expand": reports[short]["rank57"],
        "fine": grade_report["fine"],
        "seed": SPEC["seed"],
        "trees": SPEC["trees"],
        "stage": "development",
        "protocol_sha256": digest(STUDY / "protocol.json"),
    }
    summary = {
        "selection": selection,
        "models": reports,
        "observations": comparison,
        "grading": grade_report,
        "paired": paired(data, study, full, short, plans),
        "importance": explanation,
        "audit": {
            "development": len(data.y),
            "unique_full": len(data.y),
            "unique_prefix": len(set(data.prefixes)),
            "labels": list(LABELS),
            "folds": np.bincount(data.folds).tolist(),
            "class_counts": np.bincount(data.y).tolist(),
        },
    }
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "summary.json", summary)
    dump(out / "selection.json", selection)
    dump(out / "splits.json", study.splits)
    table(out / "oof.csv", oof(data, study))
    table(out / "routes.csv", route_rows(data, study, selection, plans, masks, levels))
    table(out / "random.csv", draw_rows(draws))
    table(out / "permutations.csv", permutations)
    table(out / "coverage.csv", curve)
    table(
        out / "reliability.csv",
        (dict(model=name, **row) for name, r in reports.items() for row in r["reliability"]),
    )
    specs = [
        STUDY / "PLAN.md",
        STUDY / "protocol.json",
        ROOT / "data/development.jsonl",
    ]
    dump(
        out / "checksums.json",
        {
            "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in specs}
            | {"uv.lock": digest(study_lock())},
            "results": {p.name: digest(p) for p in sorted(out.iterdir())},
        },
    )
    return summary


def verify(path):
    """Check byte commitments and independently recalculate metrics from serialized predictions."""
    path = Path(path)
    checks = json.loads((path / "checksums.json").read_text(encoding="utf-8"))
    inputs = {
        "experiments/v03/PLAN.md",
        "experiments/v03/protocol.json",
        "data/development.jsonl",
        "uv.lock",
    }
    outputs = {
        "summary.json",
        "selection.json",
        "splits.json",
        "oof.csv",
        "routes.csv",
        "random.csv",
        "permutations.csv",
        "coverage.csv",
        "reliability.csv",
    }
    require(
        set(checks["inputs"]) == inputs and set(checks["results"]) == outputs,
        "Unexpected file list",
    )
    for key, root in (("inputs", ROOT), ("results", path)):
        for name, h in checks[key].items():
            source = study_lock() if key == "inputs" and name == "uv.lock" else root / name
            require(digest(source) == h, f"Digest mismatch: {name}")

    def obj(name):
        return json.loads((path / name).read_text(encoding="utf-8"))

    report = obj("summary.json")
    pick = obj("selection.json")
    require(pick == report["selection"], "Selection mismatch")
    data = load_development()
    splits = obj("splits.json")
    require(len(splits) == 5, "Incomplete split table")
    for k, s in enumerate(splits):
        tr = data.ids[data.folds != k].tolist()
        require(
            s["fold"] == k
            and s["train_ids"] == tr
            and s["validation_ids"] == data.ids[data.folds == k].tolist(),
            "Outer split mismatch",
        )
        require(
            len(s["inner"]) == 3
            and sorted(i for r in s["inner"] for i in r["calibrate"]) == sorted(tr)
            and all(sorted(r["fit"] + r["calibrate"]) == sorted(tr) for r in s["inner"]),
            "Calibration leakage",
        )
    records = rows(path / "oof.csv")
    require(len(records) == 640, "Wrong prediction count")
    preds = {}
    for name in SPEC["full"] + SPEC["short"]:
        chunk = [r for r in records if r["model"] == name]
        require(
            [(int(r["source_id"]), int(r["fold"]), r["true"]) for r in chunk]
            == [(i, k, LABELS[j]) for i, k, j in zip(data.ids, data.folds, data.y, strict=True)],
            "Row order, fold or class mismatch",
        )
        p = np.array([[float(r[l]) for l in LABELS] for r in chunk])
        preds[name] = p.argmax(1)
        require([LABELS[j] for j in preds[name]] == [r["top1"] for r in chunk], "Rank mismatch")
        r = report["models"][name]
        require(
            np.isclose(
                f1_score(data.y, preds[name], average="macro"), r["macro_f1"], rtol=0, atol=1e-12
            )
            and abs(log_loss(data.y, p) - r["log_loss"]) < 1e-12
            and np.allclose(p.sum(1), 1, atol=1e-12, rtol=0),
            "Scoring mismatch",
        )
    routes = rows(path / "routes.csv")
    require(len(routes) == 128, "Missing routes")
    for row, y, a, b in zip(routes, data.y, preds[pick["short"]], preds[pick["full"]], strict=True):
        use = float(row["short_gap"]) + 1e-15 < pick["expand"]
        require(
            row["supplement"] == str(use)
            and row["adaptive"] == LABELS[b if use else a]
            and row["true"] == LABELS[y]
            and int(row["points"]) == (15 if use else 5),
            "Route mismatch",
        )
    nperm = len(rows(path / "permutations.csv"))
    require(nperm == 2 * 6 * SPEC["permutations"], "Incomplete sensitivity analysis")
    return {"oof": len(records), "folds": len(splits), "permutations": nperm, "routes": len(routes)}
