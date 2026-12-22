"""Local timing probe. A warmed in-memory SQLite connection, with no LLM or browser."""

import sqlite3
from contextlib import closing
from time import perf_counter_ns

import numpy as np

from ..estimators import transform
from ..policy import reaches
from .data import SEED, SPEC, load_development, require
from .fit import fit_oof
from .metrics import gaps
from .routing import observation, select


def observe(db, event, models, short, full, direct, expand):
    ranges = []

    def read(first, last):
        rows = db.execute(
            "SELECT * FROM obs WHERE event=? AND idx BETWEEN ? AND ? ORDER BY idx",
            (event, first, last),
        ).fetchall()
        require([r[1] for r in rows] == list(range(first, last + 1)), "Missing observation")
        ranges.append(f"{first}-{last}")
        return np.asarray([r[2:] for r in rows], dtype=np.int32)

    def predict(name, x):
        return models[name].predict_proba(transform(name, x[None]))[0]

    start = perf_counter_ns()
    if direct:
        x = read(1, 15)
        scores = predict(full, x)
    else:
        x = read(1, 5)
        scores = predict(short, x)
        if isinstance(expand, float):
            expand = not reaches(gaps(scores[None])[0], expand)
        if expand:
            x = np.vstack((x, read(6, 15)))
            scores = predict(full, x)
    elapsed = perf_counter_ns() - start
    return {
        "ranges": "/".join(ranges),
        "fetched": len(x),
        "predictions": len(ranges),
        "scores": scores,
        "elapsed_ns": elapsed,
    }


def benchmark():
    data = load_development()
    study = fit_oof(data)
    full, short, report, masks = select(data, study)
    _, plans, _ = observation(data, study, full, short, masks)
    rng = np.random.default_rng(SEED)
    results = []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE obs(event,idx,a,b,c,d,e,f,PRIMARY KEY(event,idx)) WITHOUT ROWID")
        db.executemany(
            "INSERT INTO obs VALUES(?,?,?,?,?,?,?,?)",
            (
                (i, j, *row)
                for i, x in enumerate(data.signals.tolist())
                for j, row in enumerate(x, 1)
            ),
        )
        db.commit()
        db.execute("PRAGMA query_only=ON")
        for fold in range(SPEC["folds"]):
            models = {name: study.models[fold, name] for name in (short, full)}
            val = np.flatnonzero(data.folds == fold).tolist()
            observe(db, val[0], models, short, full, False, True)
            pairs = [(i, k) for i in val for k in plans]
            rng.shuffle(pairs)
            for i, k in pairs:
                allowed = bool(plans[k][i])
                flag = report[short]["rank57"] if k == "threshold" else allowed
                r = observe(db, i, models, short, full, k == "full", flag)
                expected = study.scores[full if allowed else short][i]
                require(
                    np.allclose(r.pop("scores"), expected, atol=1e-12, rtol=0)
                    and r["fetched"] == (15 if allowed else 5)
                    and r["predictions"] == 1 + int(allowed and k != "full"),
                    "Route and observed SQL differ",
                )
                results.append(
                    dict(order=len(results) + 1, plan=k, fold=fold, source_id=data.ids[i], **r)
                )
    timing = {}
    for k in plans:
        rows = [r for r in results if r["plan"] == k]
        t = np.array([r["elapsed_ns"] for r in rows]) / 1e6
        timing[k] = {
            "n": len(t),
            "mean_ms": t.mean(),
            "median_ms": np.median(t),
            "p95_ms": np.quantile(t, 0.95),
            "total_ms": t.sum(),
            "fetched": sum(r["fetched"] for r in rows),
            "calls": sum(r["predictions"] for r in rows),
        }
    return timing, results
