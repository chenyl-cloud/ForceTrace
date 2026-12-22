"""Rebuild the user-facing runtime exclusively from the public development subset."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ..assessment.study import STUDY, digest, load, save, train
from ..prepare import DEV_ALIASES, build
from ..profiles import CURRENT
from ..research.data import load_development
from . import DEMO_HASH, FORMAL_HASH, HOME


def write_database(folder, data):
    folder.mkdir()
    aliases = {v: k for k, v in DEV_ALIASES.items()}
    # Rank unique five-point fingerprints, never labels, source order or later points.
    records = {}
    for i, (_, row) in enumerate(sorted(zip(data.prefixes, data.rows, strict=True)), 1):
        alias = aliases.get(row["source_id"], f"E{i:03}")
        records[alias] = row["values"]
    if len(records) != 128:
        raise ValueError("Event aliases collide")
    path = folder / "events.sqlite"
    version = "lp5-replay-v11"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE meta(version TEXT NOT NULL)")
        db.execute("INSERT INTO meta VALUES(?)", (version,))
        db.execute(
            "CREATE TABLE samples(event_id TEXT, sample_idx INTEGER, "
            "Fx INTEGER, Fy INTEGER, Fz INTEGER, Tx INTEGER, Ty INTEGER, Tz INTEGER, "
            "PRIMARY KEY(event_id, sample_idx)) WITHOUT ROWID"
        )
        db.executemany(
            "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)",
            (
                (event, t + 1, *values[6 * t : 6 * t + 6])
                for event, values in records.items()
                for t in range(15)
            ),
        )
    save(
        folder / "db.json", {"version": version, "events": sorted(records), "sha256": digest(path)}
    )


def prepare(home=HOME):
    home.mkdir(mode=0o700, exist_ok=True, parents=True)
    receipt = load(STUDY / "refit.json")
    if digest(STUDY / "freeze.json") != receipt["freeze"]:
        raise ValueError("Mismatched refit protocol")
    data = load_development()
    with TemporaryDirectory(dir=home) as scratch:
        tmp = Path(scratch)
        train(tmp, data.signals, [r["label"] for r in data.rows])
        if (
            {p.name: digest(p) for p in tmp.iterdir()} != receipt["models"]
            or load(tmp / "model.json") != receipt["configuration"]
            or digest(tmp / "models.joblib") != FORMAL_HASH
        ):
            raise ValueError("Formal model differs from v0.5. Check platform and locked versions.")
        write_database(tmp / "clean", data)
        demo = build(tmp / "demo", profile=CURRENT)
        if demo["model_sha256"] != DEMO_HASH:
            raise ValueError("Fold model differs from the reference build")
        for path in sorted(tmp.rglob("*")):
            if path.is_file():
                dst = home / path.relative_to(tmp)
                if dst.parent.is_symlink() or home.is_symlink():
                    raise ValueError("Refusing a linked destination")
                dst.parent.mkdir(exist_ok=True)
                path.replace(dst)


if __name__ == "__main__":
    prepare()
    print("正式模型 128 条，已与 v0.5 重训凭证逐字节核对。折外模型 102 条，演示记录 6 条。")
