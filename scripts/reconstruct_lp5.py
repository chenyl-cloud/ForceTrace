"""Isolated provenance utility. Do not run on mixed raw data during development."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from forcetrace.prepare import DIGEST
from forcetrace.storage import LABELS
from scripts.export_development import LP5


def from_blocks(rows):
    """Return development rows only. Block indices refer to the original 1-based order."""
    if len(rows) != 164:
        raise ValueError("LP5 requires 164 blocks")
    groups = {}
    for i, (label, values) in enumerate(rows, 1):
        if (
            label not in LABELS
            or len(values) != 90
            or any(type(v) is not int or v < -(2**31) or v >= 2**31 for v in values)
        ):
            raise ValueError("Invalid LP5 row")
        key = sha256(np.asarray(values, dtype="<i4").tobytes()).digest()
        groups.setdefault(key, []).append(i)
    keep, merged, conflicting = [], [], []
    for ids in groups.values():
        if len({rows[i - 1][0] for i in ids}) > 1:
            conflicting.append(ids)
            continue
        keep.append(ids[0])
        if len(ids) > 1:
            merged.append(ids)
    if len(keep) != 161 or len({tuple(rows[i - 1][1][:30]) for i in keep}) != 161:
        raise ValueError("Unexpected clean size or duplicate prefix")
    dev, _ = train_test_split(
        keep, test_size=0.2, random_state=42, stratify=[rows[i - 1][0] for i in keep]
    )
    labels = [rows[i - 1][0] for i in dev]
    folds = np.full(len(dev), -1)
    for fold, (_, val) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(dev, labels)
    ):
        folds[val] = fold
    return [
        {"source_id": i, "fold": int(folds[j]), "label": labels[j], "values": rows[i - 1][1]}
        for j, i in enumerate(dev)
    ], {"merged": merged, "conflicting": conflicting, "unique_clean": len(keep)}


def parse(raw):
    tokens = raw.decode("ascii").split()
    if len(tokens) != 164 * 91:
        raise ValueError("Malformed LP5")
    return [(tokens[i], list(map(int, tokens[i + 1 : i + 91]))) for i in range(0, len(tokens), 91)]


def serialize(records):
    return b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode("ascii") for r in records)


def reconstruct(raw):
    if sha256(raw).hexdigest() != LP5:
        raise ValueError("LP5 checksum mismatch")
    data, audit = from_blocks(parse(raw))
    output = serialize(data)
    if (
        audit["merged"] != [[72, 92]]
        or audit["conflicting"] != [[45, 46]]
        or sha256(output).hexdigest() != DIGEST
    ):
        raise ValueError("Cleaning or split differs from the sealed baseline")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-reconstruction", action="store_true", required=True)
    parser.add_argument("raw", type=Path)
    parser.add_argument("new_output", type=Path)
    args = parser.parse_args()
    result = reconstruct(args.raw.read_bytes())
    with args.new_output.open("xb") as out:
        out.write(result)
    print("Verified development subset", DIGEST)
