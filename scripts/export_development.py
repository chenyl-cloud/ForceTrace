"""Rebuild the development bundle from LP5, the split table and the original row order.

Run from the repository root. Nothing in the application imports this module.
"""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

LP5 = "0f327415504dccec9509a84f6fa7aea9ebc28e5fa85f2f00933c90565d51108d"


def export(raw, split, order):
    if sha256(raw.read_bytes()).hexdigest() != LP5:
        raise ValueError("LP5 checksum mismatch")
    with split.open(encoding="utf-8-sig") as f:
        folds = {
            int(row["source_id"]): int(row["dev_validation_fold"])
            for row in csv.DictReader(f)
            if row["split"] == "dev"
        }
    with order.open(encoding="utf-8-sig") as f:
        ids = [int(row["lp5_row"]) for row in csv.DictReader(f)]
    if len(ids) != 128 or len(set(ids)) != 128 or set(ids) != folds.keys():
        raise ValueError("Expected the same 128 development rows")
    if set(folds.values()) != set(range(5)) or set(ids).intersection((45, 46, 92)):
        raise ValueError("Unexpected fold or excluded row")
    tokens = raw.read_text(encoding="ascii").split()
    if len(tokens) != 164 * 91:
        raise ValueError("Invalid sample size")
    lines = []
    for idx in ids:
        offset = (idx - 1) * 91
        row = {
            "source_id": idx,
            "fold": folds[idx],
            "label": tokens[offset],
            "values": [int(t) for t in tokens[offset + 1 : offset + 91]],
        }
        lines.append(json.dumps(row, separators=(",", ":")))
    return ("\n".join(lines) + "\n").encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "split", "order", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    bundle = export(args.raw, args.split, args.order)
    with args.output.open("xb") as out:
        out.write(bundle)
    print("128 development rows, sha256", sha256(bundle).hexdigest())
