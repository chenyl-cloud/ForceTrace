"""One fixed, development-only experiment. No credentials or access to mixed datasets."""

import argparse
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy
import sklearn

from .audit import audit_controls
from .benchmark import benchmark
from .data import STUDY, require
from .run import RESULTS, digest, dump, reproduce, table, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", type=Path, metavar="NEW_DIRECTORY")
    group.add_argument("--time", type=Path, metavar="NEW_DIRECTORY")
    group.add_argument(
        "--verify", action="store_true", help="Check archived results without fitting"
    )
    args = parser.parse_args()
    if args.write:
        report = reproduce(args.write)
        print(report["selection"], verify(args.write))
    elif args.time:
        if args.time.exists():
            raise FileExistsError(args.time)
        verify(RESULTS)
        start = datetime.now(UTC).isoformat()
        timing, detail = benchmark()
        args.time.mkdir(parents=True, exist_ok=False)
        table(args.time / "timing.csv", detail)
        dump(
            args.time / "timing.json",
            {
                "started": start,
                "ended": datetime.now(UTC).isoformat(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "numpy": numpy.__version__,
                "sklearn": sklearn.__version__,
                "seed": 42,
                "timing": timing,
                "experiment": digest(RESULTS / "checksums.json"),
                "measurement": digest(args.time / "timing.csv"),
            },
        )
        print(timing)
    else:
        print("开发集归档核查", verify(RESULTS))
        print("独立核算分级、随机对照与耗时", audit_controls())
        if not args.verify:
            with TemporaryDirectory() as tmp:
                dest = Path(tmp) / "replication"
                reproduce(dest)
                verify(dest)
                for file in sorted(RESULTS.iterdir()):
                    require(digest(file) == digest(dest / file.name), "重算差异 " + file.name)
            print("五折重训、校准、决策和随机实验均与归档逐字节一致", STUDY.name)


if __name__ == "__main__":
    main()
