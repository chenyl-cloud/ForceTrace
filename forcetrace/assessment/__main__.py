"""Default operation is a public, offline archive check."""

import argparse
from pathlib import Path

from . import results, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rehearse", type=Path)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--refit", action="store_true")
    group.add_argument("--open-once", type=Path)
    group.add_argument("--rules", action="store_true")
    group.add_argument("--paid-deepseek", action="store_true")
    group.add_argument("--archive", action="store_true")
    group.add_argument("--private-check", action="store_true")
    a = parser.parse_args()
    if a.rehearse:
        study.browser(study.rehearsal(a.rehearse.resolve()), "rules")
    elif a.freeze:
        study.freeze()
    elif a.refit:
        study.refit()
    elif a.open_once:
        study.run_once(a.open_once)
    elif a.rules or a.paid_deepseek:
        study.run_arm("rules" if a.rules else "deepseek", a.paid_deepseek)
    elif a.archive:
        results.archive()
        results.verify_private()
    elif a.private_check:
        results.verify_private()
    else:
        results.verify_public()
    print("OK", study.ID)


if __name__ == "__main__":
    main()
