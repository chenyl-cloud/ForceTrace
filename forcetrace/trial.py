"""Development inference worker. Only predeclared development questions and fixture flags."""

import argparse
import json
import random
import sys
from hashlib import sha256
from pathlib import Path

from .agent import run
from .backend import DEEPSEEK_ENDPOINTS, Backend, Config
from .contracts import ROOT
from .profiles import CURRENT
from .rules import Rules
from .session import Session, now
from .storage import Development

QUESTIONS = ROOT / "experiments/v04/questions.json"
FIXTURE = ROOT / "artifacts/controlled-v04"


def write(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def perform(out, backend, store, controlled, *, probe=False):
    if (
        store.fixture
        or not controlled.fixture
        or store.profile is not CURRENT
        or controlled.profile is not CURRENT
        or store.version == controlled.version
    ):
        raise ValueError("开发工件或受控环境不匹配")
    blocked = {"forcetrace.prepare", "forcetrace.scoring", "forcetrace.research"}
    if __name__ == "__main__" and blocked.intersection(sys.modules):
        raise RuntimeError("推断与训练、评分须分离")
    entries = json.loads(QUESTIONS.read_text(encoding="utf8"))
    order = list(range(len(entries)))
    random.Random(42).shuffle(order)
    if probe:
        order = [0, 5]
    out.mkdir(parents=True, exist_ok=False)
    (out / "records").mkdir()
    root = Path(__file__).parent
    keys = [
        "agent.py",
        "system.txt",
        "interaction.txt",
        "rules.py",
        "session.py",
        "scope.py",
        "verifier.py",
        "trial.py",
        "backend.py",
        "profiles.py",
        "contracts.py",
        "policy.py",
        "storage.py",
    ]
    meta = {
        "started": now(),
        "mode": "connectivity" if probe else "development",
        "order": order,
        "seed": 42,
        "source": backend.source,
        "model": backend.config.model,
        "questions_sha256": sha256(QUESTIONS.read_bytes()).hexdigest(),
        "implementation": {k: sha256((root / k).read_bytes()).hexdigest() for k in keys},
    }
    write(out / "batch.json", meta)
    for index in order:
        entry = entries[index]
        session = Session(controlled if entry["fixture"] else store)
        turns = []
        for i, q in enumerate(entry["turns"]):
            result = run(
                session,
                backend,
                q,
                timeout_once=i == 0 and entry["timeout_once"],
                directory=out / "records",
                task_id="development",
            )
            turns.append(result.record["run_id"])
            print(
                index + 1,
                i + 1,
                result.record["status"],
                len(result.record["provider_calls"]),
                flush=True,
            )
        write(out / f"session-{index:02}.json", turns)
    write(out / "done.json", {"ended": now()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--deepseek", action="store_true", help="真实计费，仅使用核准接口")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.deepseek:
        cfg = Config.from_env()
        if cfg.base_url not in DEEPSEEK_ENDPOINTS or cfg.model != "deepseek-flash":
            raise ValueError("需要已批准的 DeepSeek 配置")
        planner = Backend(cfg)
    else:
        planner = Rules()
    perform(args.out, planner, Development.current(), Development(FIXTURE), probe=args.probe)
