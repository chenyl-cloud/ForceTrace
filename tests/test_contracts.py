"""协议 v1.0 以仓库 contracts 为唯一运行时来源。"""

import json
from pathlib import Path

import pytest

from forcetrace.contracts import Invalid, check

EXAMPLES = json.loads(Path("contracts/examples.json").read_text(encoding="utf-8"))


def test_contract_examples_and_unexpected_inputs():
    for case in EXAMPLES["tools"]:
        check(case["name"], case["arguments"])
        check("result", case["result"])
        with pytest.raises(Invalid):
            check(case["name"], dict(case["arguments"], override=True))
        with pytest.raises(Invalid):
            check("result", dict(case["result"], evidence_id=""))
    for answer in EXAMPLES["answers"]:
        check("answer", answer)
        with pytest.raises(Invalid):
            check("answer", dict(answer, unverified=True))
    with pytest.raises(Invalid):
        check("read_window", {"points": 5.0, "event_id": "E7K2"})
    with pytest.raises(Invalid):
        check("read_window", {"points": 5, "event_id": "E7K2\n"})
