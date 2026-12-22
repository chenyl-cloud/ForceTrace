"""Independent checks on the saved, reviewed v0.2 evidence. No model server."""

import json

import pytest

from forcetrace.contracts import ROOT


def saved():
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((ROOT / "examples/deepseek_v02").glob("*.json"))
    ]


def test_saved_matrix_can_be_rebuilt_without_api_calls(dev, monkeypatch):
    from forcetrace.backend import Backend
    from forcetrace.recheck import audit

    def no_network(*args, **kwargs):
        pytest.fail("Offline audit attempted an API request")

    monkeypatch.setattr(Backend, "complete", no_network)
    assert audit(dev, saved()) == {
        "cases": 12,
        "pages": 6,
        "turns": 22,
        "first_pass": 22,
        "requests": 57,
        "windows": 16,
        "predictions": 13,
        "cards": 6,
        "retries": 2,
    }


@pytest.mark.parametrize(
    "fault",
    [
        "omitted",
        "duplicate",
        "profile",
        "backend",
        "reused_session",
        "observation",
        "model",
        "card",
        "usage",
    ],
)
def test_offline_audit_rejects_mixed_or_incomplete_evidence(dev, fault):
    from forcetrace.recheck import audit

    groups = saved()
    a, b = groups[:2]
    record = next(g["turns"][0] for g in groups if g["check"]["case"] == "D3")
    if fault == "omitted":
        groups.pop()
    elif fault == "duplicate":
        groups[1] = a
    elif fault == "profile":
        record["prompt_sha256"] = "old"
    elif fault == "backend":
        record["provider_calls"][-1]["model"] = "not-the-tested-model"
    elif fault == "reused_session":
        b["turns"][0]["session_id"] = a["turns"][0]["session_id"]
    elif fault == "observation":
        record["calls"][0]["output_summary"]["summary"]["Tx"]["max"] += 1
    elif fault == "model":
        record["calls"][1]["output_summary"]["model_version"] = "another-forest"
    elif fault == "card":
        record["cards_sha256"] = "stale"
    elif fault == "usage":
        record["provider_calls"][0]["usage"]["total_tokens"] += 1
    with pytest.raises(ValueError):
        audit(dev, groups)
