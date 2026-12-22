"""Regression checks for development acceptance. Synthetic negative cases only."""

from copy import deepcopy

from forcetrace.smoke import assess


def test_incomplete_evidence_is_not_a_successful_d3():
    record = {
        "source": "llm_local",
        "status": "verified",
        "proposals": [],
        "calls": [],
        "answer": {"kind": "assessment"},
        "provider_calls": [],
    }
    assert assess("D3", [record])
    altered = deepcopy(record)
    altered["source"] = "test_http"
    assert assess("D3", [altered])


def test_offline_recheck_of_actual_page_traces_detects_broken_link():
    import json

    from forcetrace.contracts import ROOT

    for case in ("D2", "D3"):
        for suffix in ("", "_2"):
            path = ROOT / "examples" / f"dev_{case.lower()}{suffix}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            assert not assess(case, [record])
            assert record["mode"] == "development"
            assert all(
                row["output_summary"]["window_ref"].startswith("link_") for row in record["calls"]
            )
            broken = deepcopy(record)
            broken["calls"][0]["output_summary"]["fetched_points"] = 10
            assert assess(case, [broken])
            if case == "D3":
                broken = deepcopy(record)
                broken["calls"][1]["output_summary"]["window_ref"] = "link_changed"
                assert assess(case, [broken])


def test_wrong_classification_evidence_cannot_be_accepted_in_saved_results():
    import json

    from forcetrace.contracts import ROOT

    record = json.loads((ROOT / "examples" / "dev_d3.json").read_text(encoding="utf-8"))
    record["calls"][1]["output_summary"]["scores"]["bottom_collision"] = 0.03
    assert assess("D3", [record])


def test_local_recompute_against_saved_llm_evidence(dev):
    from forcetrace.selfcheck import recheck

    assert recheck(dev) == {"traces": 4, "windows": 4, "predictions": 2}


def test_acceptance_rejects_other_requests_and_missing_or_blocked_evidence():
    import json

    from forcetrace.contracts import ROOT

    record = json.loads((ROOT / "examples" / "dev_d3.json").read_text(encoding="utf-8"))
    for key, val in (("user_input", "指定一个别的事件"), ("mode", "formal"), ("fixture", True)):
        broken = deepcopy(record)
        broken[key] = val
        assert assess("D3", [broken])
    broken = deepcopy(record)
    broken["calls"][0]["blocked"] = True
    assert assess("D3", [broken])
    broken = deepcopy(record)
    broken["calls"][0]["code"] = "timeout"
    assert assess("D3", [broken])
    assert assess("D3", [{}])
