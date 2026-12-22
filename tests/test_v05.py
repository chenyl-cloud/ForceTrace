import pytest

from forcetrace.assessment.study import reserve


def test_one_time_entry_keeps_failure_receipt(tmp_path):
    slot = tmp_path / "opened"
    with pytest.raises(RuntimeError):
        reserve(slot, {"protocol": "synthetic"})
        raise RuntimeError("interrupted")
    with pytest.raises(FileExistsError):
        reserve(slot, {"protocol": "replacement"})
    assert "synthetic" in (slot / "started.json").read_text()


def test_runtime_has_no_answers_and_sql_slices(tmp_path):
    import sqlite3

    from forcetrace.assessment.study import stage
    from forcetrace.storage import Development

    db_path = tmp_path / "runtime"
    rows = {"EA01": {"values": list(range(90)), "label": "classified", "source_id": 451}}
    qs = [{"turns": ["检查 EA01"], "fixture": False, "timeout_once": False}]
    conditions = {"notes": {}, "missing": "EX00", "invalid": "EX01"}
    stage(db_path, rows, qs, conditions)
    assert not (db_path / "forcetrace/scoring.py").exists()
    assert not (db_path / "forcetrace/assessment/study.py").exists()
    assert not (db_path / "data").exists()
    with sqlite3.connect(db_path / "clean/events.sqlite") as db:
        assert {r[0] for r in db.execute("select name from sqlite_master where type='table'")} == {
            "meta",
            "samples",
        }
        assert [r[1] for r in db.execute("pragma table_info(samples)")] == [
            "event_id",
            "sample_idx",
            "Fx",
            "Fy",
            "Fz",
            "Tx",
            "Ty",
            "Tz",
        ]
        version = db.execute("select version from meta").fetchone()[0]
    store = object.__new__(Development)
    store.version, store.path = version, db_path / "clean"
    assert store.fetch("EA01", 1, 5).flatten().tolist() == list(range(30))
    assert store.fetch("EA01", 6, 15).flatten().tolist() == list(range(30, 90))
    with pytest.raises(ValueError):
        stage(tmp_path / "injected", rows, [{**qs[0], "goals": ["full"]}], conditions)


def test_missing_turns_count_as_failures():
    from forcetrace.assessment.analysis import assess, grader

    judge = grader({}, {})
    q = [{"turns": ["测试"], "fixture": False, "timeout_once": False}]
    targets = [{"goals": ["dataset"], "group": "single", "stratum": "knowledge"}]
    records = assess(judge, q, targets, {})
    assert len(records) == 3
    assert not any(r["success"] or r["tools_ok"] for r in records)
    assert sum(r["needs_tools"] for r in records) == 3


def test_locked_threshold_is_not_reselected():
    import numpy as np

    from forcetrace.assessment.analysis import model_results

    y = np.arange(5)
    prefix = np.tile([0.615625, 0.384375, 0, 0, 0], (5, 1))
    prefix[0, :2] = [0.55, 0.45]
    full = np.tile([0, 0, 0.30, 0.28, 0.42], (5, 1))
    result = model_results(y, prefix, full)
    assert result["routing"]["adaptive"]["supplements"] == 1
    assert result["routing"]["adaptive"]["points"] == 35
    assert result["policies"]["D"]["family"] == 5
    assert result["policies"]["D"]["fine_error"] is None
    assert result["policies"]["D"]["false_normal"] == 0
    assert result["policies"]["A"]["false_normal"] == 4


def test_queue_resumes_after_started_task_without_reissuing_requests(tmp_path):
    from forcetrace.assessment.runtime import schedule

    q = [{"turns": ["合成甲", "合成乙"], "fixture": False, "timeout_once": False}]
    assert len(schedule(q, tmp_path)) == 6
    (tmp_path / "0-0-0").mkdir()
    assert schedule(q, tmp_path)[0][:3] == (1, 0, 0)
    assert len(schedule(q, tmp_path)) == 4


def test_run_reader_rejects_multiple_results_for_one_turn(tmp_path):
    from forcetrace.assessment.analysis import read_arm
    from forcetrace.assessment.study import save

    path = tmp_path / "runs" / "rules" / "0-0-0"
    path.mkdir(parents=True)
    for k in ("a", "b"):
        save(path / (k + ".json"), {})
    with pytest.raises(ValueError, match="duplicate"):
        read_arm(tmp_path, "rules", [{"turns": ["x"]}])


def test_replacing_frozen_source_is_detected(tmp_path):
    from forcetrace.assessment.study import digest, verify_files

    p = tmp_path / "inputs"
    p.write_text("real")
    manifest = {"inputs": digest(p)}
    verify_files(tmp_path, manifest)
    p.write_text("changed")
    with pytest.raises(ValueError):
        verify_files(tmp_path, manifest)


def test_aggregate_counts_attempts_without_pseudo_replicates():
    from forcetrace.assessment.analysis import assess, grader, summarize

    questions = [{"turns": ["x"], "fixture": False, "timeout_once": False}]
    marks = assess(
        grader({}, {}),
        questions,
        [{"goals": ["limits"], "group": "single", "stratum": "knowledge"}],
        {},
    )
    summary = summarize(marks, {}, {})
    assert summary["tasks"] == 3 and summary["passed"] == 0
    assert summary["stability"] == {"0": 1, "1": 0, "2": 0, "3": 0}
    assert summary["turns"] == 3 and summary["missing"] == 3
    assert summary["elapsed_task_ms"]["n"] == 0
