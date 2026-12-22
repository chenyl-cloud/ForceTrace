import numpy as np
import pytest

from forcetrace.storage import LABELS


def test_isolated_reconstruction_quarantines_conflicts_merges_copies_and_splits_in_order():
    from scripts.reconstruct_lp5 import from_blocks, parse, reconstruct

    # Artificial readings only, never load the mixed-source LP5 file.
    rows = [(LABELS[i % 5], [i] * 90) for i in range(1, 165)]
    rows[91] = rows[71]
    rows[45] = (LABELS[1], rows[44][1])
    synthetic = "\n".join(k + "\n" + " ".join(map(str, x)) for k, x in rows).encode("ascii")
    assert parse(synthetic) == rows
    with pytest.raises(ValueError, match="checksum"):
        reconstruct(synthetic)
    data, audit = from_blocks(parse(synthetic))
    assert audit == {"merged": [[72, 92]], "conflicting": [[45, 46]], "unique_clean": 161}
    assert len(data) == len({r["source_id"] for r in data}) == 128
    assert not {45, 46, 92}.intersection(r["source_id"] for r in data)
    assert sorted(np.bincount([r["fold"] for r in data])) == [25, 25, 26, 26, 26]
    assert data == from_blocks(rows)[0]
    rows[9] = (LABELS[1], [False] * 90)
    with pytest.raises(ValueError):
        from_blocks(rows)


def test_development_file_must_match_exact_folds_and_digest():
    from hashlib import sha256

    from forcetrace.prepare import DIGEST
    from forcetrace.research.data import load_development, validate
    from scripts.reconstruct_lp5 import serialize

    data = load_development()
    assert data.signals.shape == (128, 15, 6)
    assert np.bincount(data.folds).tolist() == [26, 26, 26, 25, 25]
    assert sha256(serialize(data.rows)).hexdigest() == DIGEST
    for change in (
        {"fold": 4 - data.rows[0]["fold"] if data.rows[0]["fold"] != 2 else 1},
        {"source_id": data.rows[1]["source_id"]},
        {"values": data.rows[1]["values"]},
        {"values": data.rows[1]["values"][:30] + [5] * 60},
        {"label": "other"},
    ):
        with pytest.raises(ValueError):
            validate([dict(data.rows[0], **change)] + data.rows[1:])


def test_five_models_are_out_of_fold_and_reproduce_pilot_without_tail_access():
    from forcetrace.estimators import transform
    from forcetrace.research.data import load_development
    from forcetrace.research.fit import fit_oof

    data = load_development()
    study = fit_oof(data)
    assert set(study.scores) == {"default", "balanced", "sigmoid", "raw", "stats"}
    for scores in study.scores.values():
        assert scores.shape == (128, 5)
        assert np.allclose(scores.sum(axis=1), 1)
    for k, entry in enumerate(study.splits):
        assert set(entry["train_ids"]).isdisjoint(entry["validation_ids"])
        all_inner = []
        for inner in entry["inner"]:
            assert set(inner["fit"]).isdisjoint(inner["calibrate"])
            assert sorted(inner["fit"] + inner["calibrate"]) == sorted(entry["train_ids"])
            all_inner += inner["calibrate"]
        assert sorted(all_inner) == sorted(entry["train_ids"])
        assert set(entry["validation_ids"]) == set(data.ids[data.folds == k])
    assert (study.scores["default"].argmax(axis=1) == data.y).sum() == 98
    assert study.scores["default"][data.ids == 115, 0].item() == 0.65625
    raw = transform("raw", data.signals[:, :5])
    assert raw.shape == (128, 30)
    assert np.array_equal(raw[0], data.rows[0]["values"][:30])
    with pytest.raises(ValueError):
        transform("raw", data.signals)
    with pytest.raises(ValueError):
        transform("stats", data.signals)


def test_calibration_counts_confident_errors_and_top_ties():
    from sklearn.metrics import f1_score, log_loss

    from forcetrace.research.metrics import describe, macro, ranks

    y = np.arange(5)
    p = np.eye(5, dtype=float)
    p[0] = [0.5, 0.5, 0, 0, 0]
    p[3] = [0.8, 0, 0, 0.2, 0]
    r = describe(y, p)
    assert r["correct"] == 4 and r["top2"] == 5 and r["tied"] == 1
    assert r["brier"] == pytest.approx((0.5 + 1.28) / 5)
    assert r["log_loss"] == pytest.approx(log_loss(y, p))
    assert [b["n"] for b in r["reliability"]] == [0, 0, 1, 0, 4]
    assert r["macro_f1"] == pytest.approx(f1_score(y, ranks(p)[:, 0], average="macro"))
    assert np.allclose(macro(y, np.stack([y, 4 - y])), [1, 0.2])


def test_budget_tie_break_only_looks_at_prefix_and_threshold_keeps_tie_intact():
    from forcetrace.research.routing import budget_masks

    fixed, actual, cut = budget_masks(
        np.array([0.3, 0.2, 0.1, 0.2 + 1e-16, 0.2]), ["z", "c", "d", "a", "b"], 3
    )
    assert np.flatnonzero(fixed).tolist() == [2, 3, 4]
    assert np.flatnonzero(actual).tolist() == [2]
    assert cut == pytest.approx(0.2)


def test_policy_counts_fallbacks_ties_and_undefined_risk():
    from forcetrace.research.grading import grade

    scores = np.array(
        [[0, 0, 0.30, 0.28, 0.42], [0, 0, 0.4, 0.4, 0.2], [0, 0.5, 0, 0, 0.5], [0, 0, 0.6, 0.4, 0]]
    )
    report, decisions, curve = grade(np.array([2, 3, 1, 3]), scores)
    assert report["fine"] == 0.1 and report["coverage_reached"] is False
    d = report["comparison"]["D"]
    assert (d["fine"], d["family"], d["review"]) == (1, 2, 1)
    assert d["fine_error"] == 1 and d["family_error"] == 0
    assert report["comparison"]["A"]["family_error"] is None
    assert decisions["D"] == ["family", "family", "review", "fine"]
    assert report["comparison"]["B"]["fine"] == 1
    assert len([r for r in curve if r["name"] == "D"]) == 5


def test_shuffles_are_whole_channel_and_within_validation_only():
    from forcetrace.research.analysis import exchanged

    signals = np.arange(3 * 5 * 6).reshape(3, 5, 6)
    result = exchanged(signals, 2, [2, 0, 1])
    assert np.array_equal(result[:, :, 2], signals[[2, 0, 1], :, 2])
    assert np.array_equal(np.delete(result, 2, axis=2), np.delete(signals, 2, axis=2))
    assert not np.shares_memory(result, signals)
    with pytest.raises(ValueError):
        exchanged(signals, 2, [0, 0, 2])


def test_artifact_roundtrip_and_refuse_modified_oof(tmp_path):
    from forcetrace.research.run import reproduce, verify

    destination = tmp_path / "study"
    reproduce(destination)
    info = verify(destination)
    assert info["oof"] == 640 and info["folds"] == 5 and info["permutations"] == 240
    with pytest.raises(FileExistsError):
        reproduce(destination)
    path = destination / "oof.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="oof.csv"):
        verify(destination)


def test_benchmark_counts_fetched_rows_and_rejects_incomplete_tail():
    import sqlite3
    from contextlib import closing

    from forcetrace.estimators import fit
    from forcetrace.research.benchmark import observe
    from forcetrace.research.data import load_development

    d = load_development()
    ix = d.folds != 1
    signals = d.signals[d.ids == 115][0]
    short = fit("raw", d.signals[:, :5][ix], np.array(LABELS)[d.y[ix]])[0]
    full = fit("balanced", d.signals[ix], np.array(LABELS)[d.y[ix]])[0]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table obs(event,idx,a,b,c,d,e,f)")
        db.executemany(
            "insert into obs values(?,?,?,?,?,?,?,?)",
            [(1, i, *row) for i, row in enumerate(signals.tolist(), 1)],
        )
        models = {"raw": short, "balanced": full}
        short_result = observe(db, 1, models, "raw", "balanced", False, False)
        assert short_result["ranges"] == "1-5" and short_result["fetched"] == 5
        result = observe(db, 1, models, "raw", "balanced", False, True)
        assert result["ranges"] == "1-5/6-15" and result["fetched"] == 15
        assert result["predictions"] == 2 and len(result["scores"]) == 5
        direct = observe(db, 1, models, "raw", "balanced", True, False)
        assert direct["ranges"] == "1-15" and direct["predictions"] == 1
        assert np.array_equal(result["scores"], direct["scores"])
        db.execute("delete from obs where idx=13")
        assert observe(db, 1, models, "raw", "balanced", False, False)["fetched"] == 5
        with pytest.raises(ValueError):
            observe(db, 1, models, "raw", "balanced", False, True)


def test_archived_controls_have_recomputable_draws_and_time_logs():
    from forcetrace.research.audit import audit_controls

    result = audit_controls()
    assert result["rows"] == 128 and result["paired_draws"] == 10000
    assert result["timed"] == 6 * 128 and result["policies"] == 4


def test_reliability_and_permutation_plots_match_their_archived_points():
    from xml.etree import ElementTree as ET

    from forcetrace.research.charts import figures
    from forcetrace.research.data import STUDY

    for name, svg in figures().items():
        root = ET.fromstring(svg)
        assert (STUDY / name).read_text(encoding="utf-8") == svg
        if name == "reliability.svg":
            assert len(root.findall(".//{*}circle")) == 19
        else:
            assert len(root.findall(".//{*}circle")) == 12


def test_previous_lock_requires_identical_dependencies(tmp_path):
    from forcetrace.research.run import ROOT, digest, study_lock

    p = tmp_path / "uv.lock"
    data = (ROOT / "uv.lock").read_text(encoding="utf8")
    p.write_text(data, encoding="utf8")
    assert (
        digest(study_lock(p)) == "6e98be7f28623f386a344e618c091e29dac2dfcd8088438abb314598536b1eca"
    )
    p.write_text(data.replace('version = "2.4.3"', 'version = "2.4.2"'), encoding="utf8")
    with pytest.raises(ValueError, match="lock"):
        study_lock(p)
