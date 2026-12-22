import pytest
from streamlit.testing.v1 import AppTest

from forcetrace.contracts import ROOT


def test_page_can_start_without_credentials(monkeypatch, tmp_path):
    from forcetrace import storage

    monkeypatch.setattr(storage, "LIVE_ARTIFACTS", tmp_path)
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    page = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not page.exception
    assert "力迹" in page.title[0].value
    assert page.text_input[0].value == ""
    assert page.button(key="submit").disabled
    assert "last" not in page.session_state


def test_offline_form_real_calls_logging_and_switch(monkeypatch, tmp_path):
    from forcetrace import agent, storage
    from forcetrace.backend import Backend
    from forcetrace.prepare import build
    from forcetrace.profiles import CURRENT

    def no_http(*args, **kwargs):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(Backend, "complete", no_http)
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    build(tmp_path, profile=CURRENT)
    monkeypatch.setattr(storage, "LIVE_ARTIFACTS", tmp_path)
    monkeypatch.setattr(agent, "RUNS", tmp_path / "logs")
    page = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not page.exception and not page.button(key="submit").disabled
    assert page.radio(key="planner").options == ["本地规则"]
    page.button(key="preset_0").click().run()
    assert "E7K2" in page.text_input[0].value and "last" not in page.session_state
    page.button(key="submit").click().run()
    assert not page.exception
    result = page.session_state["last"]
    assert (
        result.path.is_file()
        and result.path.parent == tmp_path / "logs"
        and result.record["source"] == "rules"
    )
    assert result.answer and len(page.get("vega_lite_chart")) == 4
    page.button(key="clear").click().run()
    assert "last" not in page.session_state and "session" not in page.session_state
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9101")
    monkeypatch.setenv("LLM_MODEL", "offline-test")
    page.run()
    assert page.radio(key="planner").value == "本地规则"
    page.text_input[0].set_value("检查 E7K2 前五点是否齐全")
    page.button(key="submit").click().run()
    assert "last" in page.session_state and not page.metric
    page.radio(key="planner").set_value("本地模型").run()
    assert "last" not in page.session_state and "session" not in page.session_state
    assert not page.get("vega_lite_chart")


def test_credential_free_replay_uses_only_the_selected_window(monkeypatch, dev):
    """Historical traces never become an active real session. No network or new run."""
    from forcetrace import storage
    from forcetrace.backend import Backend

    def unexpected(*args, **kwargs):
        raise AssertionError("Offline preview contacted a provider")

    monkeypatch.setattr(Backend, "complete", unexpected)
    monkeypatch.setattr(storage, "ARTIFACTS", dev.path)
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    requests = []
    original = storage.Development.fetch

    def checked(self, event, first, last):
        requests.append((event, first, last))
        return original(self, event, first, last)

    monkeypatch.setattr(storage.Development, "fetch", checked)
    page = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not requests
    for key, n, metrics in (("demo_D2", 5, 0), ("demo_D3", 15, 3)):
        page.button(key=key).click().run()
        assert not page.exception
        assert len(page.get("vega_lite_chart")) == 2
        assert len(page.metric) == metrics
        assert any("离线回放" in x.value for x in page.info)
        assert "last" not in page.session_state and "session" not in page.session_state
        assert requests[-1] == ("E7K2", 1, n)
        assert page.table[-1].value.set_index("通道").loc["Fz", "最小"] == (
            -222 if n == 5 else -406
        )
        if n == 15:
            assert page.table[0].value.iloc[0].to_dict() == {
                "标签": "底部碰撞",
                "模型得分": "0.65625",
            }
    assert requests == [("E7K2", 1, 5), ("E7K2", 1, 15)]


@pytest.mark.parametrize("case", ["D2", "D3"])
def test_chart_and_numeric_evidence_must_agree_with_the_selected_window(dev, case, monkeypatch):
    from forcetrace import storage
    from forcetrace.selfcheck import replay
    from forcetrace.smoke import page_issues

    monkeypatch.setattr(storage, "ARTIFACTS", dev.path)
    page = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    page.button(key="demo_" + case).click().run()
    record, signal = replay(dev, case)
    assert not page_issues(page, record, signal)
    wrong_signal = signal.copy()
    wrong_signal[1, 4] += 1
    assert page_issues(page, record, wrong_signal)
    record["calls"][0]["output_summary"]["summary"]["Fz"]["min"] += 1
    assert page_issues(page, record, signal)
