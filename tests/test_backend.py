import json

import httpx
import pytest

from forcetrace.backend import Backend, BackendError, Config


def test_real_protocol_forwards_tool_call_and_retries_transient_http_once():
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(429)
        tool = {
            "id": "1",
            "type": "function",
            "function": {"name": "read_window", "arguments": '{"event_id":"E7K2","points":15}'},
        }
        return httpx.Response(
            200,
            json={
                "model": "test-id",
                "choices": [
                    {"message": {"role": "assistant", "content": None, "tool_calls": [tool]}}
                ],
                "usage": {
                    "prompt_tokens": 23,
                    "prompt_cache_hit_tokens": 10,
                    "prompt_cache_miss_tokens": 13,
                    "unknown": "omit",
                },
            },
        )

    config = Config("http://127.0.0.1:18081/v1", "test-id")
    adapter = Backend(config, transport=httpx.MockTransport(respond))
    calls_log = []
    msg = adapter.complete([{"role": "user", "content": "复盘 E7K2"}], calls_log)
    assert msg["tool_calls"][0]["function"]["name"] == "read_window"
    assert calls[0]["tools"] == calls[1]["tools"]
    assert len(calls[0]["tools"]) == 3
    assert [row["status"] for row in calls_log] == [429, 200]
    assert calls_log[1]["usage"] == {
        "prompt_tokens": 23,
        "prompt_cache_hit_tokens": 10,
        "prompt_cache_miss_tokens": 13,
    }


@pytest.mark.parametrize(
    "url",
    [
        "http://network.example/v1",
        "https://foo:password@server/v1",
        "https://example.org/v1?api_key=abc",
        "file:///tmp/x",
    ],
)
def test_do_not_use_untrusted_transport(url):
    with pytest.raises(ValueError):
        Config(url, "test-id", "synthetic")


def test_provider_error_does_not_expose_credentials():
    config = Config("https://example.org/v1", "test-id", "fake-key-123")
    backend = Backend(
        config, transport=httpx.MockTransport(lambda r: httpx.Response(401, text="fake-key-123"))
    )
    history = []
    with pytest.raises(BackendError) as err:
        backend.complete([], history)
    assert len(history) == 1 and "fake-key-123" not in str(history) + str(err.value) + repr(config)


def test_deepseek_credentials_enable_native_tools_only_at_the_official_endpoint(monkeypatch):
    for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-token")
    cfg = Config.from_env()
    assert cfg.model == "deepseek-flash"
    assert "synthetic-token" not in repr(cfg)

    def respond(request):
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert request.headers["authorization"] == "Bearer synthetic-token"
        body = json.loads(request.content)
        assert body["thinking"] == {"type": "disabled"}
        assert body["response_format"] == {"type": "json_object"}
        assert len(body["tools"]) == 3 and body["stream"] is False
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "{}",
                            "reasoning_content": "private",
                        }
                    }
                ]
            },
        )

    history = []
    assert Backend(cfg, transport=httpx.MockTransport(respond)).complete([], history) == {
        "role": "assistant",
        "content": "{}",
    }
    assert history[0]["model"] is None  # The service did not report a snapshot.


@pytest.mark.parametrize(
    "base",
    [
        "https://api.deepseek.com.example.com",
        "https://api.deepseek.com:8443",
        "https://api.deepseek.com/untrusted",
    ],
)
def test_cloud_key_cannot_move_to_a_different_service(monkeypatch, base):
    monkeypatch.setenv("LLM_BASE_URL", base)
    monkeypatch.setenv("LLM_MODEL", "custom")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-token")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError):
        Config.from_env()


def test_local_development_cannot_inherit_a_cloud_key(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:18081/v1")
    monkeypatch.setenv("LLM_MODEL", "forcetrace-local")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-token")
    monkeypatch.setenv("LLM_API_KEY", "synthetic-shared-token")
    cfg = Config.from_env()
    assert cfg.local and cfg.key == ""

    def respond(request):
        assert "authorization" not in request.headers
        assert "thinking" not in json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
        )

    Backend(cfg, transport=httpx.MockTransport(respond)).complete([], [])


def test_explicit_legacy_key_with_official_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com/v1/")
    monkeypatch.setenv("LLM_MODEL", "deepseek-flash")
    monkeypatch.setenv("LLM_API_KEY", "synthetic-shared-token")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert Config.from_env().key == "synthetic-shared-token"
