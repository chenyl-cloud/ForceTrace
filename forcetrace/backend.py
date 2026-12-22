"""The sole external interface, OpenAI-compatible Chat Completions with native tools."""

import os
import re
from dataclasses import dataclass, field
from time import monotonic, sleep
from urllib.parse import urlsplit

import httpx

from .contracts import TOOLS

DEEPSEEK_BASE = "https://api.deepseek.com"
DEEPSEEK_ENDPOINTS = {DEEPSEEK_BASE, DEEPSEEK_BASE + "/v1"}


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    base_url: str
    model: str
    key: str = field(default="", repr=False)

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (
            not self.model
            or not url.hostname
            or url.query
            or url.fragment
            or url.username
            or url.password
            or not re.fullmatch("[A-Za-z0-9_./:-]{1,120}", self.model)
            or not (url.scheme == "https" or url.scheme == "http" and self.local)
        ):
            raise ValueError("请检查接口地址与模型名。非本机接口须用 HTTPS。")
        if not self.local and not self.key:
            raise ValueError("请仅在本机配置接口密钥")

    @property
    def local(self):
        return urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}

    @classmethod
    def from_env(cls):
        vendor_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        base = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
        if not base and vendor_key:
            base = DEEPSEEK_BASE
        key = os.getenv("LLM_API_KEY", "").strip()
        model = os.getenv("LLM_MODEL", "").strip()
        if base in DEEPSEEK_ENDPOINTS:
            key = vendor_key or key
            model = model or "deepseek-flash"
        elif urlsplit(base).hostname in {"localhost", "127.0.0.1", "::1"}:
            key = ""
        return cls(base, model, key)


class Backend:
    def __init__(self, config: Config, *, transport=None):
        self.config = config
        self.transport = transport
        self.source = "test_http" if transport else "llm_local" if config.local else "llm_remote"

    def complete(self, messages, history, *, deadline=None, allow_tools=True):
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 900,
            "stream": False,
        }
        if self.config.base_url.rstrip("/") in DEEPSEEK_ENDPOINTS:
            # The non-thinking tool protocol requires no reasoning trace in later requests.
            payload["thinking"] = {"type": "disabled"}
            payload["response_format"] = {"type": "json_object"}
        if allow_tools:
            payload.update(tools=TOOLS, tool_choice="auto")
        headers = {}
        if self.config.key:
            headers["Authorization"] = "Bearer " + self.config.key
        for attempt in (1, 2):
            start = monotonic()
            timeout = min(30, deadline - start) if deadline else 30
            if timeout <= 0:
                raise BackendError("timeout")
            meta = {
                "attempt": attempt,
                "status": "network_error",
                "response_format": payload.get("response_format", {}).get("type", "text"),
                "tools_enabled": allow_tools,
                "thinking": payload.get("thinking", {}).get("type"),
                "max_tokens": payload["max_tokens"],
            }
            try:
                with httpx.Client(
                    transport=self.transport,
                    timeout=timeout,
                    trust_env=False,
                    follow_redirects=False,
                ) as client:
                    res = client.post(
                        self.config.base_url.rstrip("/") + "/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                meta["status"] = res.status_code
                if res.status_code == 200:
                    obj = res.json()
                    meta["model"] = obj.get("model")
                    usage = obj.get("usage") or {}
                    meta["usage"] = {
                        k: v
                        for k, v in usage.items()
                        if k
                        in (
                            "prompt_tokens",
                            "completion_tokens",
                            "total_tokens",
                            "prompt_cache_hit_tokens",
                            "prompt_cache_miss_tokens",
                        )
                        and type(v) is int
                    }
                    msg = obj["choices"][0]["message"]
                    if msg.get("role") != "assistant":
                        raise BackendError("backend_error")
                    # Do not store or replay a provider's reasoning trace.
                    return {k: msg[k] for k in ("role", "content", "tool_calls") if k in msg}
                if res.status_code not in (408, 429, 500, 502, 503, 504):
                    raise BackendError("backend_error")
                code = "rate_limited" if res.status_code == 429 else "backend_error"
            except httpx.TimeoutException:
                code = meta["status"] = "timeout"
            except httpx.TransportError:
                code = "backend_error"
            except (KeyError, IndexError, ValueError, TypeError, AttributeError):
                raise BackendError("backend_error") from None
            finally:
                meta["latency_ms"] = round(1000 * (monotonic() - start), 3)
                history.append(meta)
            if attempt == 1:
                sleep(0.15)
        raise BackendError(code)
