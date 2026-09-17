"""Tests for strict_payload providers and outgoing-message sanitization.

Covers:
- aloop's session bookkeeping (`turn_id`, `_synthetic`) never reaching the wire
- `strict_payload` dropping the body `api_key` and the `reasoning_content`
  round-trip, and both surviving on a normal provider
- the compaction/summarize request getting the same treatment
- `strict_payload` round-tripping through ~/.aloop/providers.json

Cerebras is the endpoint that forced this: it answers an unknown request
property with 400 `wrong_api_format` rather than ignoring it, so an agent loop
dies on its second turn — the first assistant message carries a `turn_id`.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx

from aloop import ALoop
from aloop.agent_backend import wire_messages


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _MockResponse:
    status_code = 200

    async def aiter_lines(self):
        yield 'data: {"choices":[{"delta":{"content":"ok"}}]}'
        yield "data: [DONE]"

    async def aread(self):
        return b""


class _MockStream:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *args):
        return False


class _MockClient:
    """Captures the JSON body of both the streaming and one-shot calls."""

    def __init__(self, captured):
        self._captured = captured

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def stream(self, method, url, *, json, headers):
        self._captured.update(json)
        return _MockStream(_MockResponse())

    async def post(self, url, *, json, headers):
        self._captured.update(json)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "summary"}}]},
            request=httpx.Request("POST", url),
        )


async def _capture_stream(backend, messages) -> dict:
    captured: dict = {}
    with patch.object(httpx, "AsyncClient", return_value=_MockClient(captured)):
        async for _ in backend._stream_completion(
            messages=messages, system_prompt="SYSTEM", tools=None,
        ):
            pass
    return captured


_HISTORY = [
    {"role": "user", "content": "hi", "turn_id": "t1"},
    {
        "role": "assistant",
        "content": "hello",
        "turn_id": "t1",
        "reasoning_content": "thinking about the greeting",
    },
    {"role": "user", "content": "still here?", "turn_id": "t2", "_synthetic": True},
]


# ---------------------------------------------------------------------------
# wire_messages
# ---------------------------------------------------------------------------

def test_wire_messages_strips_bookkeeping_but_keeps_the_message():
    wire = wire_messages(_HISTORY)
    assert all("turn_id" not in m and "_synthetic" not in m for m in wire)
    assert [m["content"] for m in wire] == ["hi", "hello", "still here?"]
    # Not strict: DeepSeek still gets its reasoning back.
    assert wire[1]["reasoning_content"] == "thinking about the greeting"


def test_wire_messages_strict_also_drops_reasoning_content():
    wire = wire_messages(_HISTORY, strict=True)
    assert "reasoning_content" not in wire[1]
    assert wire[1]["content"] == "hello"


def test_wire_messages_does_not_mutate_the_session_copy():
    wire_messages(_HISTORY, strict=True)
    assert _HISTORY[0]["turn_id"] == "t1"
    assert _HISTORY[1]["reasoning_content"] == "thinking about the greeting"


# ---------------------------------------------------------------------------
# Streaming payload
# ---------------------------------------------------------------------------

async def test_strict_provider_payload_carries_nothing_unknown():
    backend = ALoop(model="qwen-3.8-27b", api_key="test-key", provider="cerebras")
    payload = await _capture_stream(backend, _HISTORY)

    assert "api_key" not in payload
    for message in payload["messages"]:
        assert not {"turn_id", "_synthetic", "reasoning_content"} & set(message)


async def test_normal_provider_keeps_its_accommodations():
    backend = ALoop(model="deepseek-v4-pro", api_key="test-key", provider="deepseek")
    payload = await _capture_stream(backend, _HISTORY)

    assert payload["api_key"] == "test-key"
    assistant = payload["messages"][2]
    assert assistant["reasoning_content"] == "thinking about the greeting"
    # Bookkeeping goes regardless of strictness — no provider has a use for it.
    assert all("turn_id" not in m for m in payload["messages"])


# ---------------------------------------------------------------------------
# Summarize (compaction) payload
# ---------------------------------------------------------------------------

async def test_summarize_payload_is_sanitized_too():
    """Compaction is a second request shape — it 400s the same way if missed."""
    backend = ALoop(model="qwen-3.8-27b", api_key="test-key", provider="cerebras")
    captured: dict = {}
    with patch.object(httpx, "AsyncClient", return_value=_MockClient(captured)):
        await backend._summarize(
            messages=list(_HISTORY),
            system_prompt="Summarize.",
            model=backend.model_config,
        )

    assert "api_key" not in captured
    for message in captured["messages"]:
        assert not {"turn_id", "_synthetic", "reasoning_content"} & set(message)


# ---------------------------------------------------------------------------
# User-configured providers
# ---------------------------------------------------------------------------

def test_user_provider_can_declare_strict_payload(tmp_path, monkeypatch):
    config = tmp_path / ".aloop" / "providers.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({
        "picky": {"base_url": "https://picky.example/v1/chat/completions",
                  "strict_payload": True},
        "relaxed": {"base_url": "https://relaxed.example/v1/chat/completions"},
    }))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    from aloop.providers import _load_user_providers

    loaded = _load_user_providers()
    assert loaded["picky"].strict_payload is True
    assert loaded["relaxed"].strict_payload is False
