"""Tests for multimodal (image) prompts and the max_tokens override on stream().

Covers:
- A list-of-content-blocks prompt (text + image_url) reaches _stream_completion
  as the user message content, and lands in the HTTP payload unchanged.
- max_tokens passed to stream() is threaded to _stream_completion.
- max_tokens reaches the request payload; default falls back to
  min(8192, model.max_output).
"""

from __future__ import annotations

from unittest.mock import patch

import httpx

from aloop import ALoop


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _capture_completion_kwargs(captured: dict):
    """Patch target for _stream_completion that records what it was called with."""

    async def _capture(messages, system_prompt, tools, response_format=None,
                       *, temperature=None, max_tokens=None,
                       thinking=None, reasoning_effort=None, chain=None):
        captured["messages"] = messages
        captured["max_tokens"] = max_tokens
        yield {"type": "text", "text": "ok"}
        yield {"type": "usage", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    return _capture


def _mock_httpx(captured_payload: dict):
    """Patch httpx.AsyncClient so the request payload can be inspected."""

    class _MockResponse:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"ok"}}]}'
            yield 'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}'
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
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, *, json, headers):
            captured_payload.update(json)
            return _MockStream(_MockResponse())

    return _MockClient


_IMAGE_PROMPT = [
    {"type": "text", "text": "What is in this image?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
]


# ---------------------------------------------------------------------------
# Multimodal prompt
# ---------------------------------------------------------------------------

async def test_multimodal_prompt_reaches_completion():
    """A list-of-blocks prompt becomes the user message content verbatim."""
    backend = ALoop(model="z-ai/glm-5", api_key="test-key", provider="openrouter")
    captured: dict = {}

    with patch.object(backend, "_stream_completion",
                      side_effect=_capture_completion_kwargs(captured)):
        async for _ in backend.stream(_IMAGE_PROMPT, persist_session=False):
            pass

    user_msgs = [m for m in captured["messages"] if m.get("role") == "user"]
    assert user_msgs, "expected a user message"
    assert user_msgs[-1]["content"] == _IMAGE_PROMPT


async def test_multimodal_prompt_in_payload():
    """The image_url block survives into the actual request payload."""
    backend = ALoop(model="z-ai/glm-5", api_key="test-key", provider="openrouter")
    captured_payload: dict = {}

    with patch.object(httpx, "AsyncClient", return_value=_mock_httpx(captured_payload)()):
        async for _ in backend._stream_completion(
            messages=[{"role": "user", "content": _IMAGE_PROMPT}],
            system_prompt=None,
            tools=None,
        ):
            pass

    content = captured_payload["messages"][-1]["content"]
    assert isinstance(content, list)
    assert any(b.get("type") == "image_url" for b in content)


# ---------------------------------------------------------------------------
# max_tokens override
# ---------------------------------------------------------------------------

async def test_max_tokens_threaded_from_stream():
    """stream(max_tokens=N) passes N down to _stream_completion."""
    backend = ALoop(model="z-ai/glm-5", api_key="test-key", provider="openrouter")
    captured: dict = {}

    with patch.object(backend, "_stream_completion",
                      side_effect=_capture_completion_kwargs(captured)):
        async for _ in backend.stream("hi", max_tokens=32_000, persist_session=False):
            pass

    assert captured["max_tokens"] == 32_000


async def test_max_tokens_override_in_payload():
    """max_tokens override lands in the request payload."""
    backend = ALoop(model="z-ai/glm-5", api_key="test-key", provider="openrouter")
    captured_payload: dict = {}

    with patch.object(httpx, "AsyncClient", return_value=_mock_httpx(captured_payload)()):
        async for _ in backend._stream_completion(
            messages=[{"role": "user", "content": "hi"}],
            system_prompt=None,
            tools=None,
            max_tokens=32_000,
        ):
            pass

    assert captured_payload["max_tokens"] == 32_000


async def test_max_tokens_defaults_to_capped_model_output():
    """With no override, payload max_tokens is min(8192, model.max_output)."""
    backend = ALoop(model="z-ai/glm-5", api_key="test-key", provider="openrouter")
    captured_payload: dict = {}

    with patch.object(httpx, "AsyncClient", return_value=_mock_httpx(captured_payload)()):
        async for _ in backend._stream_completion(
            messages=[{"role": "user", "content": "hi"}],
            system_prompt=None,
            tools=None,
        ):
            pass

    assert captured_payload["max_tokens"] == min(8192, backend.model_config.max_output)
