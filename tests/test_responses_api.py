"""Tests for the xAI Responses API transport (responses_api.py).

Wire shapes here mirror live probes against api.x.ai (2026-07-08): flat tool
defs, function_call/function_call_output items, nested reasoning.effort,
text.format structured outputs, cost_in_usd_ticks usage, and the SSE event
vocabulary (response.output_text.delta / response.reasoning_summary_text.delta
/ response.completed).
"""

import json
from unittest.mock import patch

import httpx
import pytest

from aloop.models import ModelConfig
from aloop.providers import ProviderConfig, get_provider
from aloop.responses_api import (
    build_input_items,
    flatten_tools,
    stream_responses,
    text_format_from_response_format,
)

MODEL = ModelConfig(id="grok-4.5", name="Grok 4.5", context_window=500_000,
                    max_output=131_072, cost_input=2.0, cost_output=6.0)
XAI = get_provider("xai")


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------


class TestBuildInputItems:
    def test_user_and_system_text(self):
        items = build_input_items([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi", "turn_id": "t1"},
        ])
        assert items == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ]

    def test_bookkeeping_keys_never_leak(self):
        items = build_input_items([
            {"role": "user", "content": "q", "turn_id": "t1", "_synthetic": True},
            {"role": "assistant", "content": "a", "turn_id": "t2",
             "reasoning_content": "secret thoughts"},
        ])
        dumped = json.dumps(items)
        for forbidden in ("turn_id", "_synthetic", "reasoning_content"):
            assert forbidden not in dumped

    def test_assistant_tool_calls_become_function_call_items(self):
        items = build_input_items([
            {"role": "assistant", "content": "checking...", "tool_calls": [
                {"id": "call-1", "type": "function",
                 "function": {"name": "bash", "arguments": '{"command":"ls"}'}},
                {"id": "call-2", "type": "function",
                 "function": {"name": "read", "arguments": ""}},
            ]},
        ])
        assert items[0] == {"role": "assistant", "content": "checking..."}
        assert items[1] == {"type": "function_call", "call_id": "call-1",
                            "name": "bash", "arguments": '{"command":"ls"}'}
        # empty arguments round-trip as valid JSON
        assert items[2]["arguments"] == "{}"

    def test_tool_result_becomes_function_call_output(self):
        items = build_input_items([
            {"role": "tool", "tool_call_id": "call-1", "content": "file1\nfile2"},
        ])
        assert items == [{"type": "function_call_output", "call_id": "call-1",
                          "output": "file1\nfile2"}]

    def test_multimodal_blocks_converted(self):
        items = build_input_items([
            {"role": "user", "content": [
                {"type": "text", "text": "what color?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ]},
        ])
        assert items[0]["content"] == [
            {"type": "input_text", "text": "what color?"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAA"},
        ]

    def test_start_offset_for_chained_increments(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "function": {"name": "bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
        ]
        items = build_input_items(msgs, start=2)
        assert items == [{"type": "function_call_output", "call_id": "c1", "output": "out"}]


class TestFlattenTools:
    def test_nested_schema_flattened(self):
        flat = flatten_tools([{
            "type": "function",
            "function": {"name": "bash", "description": "run",
                         "parameters": {"type": "object", "properties": {}}},
        }])
        assert flat == [{"type": "function", "name": "bash", "description": "run",
                         "parameters": {"type": "object", "properties": {}}}]

    def test_already_flat_passthrough(self):
        flat = flatten_tools([{"type": "function", "name": "x", "description": "d"}])
        assert flat[0]["name"] == "x"


class TestTextFormat:
    def test_json_schema_flattens_envelope(self):
        out = text_format_from_response_format({
            "type": "json_schema",
            "json_schema": {"name": "res", "schema": {"type": "object"}, "strict": True},
        })
        assert out == {"format": {"type": "json_schema", "name": "res",
                                  "schema": {"type": "object"}, "strict": True}}

    def test_json_object_passthrough(self):
        assert text_format_from_response_format({"type": "json_object"}) == {
            "format": {"type": "json_object"}}

    def test_none(self):
        assert text_format_from_response_format(None) is None


# ---------------------------------------------------------------------------
# SSE streaming
# ---------------------------------------------------------------------------


def _sse(events: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def _completed(output: list[dict], usage: dict | None = None, rid: str = "resp-1") -> dict:
    resp = {"id": rid, "output": output, "status": "completed"}
    if usage:
        resp["usage"] = usage
    return {"type": "response.completed", "response": resp}


def _mock_transport(responses: list[httpx.Response], captured: list[dict]):
    """MockTransport that pops canned responses and records request payloads."""
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return responses.pop(0)
    return httpx.MockTransport(handler)


# Capture the real class: patching aloop.responses_api.httpx.AsyncClient
# mutates the shared httpx module, so a lambda calling httpx.AsyncClient
# would recurse into the patch itself.
_RealAsyncClient = httpx.AsyncClient


def _patch_client(transport):
    return patch(
        "aloop.responses_api.httpx.AsyncClient",
        lambda **kw: _RealAsyncClient(transport=transport),
    )


async def _collect(**kwargs) -> list[dict]:
    return [d async for d in stream_responses(
        model_config=MODEL, provider=XAI, api_key="k", **kwargs)]


USAGE = {
    "input_tokens": 100, "output_tokens": 50,
    "input_tokens_details": {"cached_tokens": 30},
    "output_tokens_details": {"reasoning_tokens": 20},
    "cost_in_usd_ticks": 5_000_000,  # $0.0005
}


class TestStreamResponses:
    @pytest.mark.asyncio
    async def test_text_thinking_usage_and_payload_shape(self):
        events = [
            {"type": "response.created"},
            {"type": "response.reasoning_summary_text.delta", "delta": "hmm"},
            {"type": "response.output_text.delta", "delta": "PO"},
            {"type": "response.output_text.delta", "delta": "NG"},
            _completed(
                [{"type": "message", "content": [{"type": "output_text", "text": "PONG"}]}],
                usage=USAGE,
            ),
        ]
        captured: list[dict] = []
        transport = _mock_transport(
            [httpx.Response(200, content=_sse(events))], captured)
        with _patch_client(transport):
            deltas = await _collect(
                messages=[{"role": "user", "content": "ping"}],
                system_prompt="be brief",
                tool_schemas=[{"type": "function", "function": {
                    "name": "bash", "description": "d", "parameters": {}}}],
                reasoning_effort="max",
                chain=None,
            )

        # Payload shape (live-probe contract)
        payload = captured[0]
        assert payload["model"] == "grok-4.5"
        assert payload["input"][0] == {"role": "system", "content": "be brief"}
        assert payload["tools"][0]["name"] == "bash"  # flat, not nested
        assert payload["reasoning"] == {"effort": "high"}  # nested; max→high
        assert "reasoning_effort" not in payload  # flat form is ignored by xAI
        assert "response_format" not in payload
        assert "api_key" not in payload  # never leak the key into the body
        assert payload["max_output_tokens"] == 8192  # min(8192, max_output) default

        # Normalized deltas
        kinds = [d["type"] for d in deltas]
        assert kinds == ["thinking", "text", "text", "response_state", "usage"]
        usage = deltas[-1]["usage"]
        assert usage["input_tokens"] == usage["prompt_tokens"] == 100
        assert usage["output_tokens"] == usage["completion_tokens"] == 50
        assert usage["reasoning_tokens"] == 20
        assert usage["cached_tokens"] == 30
        assert usage["cost_usd_exact"] == pytest.approx(0.0005)

    @pytest.mark.asyncio
    async def test_tool_calls_from_completed_event(self):
        events = [
            _completed([
                {"type": "reasoning", "summary": []},
                {"type": "function_call", "call_id": "call-a",
                 "name": "bash", "arguments": '{"command":"ls"}'},
                {"type": "function_call", "call_id": "call-b",
                 "name": "read", "arguments": ""},
            ], usage=USAGE),
        ]
        captured: list[dict] = []
        transport = _mock_transport([httpx.Response(200, content=_sse(events))], captured)
        with _patch_client(transport):
            deltas = await _collect(
                messages=[{"role": "user", "content": "q"}],
                system_prompt=None, tool_schemas=None, chain=None)

        tc = [d for d in deltas if d["type"] == "tool_call_delta"]
        assert len(tc) == 2
        assert tc[0]["index"] == 0 and tc[0]["id"] == "call-a"
        assert tc[0]["function"] == {"name": "bash", "arguments": '{"command":"ls"}'}
        assert tc[1]["index"] == 1 and tc[1]["function"]["arguments"] == "{}"

    @pytest.mark.asyncio
    async def test_chain_advances_and_sends_increment_only(self):
        """Round 1 full input; round 2 chains: previous_response_id + tool outputs only."""
        messages = [{"role": "user", "content": "q", "turn_id": "t1"}]
        chain: dict = {}
        events1 = [_completed([
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
        ], usage=USAGE, rid="resp-1")]
        captured: list[dict] = []
        transport = _mock_transport([httpx.Response(200, content=_sse(events1))], captured)
        with _patch_client(transport):
            await _collect(messages=messages, system_prompt="sys",
                           tool_schemas=None, chain=chain)

        assert chain["prev_id"] == "resp-1"
        assert chain["covered"] == 2  # user msg + assistant msg the loop appends

        # Simulate the loop appending assistant + tool result
        messages.append({"role": "assistant", "content": None, "turn_id": "t1",
                         "tool_calls": [{"id": "c1", "type": "function",
                                         "function": {"name": "bash", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": "c1", "content": "out", "turn_id": "t1"})

        events2 = [_completed([
            {"type": "message", "content": [{"type": "output_text", "text": "done"}]},
        ], usage=USAGE, rid="resp-2")]
        captured2: list[dict] = []
        transport2 = _mock_transport([httpx.Response(200, content=_sse(events2))], captured2)
        with _patch_client(transport2):
            deltas = await _collect(messages=messages, system_prompt="sys",
                                    tool_schemas=None, chain=chain)

        payload2 = captured2[0]
        assert payload2["previous_response_id"] == "resp-1"
        # Only the new tool output — no system, no user, no function_call replay
        assert payload2["input"] == [
            {"type": "function_call_output", "call_id": "c1", "output": "out"}]
        # No tool calls in round 2 → chain cleared (loop is ending)
        assert not chain
        assert any(d["type"] == "usage" for d in deltas)

    @pytest.mark.asyncio
    async def test_chain_invalidated_by_prefix_rewrite(self):
        """Compaction rewrites history → fingerprint mismatch → full rebuild."""
        messages = [{"role": "user", "content": "q", "turn_id": "t1"}]
        chain: dict = {}
        events1 = [_completed([
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
        ], rid="resp-1")]
        transport = _mock_transport([httpx.Response(200, content=_sse(events1))], [])
        with _patch_client(transport):
            await _collect(messages=messages, system_prompt="sys",
                           tool_schemas=None, chain=chain)

        # Compaction: replace history wholesale
        compacted = [{"role": "user", "content": "summary of everything", "turn_id": "t9"},
                     {"role": "assistant", "content": "ok", "turn_id": "t9"},
                     {"role": "user", "content": "continue", "turn_id": "t10"}]
        events2 = [_completed([
            {"type": "message", "content": [{"type": "output_text", "text": "x"}]},
        ], rid="resp-2")]
        captured2: list[dict] = []
        transport2 = _mock_transport([httpx.Response(200, content=_sse(events2))], captured2)
        with _patch_client(transport2):
            await _collect(messages=compacted, system_prompt="sys",
                           tool_schemas=None, chain=chain)

        payload2 = captured2[0]
        assert "previous_response_id" not in payload2
        assert payload2["input"][0] == {"role": "system", "content": "sys"}  # full rebuild

    @pytest.mark.asyncio
    async def test_previous_response_not_found_falls_back_to_full_rebuild(self):
        messages = [
            {"role": "user", "content": "q", "turn_id": "t1"},
            {"role": "assistant", "content": None, "turn_id": "t1", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out", "turn_id": "t1"},
        ]
        # Chain that the server has evicted
        from aloop.responses_api import _fingerprint
        chain = {"prev_id": "resp-gone", "covered": 2, "len_at_request": 1,
                 "fp": _fingerprint(messages, 1)}
        responses = [
            httpx.Response(400, content=b'{"error":"previous_response_not_found: resp-gone"}'),
            httpx.Response(200, content=_sse([_completed(
                [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                rid="resp-3")])),
        ]
        captured: list[dict] = []
        transport = _mock_transport(responses, captured)
        with _patch_client(transport):
            deltas = await _collect(messages=messages, system_prompt="sys",
                                    tool_schemas=None, chain=chain)

        assert len(captured) == 2
        assert captured[0].get("previous_response_id") == "resp-gone"
        assert "previous_response_id" not in captured[1]
        # Full rebuild replays the function_call/function_call_output pair
        types = [i.get("type") or i.get("role") for i in captured[1]["input"]]
        assert types == ["system", "user", "function_call", "function_call_output"]
        assert not any(d["type"] == "error" for d in deltas)

    @pytest.mark.asyncio
    async def test_store_disabled_via_env(self, monkeypatch):
        monkeypatch.setenv("ALOOP_XAI_STORE", "0")
        chain: dict = {}
        events = [_completed([
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
        ], rid="resp-1")]
        captured: list[dict] = []
        transport = _mock_transport([httpx.Response(200, content=_sse(events))], captured)
        with _patch_client(transport):
            await _collect(messages=[{"role": "user", "content": "q"}],
                           system_prompt=None, tool_schemas=None, chain=chain)
        assert captured[0]["store"] is False
        assert not chain  # no chaining without store

    @pytest.mark.asyncio
    async def test_response_failed_yields_error(self):
        events = [{"type": "response.failed",
                   "response": {"error": {"message": "boom"}}}]
        transport = _mock_transport([httpx.Response(200, content=_sse(events))], [])
        with _patch_client(transport):
            deltas = await _collect(messages=[{"role": "user", "content": "q"}],
                                    system_prompt=None, tool_schemas=None, chain=None)
        assert deltas == [{"type": "error", "message": "boom"}]

    @pytest.mark.asyncio
    async def test_non_200_yields_error(self):
        transport = _mock_transport([httpx.Response(401, content=b"nope")], [])
        with _patch_client(transport):
            deltas = await _collect(messages=[{"role": "user", "content": "q"}],
                                    system_prompt=None, tool_schemas=None, chain=None)
        assert deltas[0]["type"] == "error"
        assert "401" in deltas[0]["message"]


# ---------------------------------------------------------------------------
# ALoop integration — the responses branch is actually wired
# ---------------------------------------------------------------------------


class TestALoopWiring:
    def test_xai_builtin_provider_registered(self):
        p = get_provider("xai")
        assert p.api == "responses"
        assert p.base_url == "https://api.x.ai/v1/responses"
        assert p.env_key == "XAI_API_KEY"

    def test_custom_provider_api_field_default(self):
        p = ProviderConfig(name="x", base_url="http://x", env_key="")
        assert p.api == "chat_completions"

    @pytest.mark.asyncio
    async def test_stream_completion_routes_to_responses(self):
        """provider.api == 'responses' delegates to stream_responses."""
        from aloop.agent_backend import ALoop

        backend = ALoop(model=MODEL, api_key="k", provider="xai")
        seen_kwargs = {}

        async def fake_stream(**kwargs):
            seen_kwargs.update(kwargs)
            yield {"type": "text", "text": "hi"}

        with patch("aloop.responses_api.stream_responses", fake_stream):
            deltas = [d async for d in backend._stream_completion(
                [{"role": "user", "content": "q"}], "sys", None,
                reasoning_effort="high", chain={"x": 1})]

        assert deltas == [{"type": "text", "text": "hi"}]
        assert seen_kwargs["reasoning_effort"] == "high"
        assert seen_kwargs["chain"] == {"x": 1}
        assert seen_kwargs["provider"].api == "responses"

    @pytest.mark.asyncio
    async def test_exact_cost_preferred_in_loop_accounting(self):
        from aloop.agent_backend import ALoop

        backend = ALoop(model=MODEL, api_key="k", provider="xai")
        backend._input_tokens = 1000
        backend._output_tokens = 1000
        assert backend.cost_usd == pytest.approx(0.008)  # registry estimate
        backend._provider_cost_usd = 0.0042
        assert backend.cost_usd == pytest.approx(0.0042)  # exact wins
