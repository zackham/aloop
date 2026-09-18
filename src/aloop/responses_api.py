"""xAI Responses API transport — native /v1/responses streaming.

The Responses API is xAI's preferred surface (their OpenAI-compat
/v1/chat/completions is the legacy layer). This module adapts aloop's
provider-agnostic loop to it:

  * converts aloop's chat-format message history into Responses `input` items
    (assistant tool_calls -> `function_call` items, tool results ->
    `function_call_output` items, multimodal blocks -> input_text/input_image)
  * converts nested OpenAI tool schemas into the flat Responses tool format
  * maps chat-style `response_format` onto the Responses `text.format` field
    (/v1/responses rejects `response_format` outright)
  * streams SSE, normalizing events to the same delta dicts
    `_stream_completion` yields for chat completions — the agent loop is
    unchanged
  * chains tool-loop iterations server-side via `previous_response_id`, so
    the model keeps its reasoning context between tool rounds and input
    prefixes hit xAI's prompt cache (billed at a fraction of list input)

Reasoning quirk (probed live 2026-07-08): /v1/responses silently IGNORES the
top-level `reasoning_effort` field that /v1/chat/completions accepts — the
echoed config stays at the default and reasoning-token burn doesn't change.
Only the nested `reasoning: {"effort": ...}` object is honored. Grok always
reasons; effort cannot be disabled, so `thinking="disabled"` is a no-op here.

Exact cost: usage carries `cost_in_usd_ticks` (1 tick = 1e-10 USD; verified
against list prices including the cached-input discount). Surfaced as
`cost_usd_exact` in the usage delta so the loop can report provider-billed
cost instead of estimating from registry prices.

Chaining requires `store: true` (xAI retains stored responses ~30 days).
Set ALOOP_XAI_STORE=0 to disable storage AND chaining — every round then
re-sends full history. Opaque reasoning items remain in the local session
and are replayed on later turns, including after a process restart.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from typing import Any, AsyncIterator

import httpx

from .models import ModelConfig
from .providers import ProviderConfig

MAX_RETRIES = 2
RETRY_DELAY = 1.0
RETRYABLE_CODES = {429, 502, 503, 504}
TICKS_PER_USD = 1e10

# SSE event types -> normalized delta kinds. Anything not listed is loop
# machinery (created/in_progress/part boundaries) and is ignored; the final
# authoritative state (tool calls + usage) comes from response.completed.
_TEXT_DELTA_EVENTS = {"response.output_text.delta"}
_THINKING_DELTA_EVENTS = {
    "response.reasoning_summary_text.delta",
    "response.reasoning_text.delta",
}
_TERMINAL_EVENTS = {"response.completed", "response.incomplete"}


def store_enabled() -> bool:
    """Server-side response storage (required for previous_response_id chaining)."""
    return os.environ.get("ALOOP_XAI_STORE", "1").strip().lower() not in {"0", "false", "no"}


def assistant_fingerprint(message: dict) -> str:
    visible = {key: message.get(key) for key in ("content", "tool_calls")}
    return hashlib.sha256(json.dumps(visible, sort_keys=True).encode()).hexdigest()


def build_input_items(messages: list[dict[str, Any]], start: int = 0, *, model_id: str | None = None) -> list[dict]:
    """Convert aloop chat-format messages to Responses API input items.

    Field whitelist per item type — the Responses endpoint validates input
    items strictly, so aloop bookkeeping keys (turn_id, _synthetic,
    reasoning_content) must not leak into the payload.
    """
    items: list[dict] = []
    for m in messages[start:]:
        role = m.get("role")
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": m.get("tool_call_id", ""),
                "output": _content_str(m.get("content")),
            })
        elif role == "assistant":
            saved = m.get("_responses") or {}
            if (saved.get("output") and saved.get("fingerprint") == assistant_fingerprint(m)
                    and (model_id is None or saved.get("model") == model_id)):
                items.extend(saved["output"])
                continue
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                items.append({"role": "assistant", "content": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                items.append({
                    "type": "function_call",
                    "call_id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    # Empty arguments must round-trip as valid JSON (same
                    # guard as the chat path).
                    "arguments": fn.get("arguments") or "{}",
                })
        elif role in ("user", "system"):
            content = m.get("content")
            if isinstance(content, list):
                items.append({"role": role, "content": _convert_content_blocks(content)})
            else:
                items.append({"role": role, "content": _content_str(content)})
    return items


def _content_str(content: Any) -> str:
    if content is None:
        return ""
    return content if isinstance(content, str) else str(content)


def _convert_content_blocks(blocks: list[dict]) -> list[dict]:
    """OpenAI chat multimodal blocks -> Responses input blocks."""
    out: list[dict] = []
    for b in blocks:
        btype = b.get("type")
        if btype == "text":
            out.append({"type": "input_text", "text": b.get("text", "")})
        elif btype == "image_url":
            url = b.get("image_url")
            if isinstance(url, dict):
                url = url.get("url", "")
            out.append({"type": "input_image", "image_url": url or ""})
        elif btype in ("input_text", "input_image"):
            out.append(b)
    return out


def flatten_tools(tool_schemas: list[dict] | None) -> list[dict]:
    """Nested OpenAI function schemas -> flat Responses tool format."""
    flat: list[dict] = []
    for t in tool_schemas or []:
        fn = t.get("function") or t
        entry: dict = {
            "type": "function",
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
        }
        params = fn.get("parameters") or fn.get("input_schema")
        if params:
            entry["parameters"] = params
        flat.append(entry)
    return flat


def text_format_from_response_format(response_format: dict | None) -> dict | None:
    """Chat-style response_format -> Responses `text` field.

    /v1/responses 400s on `response_format` ("use 'text.format' on
    /v1/responses"); the json_schema envelope is also flattened (name,
    schema, strict live directly inside format).
    """
    if not response_format:
        return None
    rtype = response_format.get("type")
    if rtype == "json_schema":
        js = response_format.get("json_schema") or {}
        fmt: dict = {
            "type": "json_schema",
            "name": js.get("name", "output"),
            "schema": js.get("schema") or {},
        }
        if js.get("strict") is not None:
            fmt["strict"] = bool(js["strict"])
        return {"format": fmt}
    if rtype in ("json_object", "text"):
        return {"format": {"type": rtype}}
    return {"format": response_format}


def _fingerprint(messages: list[dict], count: int) -> str:
    return hashlib.sha256(json.dumps(build_input_items(messages[:count]), sort_keys=True).encode()).hexdigest()


def _chain_ready(chain: dict | None, messages: list[dict]) -> bool:
    """True if the previous_response_id chain covers a valid prefix of messages."""
    if not chain or not chain.get("prev_id"):
        return False
    covered = chain.get("covered", 0)
    len_at_request = chain.get("len_at_request", 0)
    if covered <= 0 or len(messages) < covered:
        return False
    if _fingerprint(messages, len_at_request) != chain.get("fp"):
        return False
    # messages[covered-1] is the assistant tool-call message the server
    # already holds as its own output.
    assistant = messages[covered - 1] or {}
    return assistant.get("role") == "assistant" and (
        not chain.get("assistant_fp") or assistant_fingerprint(assistant) == chain["assistant_fp"]
    )


def _normalize_usage(u: dict) -> dict:
    """Map Responses usage onto both naming conventions the loop reads."""
    input_tokens = int(u.get("input_tokens", 0) or 0)
    output_tokens = int(u.get("output_tokens", 0) or 0)
    norm = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "reasoning_tokens": int((u.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0),
        "cached_tokens": int((u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0),
    }
    ticks = u.get("cost_in_usd_ticks")
    if ticks:
        norm["cost_usd_exact"] = float(ticks) / TICKS_PER_USD
    return norm


async def stream_responses(
    *,
    model_config: ModelConfig,
    provider: ProviderConfig,
    api_key: str,
    messages: list[dict[str, Any]],
    system_prompt: str | None,
    tool_schemas: list[dict] | None,
    response_format: dict | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    thinking: str | None = None,  # noqa: ARG001 — grok reasoning can't be disabled
    reasoning_effort: str | None = None,
    chain: dict | None = None,
    prompt_cache_key: str | None = None,
    max_retry_delay: float = 60.0,
) -> AsyncIterator[dict]:
    """Stream one model turn via /v1/responses, yielding normalized deltas.

    Yields the exact delta dicts agent_backend's loop consumes:
      {"type": "thinking", "text"} / {"type": "text", "text"} /
      {"type": "tool_call_delta", index, id, function{name, arguments}} /
      {"type": "usage", "usage"} / {"type": "error", "message"}.

    `chain` is a per-stream()-call mutable dict. When it holds a valid
    previous_response_id covering a prefix of `messages`, only the new items
    (tool outputs) are sent and the server supplies the rest — including the
    model's own prior reasoning. On response completion with tool calls the
    chain is advanced; on prefix mismatch (compaction) or a
    previous_response_not_found error it falls back to a full rebuild.
    """
    store = store_enabled()
    config_fp = hashlib.sha256(json.dumps({
        "model": model_config.id, "endpoint": provider.base_url, "system": system_prompt,
        "tools": tool_schemas, "reasoning_effort": reasoning_effort,
    }, sort_keys=True).encode()).hexdigest()
    if chain and chain.get("config_fp", config_fp) != config_fp:
        chain.clear()

    def _build_payload() -> dict:
        chained = chain is not None and store and _chain_ready(chain, messages)
        if chained:
            input_items = build_input_items(messages, start=chain["covered"], model_id=model_config.id)
        else:
            input_items = (
                [{"role": "system", "content": system_prompt}] if system_prompt else []
            ) + build_input_items(messages, model_id=model_config.id)
        payload: dict[str, Any] = {
            "model": model_config.id,
            "input": input_items,
            "stream": True,
            "store": store,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": max_tokens if max_tokens is not None else min(8192, model_config.max_output),
        }
        if prompt_cache_key:
            payload["prompt_cache_key"] = prompt_cache_key
        if chained:
            payload["previous_response_id"] = chain["prev_id"]
        if temperature is not None:
            payload["temperature"] = temperature
        if tool_schemas and model_config.supports_tools:
            payload["tools"] = flatten_tools(tool_schemas)
            payload["tool_choice"] = "auto"
        text_field = text_format_from_response_format(response_format)
        if text_field:
            payload["text"] = text_field
        if reasoning_effort:
            # Nested form only — the flat reasoning_effort field is silently
            # ignored on /v1/responses. "max" maps down to "high".
            payload["reasoning"] = {
                "effort": "high" if reasoning_effort == "max" else reasoning_effort
            }
        return payload

    headers = {"Authorization": f"Bearer {api_key}"}
    headers.update(provider.extra_headers)

    payload = _build_payload()

    for attempt in range(MAX_RETRIES + 1):
        try:
            timeout = httpx.Timeout(timeout=model_config.stream_timeout, connect=30.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", provider.base_url, json=payload, headers=headers,
                ) as response:
                    if response.status_code in RETRYABLE_CODES and attempt < MAX_RETRIES:
                        await asyncio.sleep(min(max_retry_delay, RETRY_DELAY * (2**attempt)))
                        continue

                    if response.status_code != 200:
                        body = (await response.aread()).decode(errors="replace")
                        # Server evicted the chained response — rebuild from
                        # full history and retry immediately.
                        if (
                            "previous_response_not_found" in body.lower()
                            and payload.get("previous_response_id")
                            and chain is not None
                        ):
                            chain.clear()
                            payload = _build_payload()
                            continue
                        yield {"type": "error", "message": f"API {response.status_code}: {body[:500]}"}
                        return

                    len_at_request = len(messages)
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        etype = event.get("type", "")

                        if etype in _TEXT_DELTA_EVENTS:
                            delta = event.get("delta") or ""
                            if delta:
                                yield {"type": "text", "text": delta}

                        elif etype in _THINKING_DELTA_EVENTS:
                            delta = event.get("delta") or ""
                            if delta:
                                yield {"type": "thinking", "text": delta}

                        elif etype in _TERMINAL_EVENTS:
                            resp_obj = event.get("response") or {}
                            yield {"type": "response_state", "state": {
                                "model": model_config.id, "output": resp_obj.get("output") or [],
                                "reasoning_tokens": int(((resp_obj.get("usage") or {}).get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0),
                            }}
                            had_tool_calls = False
                            index = 0
                            for item in resp_obj.get("output") or []:
                                if item.get("type") != "function_call":
                                    continue
                                had_tool_calls = True
                                yield {
                                    "type": "tool_call_delta",
                                    "index": index,
                                    "id": item.get("call_id", ""),
                                    "function": {
                                        "name": item.get("name", ""),
                                        "arguments": item.get("arguments") or "{}",
                                    },
                                }
                                index += 1
                            usage = resp_obj.get("usage")
                            if usage:
                                yield {"type": "usage", "usage": _normalize_usage(usage)}
                            response_id = resp_obj.get("id")
                            if chain is not None:
                                if store and response_id and had_tool_calls:
                                    # The loop appends exactly one assistant
                                    # message for this turn; the server holds
                                    # it (and its reasoning) as its own output.
                                    chain["prev_id"] = response_id
                                    chain["len_at_request"] = len_at_request
                                    chain["covered"] = len_at_request + 1
                                    chain["fp"] = _fingerprint(messages, len_at_request)
                                    text = "".join(part.get("text", "") for item in resp_obj.get("output", [])
                                                   if item.get("type") == "message" for part in item.get("content", [])
                                                   if part.get("type") == "output_text")
                                    calls = [{"id": item.get("call_id", ""), "type": "function", "function": {
                                        "name": item.get("name", ""), "arguments": item.get("arguments") or "{}",
                                    }} for item in resp_obj.get("output", []) if item.get("type") == "function_call"]
                                    chain["assistant_fp"] = assistant_fingerprint({"content": text or None, "tool_calls": calls})
                                    chain["config_fp"] = config_fp
                                else:
                                    chain.clear()

                        elif etype == "response.failed":
                            resp_obj = event.get("response") or {}
                            err = (resp_obj.get("error") or {})
                            msg = err.get("message") if isinstance(err, dict) else str(err)
                            yield {"type": "error", "message": msg or "response.failed"}
                            return

                        elif etype == "error" or event.get("error"):
                            err = event.get("error")
                            msg = err.get("message") if isinstance(err, dict) else (err or "Unknown API error")
                            yield {"type": "error", "message": str(msg)}
                            return

                return

        except httpx.TimeoutException:
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(max_retry_delay, RETRY_DELAY * (2**attempt)))
                continue
            yield {"type": "error", "message": "Request timed out after retries"}
            return

        except httpx.HTTPError as exc:
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(max_retry_delay, RETRY_DELAY * (2**attempt)))
                continue
            yield {"type": "error", "message": f"HTTP error: {exc}"}
            return
