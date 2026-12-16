"""Provider-routing preferences on OpenRouter requests, and the serving provider.

A model's `provider_preferences` (e.g. zero data retention, no data collection)
go out as the request's `provider` object, with its `order` merged in, on both
the streamed and the summarize request; a usage delta names the provider that
served the request when OpenRouter says.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx

from aloop import ALoop
from aloop import models as models_mod
from aloop.agent_backend import provider_routing
from aloop.models import ModelConfig

PREFS = {"zdr": True, "data_collection": "deny", "require_parameters": True}


class _Response:
    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self):
        return b""


class _Stream:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *args):
        return False


class _Client:
    def __init__(self, captured, lines):
        self._captured, self._lines = captured, lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def stream(self, method, url, *, json, headers):
        self._captured.update(json)
        return _Stream(_Response(self._lines))

    async def post(self, url, *, json, headers):
        self._captured.update(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": "summary"}}]},
                              request=httpx.Request("POST", url))


OK_LINES = ['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"]


async def _stream(backend, lines=OK_LINES):
    captured, deltas = {}, []
    with patch.object(httpx, "AsyncClient", return_value=_Client(captured, lines)):
        async for delta in backend._stream_completion(
            messages=[{"role": "user", "content": "hi"}], system_prompt="SYSTEM", tools=None,
        ):
            deltas.append(delta)
    return captured, deltas


def _model(**kw):
    return ModelConfig(id="deepseek/deepseek-v4.1-flash-1214", name="flash", **kw)


async def test_the_preferences_go_out_with_the_order_merged_in():
    backend = ALoop(model=_model(provider_preferences=PREFS, provider_order=("DeepInfra",)), api_key="k",
                    provider="openrouter")
    payload, _ = await _stream(backend)
    assert payload["provider"] == {**PREFS, "order": ["DeepInfra"]}


async def test_preferences_alone_order_alone_and_neither():
    payload, _ = await _stream(ALoop(model=_model(provider_preferences=PREFS), api_key="k", provider="openrouter"))
    assert payload["provider"] == PREFS
    payload, _ = await _stream(ALoop(model=_model(provider_order=("Cerebras",)), api_key="k", provider="openrouter"))
    assert payload["provider"] == {"order": ["Cerebras"]}
    payload, _ = await _stream(ALoop(model=_model(), api_key="k", provider="openrouter"))
    assert "provider" not in payload


async def test_a_provider_without_routing_never_gets_the_object():
    payload, _ = await _stream(ALoop(model=_model(provider_preferences=PREFS), api_key="k", provider="deepseek"))
    assert "provider" not in payload


async def test_the_summarize_request_carries_them_too():
    backend = ALoop(model=_model(provider_preferences=PREFS), api_key="k", provider="openrouter")
    captured: dict = {}
    with patch.object(httpx, "AsyncClient", return_value=_Client(captured, OK_LINES)):
        await backend._summarize(messages=[{"role": "user", "content": "hi"}], system_prompt="Summarize.",
                                 model=backend.model_config)
    assert captured["provider"] == PREFS


async def test_a_usage_delta_names_the_serving_provider():
    lines = ['data: {"provider":"DeepInfra","choices":[{"delta":{"content":"ok"}}]}',
             'data: {"provider":"DeepInfra","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"cost":0.0001}}',
             "data: [DONE]"]
    _, deltas = await _stream(ALoop(model=_model(), api_key="k", provider="openrouter"), lines)
    (usage,) = [d for d in deltas if d["type"] == "usage"]
    assert usage == {"type": "usage", "usage": {"prompt_tokens": 3, "completion_tokens": 1, "cost": 0.0001},
                     "provider": "DeepInfra"}
    _, deltas = await _stream(ALoop(model=_model(), api_key="k", provider="openrouter"),
                              ['data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}', "data: [DONE]"])
    assert "provider" not in [d for d in deltas if d["type"] == "usage"][0]  # not said: not invented


def test_models_json_keeps_them_and_the_config_still_hashes(tmp_path, monkeypatch):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": {"flash": {"id": "deepseek/x", "name": "x", "provider_preferences": PREFS,
                                                     "provider_order": ["A"]},
                                           "bad": {"id": "y", "name": "y", "provider_preferences": "zdr"}}}))
    monkeypatch.setattr(models_mod, "_config_path", lambda: path)
    loaded = models_mod._load_models()
    assert loaded["flash"].provider_preferences == PREFS and loaded["flash"].provider_order == ("A",)
    assert loaded["bad"].provider_preferences is None
    assert isinstance(hash(loaded["flash"]), int)
    assert provider_routing(loaded["flash"]) == {**PREFS, "order": ["A"]}
