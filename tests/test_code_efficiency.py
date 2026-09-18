import json

import httpx
import pytest

from aloop import ALoop, LoopConfig, ToolDef, ToolResult
from aloop.agent_backend import wire_messages
from aloop.compaction import CompactionSettings, persist_tool_result, should_compact
from aloop.responses_api import assistant_fingerprint, build_input_items, _fingerprint
from aloop.session import AgentSession
from aloop.tools.files import _read_file, READ_MAX_CHARS
from aloop.tools.output import OutputBuffer
from test_responses_api import MODEL, _completed, _sse, _patch_client, _mock_transport, _collect


@pytest.mark.asyncio
async def test_restart_replays_provider_items_and_stable_cache_key(tmp_path, monkeypatch):
    monkeypatch.setattr('aloop.session._sessions_dir', lambda: tmp_path)
    output = [
        {'type': 'reasoning', 'id': 'r1', 'summary': [], 'encrypted_content': 'opaque'},
        {'type': 'message', 'id': 'm1', 'role': 'assistant', 'status': 'completed',
         'content': [{'type': 'output_text', 'text': 'done', 'annotations': []}]},
    ]
    events = [{'type': 'response.output_text.delta', 'delta': 'done'}, _completed(output)]
    captured = []
    transport = _mock_transport([httpx.Response(200, content=_sse(events)) for _ in range(2)], captured)
    with _patch_client(transport):
        for prompt in ('first', 'second'):
            loop = ALoop(model=MODEL, api_key='test', provider='xai')
            async for _ in loop.stream(prompt, system_prompt='stable', tools=[], session_id='resume-test'):
                pass
    assert captured[0]['prompt_cache_key'] == captured[1]['prompt_cache_key'] == 'resume-test'
    assert captured[1]['input'][:2] == captured[0]['input']
    assert captured[1]['input'][2:4] == output
    assert captured[1]['input'][-1] == {'role': 'user', 'content': 'second'}
    assert captured[0]['include'] == ['reasoning.encrypted_content']
    assert 'previous_response_id' not in captured[1]


def test_rewrites_and_model_switches_do_not_replay_stale_response():
    message = {'role': 'assistant', 'content': 'old'}
    raw = [{'type': 'reasoning', 'encrypted_content': 'opaque'}]
    message['_responses'] = {'model': 'grok', 'output': raw, 'fingerprint': assistant_fingerprint(message)}
    assert build_input_items([message], model_id='grok') == raw
    assert build_input_items([message], model_id='other') == [{'role': 'assistant', 'content': 'old'}]
    before = _fingerprint([message], 1)
    message['content'] = 'new'
    assert _fingerprint([message], 1) != before
    assert build_input_items([message]) == [{'role': 'assistant', 'content': 'new'}]
    assert '_responses' not in wire_messages([message])[0]


@pytest.mark.asyncio
async def test_loop_saves_full_large_result_before_bounding(tmp_path, monkeypatch):
    monkeypatch.setattr('aloop.session._sessions_dir', lambda: tmp_path)
    content = 'START\n' + 'x' * 100_000 + '\nFINAL ERROR'
    async def tool():
        return ToolResult(content=content, is_error=True)
    rounds = 0
    loop = ALoop(model=MODEL, api_key='test', provider='xai')
    async def stream(*args, **kwargs):
        nonlocal rounds
        rounds += 1
        if rounds == 1:
            yield {'type': 'tool_call_delta', 'index': 0, 'id': 'large', 'function': {'name': 'large', 'arguments': '{}'}}
        else:
            yield {'type': 'text', 'text': 'done'}
    monkeypatch.setattr(loop, '_stream_completion', stream)
    async for _ in loop.stream('run', system_prompt='test', tools=[ToolDef('large', 'test', {}, tool)], session_id='large-result'):
        pass
    saved = AgentSession.get_or_create('large-result')
    tool_message = next(m for m in saved.messages if m['role'] == 'tool')
    assert len(tool_message['content']) < 5000
    assert 'FINAL ERROR' in tool_message['content']
    assert (tmp_path / 'large-result_tool_results/large.txt').read_text() == content


@pytest.mark.asyncio
async def test_file_windows_are_bounded_and_continuable(tmp_path):
    path = tmp_path / 'large.txt'
    path.write_text(('x' * 1000 + '\n') * 60)
    first = await _read_file(str(path), limit=60)
    assert len(first.content) < READ_MAX_CHARS + 200
    assert 'offset=19' in first.content
    second = await _read_file(str(path), offset=19, limit=2)
    assert second.content.startswith('20: ')
    path.write_text('x' * 100_000)
    line = await _read_file(str(path))
    assert len(line.content) < READ_MAX_CHARS + 200
    assert 'Line 1 truncated' in line.content


def test_output_buffer_preserves_tail_and_complete_file(tmp_path):
    output = OutputBuffer(tmp_path, inline_bytes=100)
    content = b'head' + b'x' * 1000 + b'failure at end'
    for offset in range(0, len(content), 19):
        output.write(content[offset:offset + 19])
    preview = output.finish()
    assert 'failure at end' in preview and preview.startswith('head')
    assert output.path.read_bytes() == content
    assert len(preview) < 500


def test_output_disk_limit_is_explicit(tmp_path):
    output = OutputBuffer(tmp_path, inline_bytes=100, file_bytes=200)
    output.write(b'x' * 400 + b'end')
    result = output.finish()
    assert 'file limit reached' in result
    assert output.path.stat().st_size == 200
    assert 'end' in result


def test_overflow_id_cannot_escape_directory(tmp_path):
    result = persist_tool_result('x' * 30_000, 'bash', '../escape', tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    assert not (tmp_path.parent / 'escape.txt').exists()


def test_cost_compaction_ceiling_does_not_expand_model_window():
    settings = CompactionSettings(max_context_tokens=120_000)
    assert should_compact(120_001, 500_000, settings)
    assert not should_compact(120_000, 500_000, settings)
    assert should_compact(90_000, 100_000, settings)
