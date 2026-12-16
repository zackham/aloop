"""Agent loop backend — provider-agnostic, multi-provider."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
import uuid
from collections import OrderedDict
from typing import Any, AsyncIterator

import httpx

from .compaction import (
    CompactionEntry,
    CompactionSettings,
    compact_context,
    estimate_context_tokens,
    get_compaction_settings,
    persist_tool_result,
    restore_recent_files,
    should_compact,
)
from .config import LoopConfig, load_mode, resolve_mode_system_prompt
from .executor import AgentExecutor, InProcessExecutor
from .models import ModelConfig, get_model
from .providers import ProviderConfig, get_provider, get_default_provider_name
from .types import ModeConflictError
from .session import AgentSession
from .hooks import (
    run_before_tool,
    run_register_tools,
    run_on_loop_start,
    run_on_loop_end,
    run_on_turn_start,
    run_on_turn_end,
    run_on_pre_compaction,
    run_on_post_compaction,
)
from .tools import ALL_TOOLS, ANALYSIS_TOOLS
from .tools_base import ToolDef, ToolRejected, ToolResult
from .types import EventType, InferenceError, InferenceEvent, RunResult

MAX_RETRIES = 2
RETRY_DELAY = 1.0
RETRYABLE_CODES = {429, 502, 503, 504}
MAX_CONSECUTIVE_COMPACTION_FAILURES = 3
# Cap for _session_modes dict so long-running parents that spawn many
# child sessions don't leak memory. FIFO eviction once the cap is hit.
MAX_SESSION_MODES_ENTRIES = 1000
# Bookkeeping aloop hangs on its own message dicts. Part of the session store,
# never part of a provider's wire format.
INTERNAL_MESSAGE_KEYS = frozenset({"_synthetic", "turn_id", "_responses"})


def provider_routing(model) -> dict | None:
    """The request's `provider` object: the model's routing preferences, with its
    `order` merged in; None when it has neither."""
    routing = dict(getattr(model, "provider_preferences", None) or {})
    if model.provider_order:
        routing["order"] = list(model.provider_order)
    return routing or None


def wire_messages(messages: list[dict], *, strict: bool = False) -> list[dict]:
    """Messages as the endpoint sees them, with aloop's bookkeeping stripped.

    `reasoning_content` is on the assistant message because DeepSeek requires
    it back; providers that don't know it ignore it, so it stays for everyone
    but a strict_payload endpoint, which 400s on it.
    """
    drop = INTERNAL_MESSAGE_KEYS | ({"reasoning_content"} if strict else frozenset())
    return [{k: v for k, v in m.items() if k not in drop} for m in messages]


def _cached_tokens_from_usage(usage: dict) -> int:
    """Prompt-cache read count, across both naming conventions we see.

    Agent loops re-send a monotonically growing prefix every turn, so input
    dominates the bill (85-98% of tokens in practice) and the cached share of it
    is the single number that says whether that prefix is being paid for once or
    every iteration. It was previously read only on the xAI Responses path, which
    made caching unobservable on the chat-completions path every other provider
    uses — and providers that cache AUTOMATICALLY (DeepSeek, Gemini 2.5+, Grok)
    are exactly the ones where you cannot infer it from the request either.

      - `cached_tokens` flat        — what responses_api._normalize_usage emits
      - `prompt_tokens_details.cached_tokens` — OpenAI-compatible (OpenRouter et al)

    Absent renders 0: this is a read counter, not a measurement flag.
    """
    flat = usage.get("cached_tokens")
    if flat:
        return int(flat)
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(details, dict):
        return int(details.get("cached_tokens", 0) or 0)
    return 0


class ALoop:
    def __init__(
        self,
        model: str | ModelConfig,
        api_key: str | None = None,
        provider: str | ProviderConfig | None = None,
        config: LoopConfig | None = None,
        max_retry_delay: float = 60.0,
        executor: AgentExecutor | None = None,
        # Reasoning controls — sent on every request unless overridden per-call.
        # `thinking`: "enabled" | "disabled" | None (server default).
        # `reasoning_effort`: "high" | "max" | None (server default).
        thinking: str | None = None,
        reasoning_effort: str | None = None,
        # Deprecated individual params — use config instead
        max_iterations: int | None = None,
        compaction_settings: CompactionSettings | None = None,
        max_session_age: float | None = None,
        max_session_messages: int | None = None,
    ):
        self.model_config = get_model(model) if isinstance(model, str) else model

        # Resolve provider
        if isinstance(provider, ProviderConfig):
            self.provider = provider
        elif isinstance(provider, str):
            self.provider = get_provider(provider)
        else:
            self.provider = get_provider(get_default_provider_name())

        # Resolve API key: explicit > provider-specific env var > generic
        self.api_key = (
            api_key
            or (os.environ.get(self.provider.env_key, "") if self.provider.env_key else "")
            or os.environ.get("ALOOP_API_KEY", "")
        )

        # Build effective config: explicit config > individual params > defaults
        if config is None:
            config = LoopConfig()
        self.config = config

        # Individual params override config for backward compat
        if max_iterations is not None:
            self.config.max_iterations = max_iterations
        if max_session_age is not None:
            self.config.max_session_age = max_session_age
        if max_session_messages is not None:
            self.config.max_session_messages = max_session_messages
        if compaction_settings is not None:
            self.config.compaction = compaction_settings

        # Convenience accessors
        self.max_iterations = self.config.max_iterations
        self.max_retry_delay = max_retry_delay
        self.max_session_age = self.config.max_session_age
        self.max_session_messages = self.config.max_session_messages

        # session_id -> mode_name. Bounded FIFO so long-running parents
        # that spawn many child sessions don't leak memory.
        self._session_modes: "OrderedDict[str, str]" = OrderedDict()
        # Lazily-cached project config — populated on first need so we
        # don't reload from disk for every fork spawn.
        self._cached_project_config: dict | None = None
        # Lazily-cached subagent_config validation result. We log
        # warnings the first time the agent tool is injected so users
        # see config errors at runtime, not just via `aloop config validate`.
        self._subagent_config_validated: bool = False

        # Store constructor defaults (mode overrides are per-stream-call)
        self._default_model_config = self.model_config
        self._default_provider = self.provider
        self._default_compaction = self.config.compaction
        self._default_max_iterations = self.config.max_iterations

        # Permission state (set per-stream-call based on mode)
        self._active_permissions: dict | None = None
        self._active_allowed_tools: set[str] | None = None

        # Subagent state — tracked per-stream-call so the agent tool /
        # executor can read them while a stream is running.
        self.executor: AgentExecutor = executor or InProcessExecutor()
        self._current_mode_name: str | None = None
        self._current_session: AgentSession | None = None

        self._input_tokens = 0
        self._output_tokens = 0
        # Subset of _input_tokens the provider served from its prompt cache.
        self._cached_tokens = 0
        # Exact provider-billed cost accumulated from usage deltas (xAI
        # Responses). 0.0 means "not reported" → cost_usd falls back to the
        # registry-price estimate.
        self._provider_cost_usd = 0.0
        self.compaction_settings = self.config.compaction
        self._last_compaction: CompactionEntry | None = None
        self._last_usage: dict | None = None
        self._last_usage_index: int | None = None
        self._compaction_failures: int = 0

        # Reasoning controls — defaults; per-stream-call overrides applied
        # transiently in stream() so they round-trip cleanly across calls.
        self._default_thinking: str | None = thinking
        self._default_reasoning_effort: str | None = reasoning_effort
        self._thinking: str | None = thinking
        self._reasoning_effort: str | None = reasoning_effort

    @staticmethod
    def _resolve_provider_api_key(provider: ProviderConfig) -> str:
        """Resolve api_key for a provider: env var → credentials file → ''.

        Used when a mode swaps the provider mid-flight; the constructor's
        api_key may not match the new provider.
        """
        if not provider.env_key:
            return ""
        key = os.environ.get(provider.env_key, "")
        if key:
            return key
        # Fall back to credentials file (key may be stored under env_key name).
        cred_path = os.path.expanduser("~/.aloop/credentials.json")
        try:
            with open(cred_path) as f:
                creds = json.load(f)
            return creds.get(provider.env_key, creds.get("api_key", "")) or ""
        except (OSError, json.JSONDecodeError):
            return ""

    def _record_session_mode(self, session_id: str, mode_name: str) -> None:
        """Record session_id -> mode_name with FIFO eviction at cap.

        Long-running parents that spawn many child sessions could leak
        memory if the dict grew unbounded. We cap at MAX_SESSION_MODES_ENTRIES
        and evict the oldest entry on overflow.
        """
        if session_id in self._session_modes:
            # Refresh ordering — most recently touched entry moves to end.
            self._session_modes.move_to_end(session_id)
        self._session_modes[session_id] = mode_name
        while len(self._session_modes) > MAX_SESSION_MODES_ENTRIES:
            self._session_modes.popitem(last=False)

    @property
    def cost_usd(self) -> float:
        # Prefer exact provider-billed cost when the API reports it (xAI
        # Responses `cost_in_usd_ticks`); estimate from registry prices
        # otherwise. Within one stream() call the provider is fixed, so the
        # two never mix meaningfully.
        if self._provider_cost_usd:
            return self._provider_cost_usd
        return (
            self._input_tokens * self.model_config.cost_input / 1_000_000
            + self._output_tokens * self.model_config.cost_output / 1_000_000
        )

    @property
    def usage(self) -> dict:
        return {
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "cached_tokens": self._cached_tokens,
            "cost_usd": self.cost_usd,
            "model": self.model_config.id,
        }

    async def stream(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDef] | None = None,
        extra_tools: list[ToolDef] | None = None,
        session_id: str | None = None,
        mode: str | None = None,
        persist_session: bool = True,
        inject_context: bool = True,
        response_format: dict | None = None,
        # Override the per-request output token cap. None falls back to
        # min(8192, model.max_output). Pass a larger value for long outputs.
        max_tokens: int | None = None,
        context: dict | None = None,
        fork_from: str | None = None,
        fork_at: str | None = None,
        replace_turn: str | None = None,
        # Per-call reasoning overrides. None falls through to mode config
        # and then to the constructor default. Pass "enabled" / "disabled"
        # / "high" / "max" to override.
        thinking: str | None = None,
        reasoning_effort: str | None = None,
        # Deprecated — use session_id
        session_key: str | None = None,
        **kwargs,
    ) -> AsyncIterator[InferenceEvent]:
        if not self.api_key:
            yield InferenceEvent.error("OPENROUTER_API_KEY is not configured")
            return

        # Backward compat: session_key → session_id
        if session_id is None and session_key is not None:
            session_id = session_key

        # Reset per-stream subagent state. _current_mode_name and
        # _current_session are read by the executor / agent tool.
        self._current_mode_name = None
        self._current_session = None

        # ── Mode resolution ──────────────────────────────────────────
        # Precedence: explicit stream() kwargs > mode config > constructor defaults
        mode_config: dict = {}
        project_config: dict = {}
        effective_model_config = self._default_model_config
        effective_provider = self._default_provider
        effective_compaction = self._default_compaction
        effective_max_iterations = self._default_max_iterations

        if mode is not None:
            # Load project config for mode definitions
            from .system_prompt import _load_aloop_config
            from . import get_project_root
            project_root = get_project_root()
            project_config = _load_aloop_config(project_root)
            mode_config = load_mode(mode, project_config)

            # ModeConflictError: same session, different mode
            if session_id and session_id in self._session_modes:
                existing_mode = self._session_modes[session_id]
                if existing_mode != mode:
                    raise ModeConflictError(
                        f"Session {session_id!r} was created with mode {existing_mode!r}, "
                        f"cannot switch to {mode!r}. Create a new session."
                    )

            # Track mode for this session
            if session_id:
                self._record_session_mode(session_id, mode)

            # Track current mode on the instance so the agent tool /
            # executor can read it (for spawn_metadata, fork mode label).
            self._current_mode_name = mode

            # Apply mode's model (unless overridden by explicit stream kwargs —
            # we can't detect that here, so model/provider in mode only apply
            # if they are present in mode_config)
            if "model" in mode_config:
                effective_model_config = get_model(mode_config["model"])
            if "provider" in mode_config:
                p = mode_config["provider"]
                effective_provider = get_provider(p) if isinstance(p, str) else p
            if "compaction" in mode_config:
                mc = mode_config["compaction"]
                effective_compaction = CompactionSettings(
                    enabled=mc.get("enabled", effective_compaction.enabled),
                    reserve_tokens=mc.get("reserve_tokens", effective_compaction.reserve_tokens),
                    keep_recent_tokens=mc.get("keep_recent_tokens", effective_compaction.keep_recent_tokens),
                    max_tool_result_chars=mc.get("max_tool_result_chars", effective_compaction.max_tool_result_chars),
                    max_context_tokens=mc.get("max_context_tokens", effective_compaction.max_context_tokens),
                    compact_instructions=mc.get("compact_instructions", effective_compaction.compact_instructions),
                )
            if "max_iterations" in mode_config:
                effective_max_iterations = mode_config["max_iterations"]

            # Apply mode's system_prompt (unless caller passed explicit system_prompt)
            if system_prompt is None:
                mode_sp = resolve_mode_system_prompt(mode_config)
                if mode_sp is not None:
                    system_prompt = mode_sp
        else:
            # No mode — still track session as having no mode for conflict detection
            if session_id and session_id in self._session_modes:
                existing_mode = self._session_modes[session_id]
                if existing_mode is not None:
                    raise ModeConflictError(
                        f"Session {session_id!r} was created with mode {existing_mode!r}, "
                        f"cannot switch to no mode. Create a new session."
                    )

        # Tool merge behavior:
        # 1. If tools= is explicitly set → REPLACE entire set (explicit override)
        # 2. Otherwise: start with mode's tool list (or defaults),
        #    add register_tools hooks, add extra_tools
        # When a mode defines tools, ALL_TOOLS is the available pool
        # (includes grep/find/ls for readonly modes).
        if tools is not None:
            # Explicit override — use exactly what was passed
            pass
        else:
            if mode_config.get("tools"):
                # Mode defines a tool whitelist — filter from full pool
                all_available = list(ALL_TOOLS)
                hook_tools = run_register_tools()
                if hook_tools:
                    all_available.extend(hook_tools)
                allowed_names = set(mode_config["tools"])
                if "*" in allowed_names:
                    tools = all_available
                else:
                    tools = [t for t in all_available if t.name in allowed_names]
            else:
                # Start with defaults (CODING_TOOLS — no grep/find/ls)
                tools = list(ANALYSIS_TOOLS)
                # Add tools from register_tools hooks
                hook_tools = run_register_tools()
                if hook_tools:
                    tools.extend(hook_tools)
            # Add extra_tools if provided
            if extra_tools:
                tools.extend(extra_tools)

        # Resolve permissions: global config → project config → mode config
        # Mode permissions override project-level. No permissions key = no restrictions.
        if mode is not None:
            from .system_prompt import _load_aloop_config
            from . import get_project_root as _gpr
            _pc = _load_aloop_config(_gpr())
            base_perms = _pc.get("permissions")
            mode_perms = mode_config.get("permissions")
            if mode_perms and base_perms:
                # Mode overrides project — merge paths.deny (union), rest mode wins
                merged = dict(base_perms)
                merged.update(mode_perms)
                if "paths" in base_perms and "paths" in mode_perms:
                    merged_paths = dict(base_perms["paths"])
                    merged_paths.update(mode_perms["paths"])
                    # Deny lists are additive
                    base_deny = base_perms.get("paths", {}).get("deny", [])
                    mode_deny = mode_perms.get("paths", {}).get("deny", [])
                    if base_deny or mode_deny:
                        merged_paths["deny"] = list(set(base_deny + mode_deny))
                    merged["paths"] = merged_paths
                self._active_permissions = merged
            else:
                self._active_permissions = mode_perms or base_perms
        else:
            self._active_permissions = None
        # NOTE: _active_allowed_tools is set later after _maybe_inject_agent_tool
        # runs (so the agent tool is included in the allowed set when it gets
        # injected). The previous assignment here was redundant and is removed.

        # Apply effective config for this stream call (mode may override).
        # These are set per-call; _default_* stores the constructor values.
        self.model_config = effective_model_config
        self.provider = effective_provider
        self.compaction_settings = effective_compaction
        self.max_iterations = effective_max_iterations

        # If mode swapped the provider, re-resolve the api_key against the
        # new provider's env_key / credentials file. Otherwise a constructor
        # api_key (e.g. OpenRouter's) bleeds into a different provider's call.
        if effective_provider is not self._default_provider:
            new_key = self._resolve_provider_api_key(effective_provider)
            if new_key:
                self.api_key = new_key

        # Reasoning controls — precedence: per-call kwarg > mode > constructor.
        # `or`-chain works because None is the only falsy value we accept;
        # "enabled"/"disabled"/"high"/"max" are all truthy.
        self._thinking = (
            thinking
            or mode_config.get("thinking")
            or self._default_thinking
        )
        self._reasoning_effort = (
            reasoning_effort
            or mode_config.get("reasoning_effort")
            or self._default_reasoning_effort
        )

        # Build tool context from explicit context dict + any legacy kwargs
        tool_context = self._build_tool_context(context=context, kwargs=kwargs)

        # ── Fork / replace_turn handling ────────────────────────────────
        session: AgentSession | None = None
        messages: list[dict[str, Any]] = []
        effective_session_id: str | None = session_id

        if fork_from is not None:
            if fork_at is None:
                # Fork at the last turn — find the last turn_id in parent
                parent = AgentSession.load(fork_from)
                if parent is None:
                    raise ValueError(f"Fork source session not found: {fork_from}")
                resolved = parent.resolve_messages()
                for msg in reversed(resolved):
                    if msg.get("turn_id"):
                        fork_at = msg["turn_id"]
                        break
                if fork_at is None:
                    raise ValueError(f"No turns found in session {fork_from}")

            child = AgentSession.fork(parent_session_id=fork_from, fork_turn_id=fork_at)
            session = child
            messages = child.resolve_messages()
            effective_session_id = child.session_id
            persist_session = True
            self._last_compaction = None

            # Propagate parent's mode label to fork child so recursive
            # fork-from-fork can use the same spawnable_modes config.
            inherited_mode_name = self._session_modes.get(fork_from)
            if inherited_mode_name and effective_session_id:
                self._record_session_mode(effective_session_id, inherited_mode_name)
                self._current_mode_name = inherited_mode_name

        elif replace_turn is not None:
            if session_id is None:
                raise ValueError("replace_turn requires session_id")
            existing = AgentSession.load(session_id)
            if existing is None:
                raise ValueError(f"Session {session_id} not found")

            # Find ordered unique turn_ids
            turn_ids: list[str] = []
            for msg in existing.resolve_messages():
                tid = msg.get("turn_id")
                if tid and tid not in turn_ids:
                    turn_ids.append(tid)

            if replace_turn not in turn_ids:
                raise ValueError(f"Turn {replace_turn} not found in session {session_id}")

            replace_idx = turn_ids.index(replace_turn)
            if replace_idx == 0:
                # Replacing first turn — clear all messages
                existing.messages = []
            else:
                # Keep messages up to and including the turn before replace_turn
                keep_turn = turn_ids[replace_idx - 1]
                resolved_msgs = existing.resolve_messages()
                cut = 0
                for i, msg in enumerate(resolved_msgs):
                    if msg.get("turn_id") == keep_turn:
                        cut = i + 1
                existing.messages = resolved_msgs[:cut]
                # If this was a fork, we've now inlined parent messages — clear fork refs
                existing.fork_from = None
                existing.fork_turn_id = None

            existing.save_context()
            session = existing
            messages = list(existing.messages)
            effective_session_id = session_id
            persist_session = True
            self._last_compaction = session.last_compaction

        else:
            # Normal (non-fork) session resolution
            session = self._resolve_session(
                session_id=session_id, persist_session=persist_session,
            )
            if session:
                messages = list(session.messages)
                self._last_compaction = session.last_compaction
            else:
                messages = []
                self._last_compaction = None

            # Resolve the effective session_id for event tagging
            effective_session_id = session.session_id if session else session_id

        # Track the live session on the instance so the executor can
        # save_context() before forking, and so the agent tool can read
        # the parent session id.
        self._current_session = session

        # Subagent tool injection: if the current mode opts in (via
        # spawnable_modes or can_fork), build and inject the agent tool.
        # This must run after fork branch (so _current_mode_name is set
        # for fork-from-fork) and after session resolution.
        if tools is not None:
            self._maybe_inject_agent_tool(
                tools_list=tools,
                mode_config=mode_config,
                project_config=project_config,
            )
        # Canonical place where _active_allowed_tools is set for this
        # stream call. Must run AFTER _maybe_inject_agent_tool so the
        # injected agent tool is included in the allowed set, and AFTER
        # the tool merge above so all sources are reflected.
        self._active_allowed_tools = {t.name for t in tools} if tools else None

        if prompt:
            user_msg = {"role": "user", "content": prompt}
            messages.append(user_msg)
            if session:
                session.log_message(user_msg)

        system_prompt, injection_messages = await self._build_system_prompt(
            system_prompt=system_prompt,
            inject_context=inject_context,
            context_kwargs={k: v for k, v in kwargs.items() if k.startswith("topic_")},
        )

        tool_schemas = [t.to_schema() for t in tools] if tools else None
        accumulated_text = ""

        self._input_tokens = 0
        self._output_tokens = 0
        self._cached_tokens = 0
        self._provider_cost_usd = 0.0
        self._last_usage = None
        self._last_usage_index = None

        # Responses-API chain state, scoped to this stream() call: lets the
        # tool loop chain iterations server-side via previous_response_id
        # (see responses_api.py). Harmless (unused) on chat-completions.
        responses_chain: dict = {}

        # Emit LOOP_START before the first turn
        yield InferenceEvent(
            EventType.LOOP_START,
            {
                "session_id": effective_session_id,
                "model": self.model_config.id,
                "provider": self.provider.name,
            },
            session_id=effective_session_id,
        )

        # Hook: on_loop_start
        loop_hook_context = {
            "session_id": effective_session_id,
            "model": self.model_config.id,
            "provider": self.provider.name,
            **(tool_context or {}),
        }
        run_on_loop_start(loop_hook_context)

        iteration_count = 0
        for iteration in range(self.max_iterations):
            iteration_count = iteration + 1
            turn_id = uuid.uuid4().hex[:12]

            # Stamp turn_id on the user message (iteration 0 only)
            if iteration == 0:
                for m in reversed(messages):
                    if m.get("role") == "user" and "turn_id" not in m:
                        m["turn_id"] = turn_id
                        break

            # Track per-turn token deltas
            turn_input_before = self._input_tokens
            turn_output_before = self._output_tokens

            yield InferenceEvent(
                EventType.TURN_START,
                {"iteration": iteration, "turn_id": turn_id},
                session_id=effective_session_id,
                turn_id=turn_id,
            )

            # Hook: on_turn_start
            run_on_turn_start({
                "session_id": effective_session_id,
                "iteration": iteration,
                "turn_id": turn_id,
                **(tool_context or {}),
            })

            content = ""
            reasoning = ""
            tool_calls: list[dict[str, Any]] = []
            turn_usage: dict | None = None
            response_state: dict | None = None
            in_thinking = False

            def _close_thinking():
                nonlocal in_thinking
                if in_thinking:
                    end_evt = InferenceEvent.thinking_end()
                    end_evt.session_id = effective_session_id
                    end_evt.turn_id = turn_id
                    in_thinking = False
                    return end_evt
                return None

            try:
                async for delta in self._stream_completion(
                    messages, system_prompt, tool_schemas,
                    response_format=response_format,
                    max_tokens=max_tokens,
                    thinking=self._thinking,
                    reasoning_effort=self._reasoning_effort,
                    chain=responses_chain,
                ):
                    delta_type = delta.get("type")

                    if delta_type == "thinking":
                        thinking_text = delta.get("text", "")
                        if not thinking_text:
                            continue
                        reasoning += thinking_text
                        if not in_thinking:
                            start_evt = InferenceEvent.thinking_start()
                            start_evt.session_id = effective_session_id
                            start_evt.turn_id = turn_id
                            in_thinking = True
                            yield start_evt
                        evt = InferenceEvent.thinking(thinking_text)
                        evt.session_id = effective_session_id
                        evt.turn_id = turn_id
                        yield evt

                    elif delta_type == "text":
                        end_evt = _close_thinking()
                        if end_evt is not None:
                            yield end_evt
                        text_delta = delta["text"]
                        content += text_delta
                        accumulated_text += text_delta
                        evt = InferenceEvent.text(text_delta)
                        evt.session_id = effective_session_id
                        evt.turn_id = turn_id
                        yield evt

                    elif delta_type == "tool_call_delta":
                        end_evt = _close_thinking()
                        if end_evt is not None:
                            yield end_evt
                        self._accumulate_tool_call(tool_calls, delta)

                    elif delta_type == "response_state":
                        response_state = delta["state"]

                    elif delta_type == "usage":
                        usage = delta.get("usage") or {}
                        turn_usage = usage
                        self._input_tokens += int(
                            usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
                        )
                        self._output_tokens += int(
                            usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
                        )
                        self._cached_tokens += _cached_tokens_from_usage(usage)
                        # Exact provider-billed cost (xAI Responses reports
                        # cost_in_usd_ticks). Preferred over the registry
                        # estimate in cost_usd when present.
                        exact = usage.get("cost_usd_exact")
                        if exact:
                            self._provider_cost_usd += float(exact)

                    elif delta_type == "error":
                        evt = InferenceEvent.error(delta["message"])
                        evt.session_id = effective_session_id
                        evt.turn_id = turn_id
                        yield evt
                        if session:
                            session.messages = [m for m in messages if not m.get("_synthetic")]
                            session.last_compaction = self._last_compaction
                            session.save_context()
                        return

            except Exception as exc:
                evt = InferenceEvent.error(str(exc))
                evt.session_id = effective_session_id
                evt.turn_id = turn_id
                yield evt
                if session:
                    session.messages = [m for m in messages if not m.get("_synthetic")]
                    session.last_compaction = self._last_compaction
                    session.save_context()
                return

            # Close any unterminated thinking block at turn end (model emitted
            # thinking but no follow-up text/tool_call before stream closed).
            end_evt = _close_thinking()
            if end_evt is not None:
                yield end_evt

            # Compute per-turn token deltas and cost
            turn_input_tokens = self._input_tokens - turn_input_before
            turn_output_tokens = self._output_tokens - turn_output_before
            turn_cost = (
                turn_input_tokens * self.model_config.cost_input / 1_000_000
                + turn_output_tokens * self.model_config.cost_output / 1_000_000
            ) if (turn_input_tokens or turn_output_tokens) else None

            assistant_msg: dict[str, Any]
            if tool_calls:
                assistant_msg = {
                    "role": "assistant",
                    "content": content or None,
                    "turn_id": turn_id,
                    "tool_calls": [
                        {
                            "id": tool_call.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": tool_call.get("function", {}).get("name", ""),
                                # Empty arguments must round-trip as valid JSON:
                                # some providers (Alibaba/qwen) 400 on "" — and a
                                # persisted "" poisons every subsequent request
                                # in the session.
                                "arguments": tool_call.get("function", {}).get("arguments") or "{}",
                            },
                        }
                        for tool_call in tool_calls
                    ],
                }
            else:
                assistant_msg = {"role": "assistant", "content": content, "turn_id": turn_id}

            # DeepSeek requires `reasoning_content` to round-trip when thinking
            # is enabled. Persist on the assistant message; other OpenAI-compat
            # providers ignore unknown fields.
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if response_state:
                from .responses_api import assistant_fingerprint
                assistant_msg["_responses"] = {
                    **response_state, "fingerprint": assistant_fingerprint(assistant_msg),
                }

            # Empty response guard — model returned no content and no tool_calls
            if not tool_calls and not content:
                if session:
                    session.log_event("empty_response", {"iteration": iteration})
                    session.messages = [m for m in messages if not m.get("_synthetic")]
                    session.last_compaction = self._last_compaction
                    session.save_context()
                turn_end_data = {
                    "iteration": iteration,
                    "turn_id": turn_id,
                    "input_tokens": turn_input_tokens,
                    "output_tokens": turn_output_tokens,
                    "cost_usd": turn_cost,
                }
                yield InferenceEvent(
                    EventType.TURN_END,
                    turn_end_data,
                    session_id=effective_session_id,
                    turn_id=turn_id,
                )
                run_on_turn_end(
                    {"session_id": effective_session_id, "iteration": iteration, "turn_id": turn_id, **(tool_context or {})},
                    turn_end_data,
                )
                loop_end_data = {
                    "text": accumulated_text,
                    "session_id": effective_session_id,
                    "input_tokens": self._input_tokens,
                    "output_tokens": self._output_tokens,
                    "cached_tokens": self._cached_tokens,
                    "cost_usd": self.cost_usd or None,
                    "model": self.model_config.id,
                    "turns": iteration_count,
                }
                run_on_loop_end(loop_hook_context, loop_end_data)
                yield InferenceEvent(
                    EventType.LOOP_END,
                    loop_end_data,
                    session_id=effective_session_id,
                )
                return

            messages.append(assistant_msg)
            if turn_usage:
                self._last_usage = turn_usage
                self._last_usage_index = len(messages) - 1

            if session:
                session.log_message(assistant_msg)

            # Save the parent's current turn to disk BEFORE running tools.
            # This is required so that tools can fork from the parent at
            # the current turn — fork() reads from context.json on disk.
            if session and tool_calls:
                try:
                    session.messages = [m for m in messages if not m.get("_synthetic")]
                    session.last_compaction = self._last_compaction
                    session.save_context()
                except OSError:
                    pass

            if not tool_calls:
                if session:
                    session.messages = [m for m in messages if not m.get("_synthetic")]
                    session.last_compaction = self._last_compaction
                    session.save_context()

                turn_end_data = {
                    "iteration": iteration,
                    "turn_id": turn_id,
                    "input_tokens": turn_input_tokens,
                    "output_tokens": turn_output_tokens,
                    "cost_usd": turn_cost,
                }
                yield InferenceEvent(
                    EventType.TURN_END,
                    turn_end_data,
                    session_id=effective_session_id,
                    turn_id=turn_id,
                )
                run_on_turn_end(
                    {"session_id": effective_session_id, "iteration": iteration, "turn_id": turn_id, **(tool_context or {})},
                    turn_end_data,
                )
                loop_end_data = {
                    "text": accumulated_text,
                    "session_id": effective_session_id,
                    "input_tokens": self._input_tokens,
                    "output_tokens": self._output_tokens,
                    "cached_tokens": self._cached_tokens,
                    "cost_usd": self.cost_usd or None,
                    "model": self.model_config.id,
                    "turns": iteration_count,
                }
                run_on_loop_end(loop_hook_context, loop_end_data)
                yield InferenceEvent(
                    EventType.LOOP_END,
                    loop_end_data,
                    session_id=effective_session_id,
                )
                return

            for tool_call in tool_calls:
                function_data = tool_call.get("function", {})
                name = function_data.get("name", "")
                tool_call_id = tool_call.get("id", "")

                try:
                    args = json.loads(function_data.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}

                evt = InferenceEvent.tool_start(name, tool_call_id, args)
                evt.session_id = effective_session_id
                evt.turn_id = turn_id
                yield evt

                tool_def = next((tool for tool in (tools or []) if tool.name == name), None)
                if not tool_def:
                    result = ToolResult(content=f"Unknown tool: {name}", is_error=True)
                else:
                    try:
                        result = await self._execute_tool(
                            tool_def,
                            args,
                            tool_context=tool_context,
                            turn_id=turn_id,
                            session_id=effective_session_id,
                        )
                    except Exception as exc:
                        result = ToolResult(content=f"Error: {exc}", is_error=True)

                evt = InferenceEvent.tool_end(name, tool_call_id, result.content, result.is_error)
                evt.session_id = effective_session_id
                evt.turn_id = turn_id
                yield evt

                overflow_dir = session.session_dir / f"{session.session_id}_tool_results" if session else None
                persisted = persist_tool_result(
                    result.content,
                    tool_name=name,
                    tool_call_id=tool_call_id,
                    overflow_dir=overflow_dir,
                    max_chars=self.compaction_settings.max_tool_result_chars,
                )
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": persisted,
                    "turn_id": turn_id,
                }
                messages.append(tool_msg)
                if session:
                    session.log_message(tool_msg)

            # Emit TURN_END after tool execution, before compaction/next iteration
            turn_end_data = {
                "iteration": iteration,
                "turn_id": turn_id,
                "input_tokens": turn_input_tokens,
                "output_tokens": turn_output_tokens,
                "cost_usd": turn_cost,
            }
            yield InferenceEvent(
                EventType.TURN_END,
                turn_end_data,
                session_id=effective_session_id,
                turn_id=turn_id,
            )
            run_on_turn_end(
                {"session_id": effective_session_id, "iteration": iteration, "turn_id": turn_id, **(tool_context or {})},
                turn_end_data,
            )

            if self.compaction_settings.enabled:
                # Full compaction — only if over threshold
                if self._compaction_failures < MAX_CONSECUTIVE_COMPACTION_FAILURES:
                    try:
                        ctx_tokens = estimate_context_tokens(
                            messages,
                            self._last_usage,
                            self._last_usage_index,
                        )
                        if should_compact(
                            ctx_tokens,
                            self.model_config.context_window,
                            self.compaction_settings,
                        ):
                            # Hook: on_pre_compaction
                            compaction_hook_ctx = {
                                "session_id": effective_session_id,
                                "context_tokens": ctx_tokens,
                                "message_count": len(messages),
                                **(tool_context or {}),
                            }
                            extra_instructions = run_on_pre_compaction(compaction_hook_ctx)

                            messages_before_count = len(messages)
                            tokens_before = ctx_tokens

                            # If hooks returned extra instructions, temporarily
                            # augment compaction settings
                            effective_settings = self.compaction_settings
                            if extra_instructions:
                                existing = self.compaction_settings.compact_instructions or ""
                                combined = f"{existing}\n\n{extra_instructions}".strip() if existing else extra_instructions
                                effective_settings = CompactionSettings(
                                    enabled=self.compaction_settings.enabled,
                                    reserve_tokens=self.compaction_settings.reserve_tokens,
                                    keep_recent_tokens=self.compaction_settings.keep_recent_tokens,
                                    max_tool_result_chars=self.compaction_settings.max_tool_result_chars,
                                    max_context_tokens=self.compaction_settings.max_context_tokens,
                                    compact_instructions=combined,
                                )

                            # Materialize forked children before compaction
                            # changes parent messages they depend on
                            if session:
                                for child_id in session.children():
                                    child_sess = AgentSession.load(child_id)
                                    if child_sess and child_sess.fork_from == session.session_id:
                                        child_sess.materialize()

                            messages, entry = await compact_context(
                                messages=messages,
                                model_config=self.model_config,
                                settings=effective_settings,
                                call_model_fn=self._summarize,
                                previous_entry=self._last_compaction,
                            )
                            if entry:
                                self._compaction_failures = 0
                                self._last_compaction = entry

                                # Post-compaction file restoration
                                restoration = restore_recent_files(
                                    entry.file_ops,
                                    kept_messages=messages[1:],
                                )
                                if restoration:
                                    messages = messages[:1] + restoration + messages[1:]

                                messages_after_count = len(messages)
                                tokens_after = estimate_context_tokens(
                                    messages,
                                    self._last_usage,
                                    self._last_usage_index,
                                )

                                yield InferenceEvent(
                                    EventType.COMPACTION,
                                    {
                                        "messages_before": messages_before_count,
                                        "messages_after": messages_after_count,
                                        "tokens_saved": tokens_before - tokens_after,
                                    },
                                    session_id=effective_session_id,
                                )

                                # Hook: on_post_compaction
                                run_on_post_compaction({
                                    "session_id": effective_session_id,
                                    "messages_before": messages_before_count,
                                    "messages_after": messages_after_count,
                                    "tokens_saved": tokens_before - tokens_after,
                                    **(tool_context or {}),
                                })

                                if session:
                                    session.log_event(
                                        "compaction",
                                        {
                                            "timestamp": entry.timestamp,
                                            "tokens_before": entry.tokens_before,
                                            "first_kept_index": entry.first_kept_index,
                                            "files_restored": len(restoration),
                                        },
                                    )
                    except Exception as exc:
                        self._compaction_failures += 1
                        if session:
                            session.log_event(
                                "compaction_error",
                                {
                                    "error": str(exc),
                                    "consecutive_failures": self._compaction_failures,
                                },
                            )
                        if self._compaction_failures >= MAX_CONSECUTIVE_COMPACTION_FAILURES:
                            if session:
                                session.log_event(
                                    "compaction_circuit_breaker",
                                    {"failures": self._compaction_failures},
                                )

            if session:
                session.messages = [m for m in messages if not m.get("_synthetic")]
                session.last_compaction = self._last_compaction
                session.save_context()

        if session:
            session.messages = [m for m in messages if not m.get("_synthetic")]
            session.last_compaction = self._last_compaction
            session.save_context()

        # Hook: on_loop_end (max iterations reached)
        run_on_loop_end(loop_hook_context, {
            "text": accumulated_text,
            "session_id": effective_session_id,
            "error": f"Max iterations ({self.max_iterations}) reached",
            "turns": iteration_count,
        })
        yield InferenceEvent.error(f"Max iterations ({self.max_iterations}) reached")

    async def run(self, prompt: str, **kwargs) -> RunResult:
        result: RunResult | None = None

        async for event in self.stream(prompt, **kwargs):
            if event.type == EventType.LOOP_END:
                result = RunResult(
                    text=event.data.get("text", ""),
                    session_id=event.data.get("session_id"),
                    input_tokens=event.data.get("input_tokens", 0),
                    output_tokens=event.data.get("output_tokens", 0),
                    cached_tokens=event.data.get("cached_tokens", 0),
                    cost_usd=event.data.get("cost_usd"),
                    model=event.data.get("model"),
                    turns=event.data.get("turns", 0),
                )
            elif event.type == EventType.ERROR:
                raise InferenceError(event.data.get("message", "Unknown error"))

        return result or RunResult(text="")

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> RunResult:
        """One-shot completion. No tools, no session, no hooks, no compaction.

        Uses the provider/model/api_key configured on this ALoop instance.

        Semantics:
          system_prompt: None or "" → no system message; "x" → sent as system message
          temperature: None → omitted (provider default); N → sent as temperature
          max_tokens: None → min(8192, model_config.max_output); N → sent as max_tokens
          response_format: None → omitted; dict → passed through (e.g. {"type": "json_object"})

        Returns:
          RunResult with text (joined streamed content), input_tokens,
          output_tokens, cost_usd, model (the resolved model id), and
          turns=1.

        Note on cost accuracy:
          cost_usd is computed from model_config.cost_input / cost_output
          in the aloop registry (~/.aloop/models.json). For models not
          registered there, costs fall back to _DEFAULT_COST_INPUT=1.0 /
          _DEFAULT_COST_OUTPUT=3.0 per million tokens — which will not
          match real provider pricing. Register the model via
          ~/.aloop/models.json (or use aloop.models.save_model) for
          accurate cost tracking.
        """
        if not self.api_key:
            raise InferenceError(
                f"{self.provider.env_key or 'API key'} is not configured"
            )

        sys_prompt = system_prompt if system_prompt else None
        messages = [{"role": "user", "content": prompt}]
        text_parts: list[str] = []
        usage: dict = {}

        # Reasoning controls — per-call kwargs > constructor default. (No mode
        # path here; complete() doesn't accept a mode.)
        eff_thinking = thinking or self._default_thinking
        eff_reasoning_effort = reasoning_effort or self._default_reasoning_effort

        async for chunk in self._stream_completion(
            messages, sys_prompt, tools=None,
            response_format=response_format,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=eff_thinking,
            reasoning_effort=eff_reasoning_effort,
        ):
            ctype = chunk.get("type")
            if ctype == "text":
                text_parts.append(chunk.get("text", ""))
            elif ctype == "thinking":
                # complete() returns final text only; reasoning is consumed
                # but not surfaced (use stream() to see thinking events).
                pass
            elif ctype == "usage":
                usage = chunk.get("usage") or {}
            elif ctype == "error":
                raise InferenceError(chunk.get("message", "inference error"))

        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        exact = usage.get("cost_usd_exact")
        cost = float(exact) if exact else (
            (input_tokens / 1_000_000) * self.model_config.cost_input
            + (output_tokens / 1_000_000) * self.model_config.cost_output
        )
        return RunResult(
            text="".join(text_parts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=_cached_tokens_from_usage(usage),
            cost_usd=cost,
            model=self.model_config.id,
            turns=1,
        )

    def _resolve_session(
        self,
        session_id: str | None = None,
        persist_session: bool = True,
        # Deprecated: accept kwargs dict for backward compat
        kwargs: dict | None = None,
    ) -> AgentSession | None:
        # Backward compat: pull from kwargs if explicit params not set
        if kwargs is not None:
            if persist_session and kwargs.get("persist_session", True) is False:
                persist_session = False
            if session_id is None:
                session_id = kwargs.get("session_key") or kwargs.get("session_id")

        if not persist_session:
            return None

        if not session_id:
            return None

        session = AgentSession.get_or_create(session_id=session_id)
        if session.messages and session.is_stale(
            max_age_seconds=self.max_session_age,
            max_messages=self.max_session_messages,
        ):
            session.log_event("session_auto_cleared", {
                "reason": "stale",
                "age_seconds": time.time() - session.last_active,
                "message_count": len(session.messages),
            })
            session.clear()
        return session

    async def _build_system_prompt(
        self,
        system_prompt: str | None,
        inject_context: bool,
        context_kwargs: dict | None = None,
    ) -> tuple[str | None, list[dict]]:
        # If no system prompt provided, build default harness sections
        if system_prompt is None:
            from .system_prompt import build_system_prompt
            system_prompt = build_system_prompt()

        if not inject_context:
            return system_prompt, []

        # If caller already provided a full system prompt (e.g. cli.py with
        # build_system_prompt()), skip hook-based injection to avoid duplication.
        if system_prompt:
            return system_prompt, []

        # Hook-based context injection
        from .hooks import run_gather_context
        context = run_gather_context("", **(context_kwargs or {}))
        if context:
            context_block = f"## Current Context\n\n{context}"
            return context_block, []

        return system_prompt, []

    async def _summarize(
        self,
        messages: list[dict],
        system_prompt: str,
        model: ModelConfig,
    ) -> str:
        # Responses-API providers (xAI) reject chat-completions payloads —
        # build the native non-streaming equivalent and parse `output`.
        # store=False: a throwaway summarization has no chaining value.
        if self.provider.api == "responses":
            from .responses_api import build_input_items

            payload = {
                "model": model.id,
                "input": [{"role": "system", "content": system_prompt}] + build_input_items(messages),
                "max_output_tokens": min(4096, model.max_output),
                "stream": False,
                "store": False,
            }
            headers = {"Authorization": f"Bearer {self.api_key}"}
            headers.update(self.provider.extra_headers)
            timeout = httpx.Timeout(timeout=120.0, connect=30.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(self.provider.base_url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
            parts: list[str] = []
            for item in data.get("output") or []:
                if item.get("type") == "message":
                    for block in item.get("content") or []:
                        if block.get("type") == "output_text":
                            parts.append(str(block.get("text", "")))
            return "".join(parts)

        payload: dict[str, Any] = {
            "model": model.id,
            "messages": (
                [{"role": "system", "content": system_prompt}]
                + wire_messages(messages, strict=self.provider.strict_payload)
            ),
            "max_tokens": min(4096, model.max_output),
            "stream": False,
        }

        routing = provider_routing(model) if self.provider.supports_provider_routing else None
        if routing:
            payload["provider"] = routing

        headers = {"Authorization": f"Bearer {self.api_key}"}
        headers.update(self.provider.extra_headers)

        if self.api_key and not self.provider.strict_payload:
            payload["api_key"] = self.api_key

        timeout = httpx.Timeout(timeout=120.0, connect=30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(self.provider.base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(str(block.get("text", "")))
            return "".join(text_parts)
        return str(content)

    def _build_tool_context(
        self,
        context: dict | None = None,
        kwargs: dict | None = None,
    ) -> dict:
        # Explicit context dict takes priority
        if context is not None:
            return dict(context)

        # Legacy: build from kwargs
        if kwargs is None:
            return {}

        explicit = kwargs.get("tool_context")
        if isinstance(explicit, dict):
            return dict(explicit)

        result: dict[str, Any] = {}
        for key in (
            "topic_id",
            "chat_id",
            "message_thread_id",
            "trigger",
            "session_key",
            "session_id",
        ):
            value = kwargs.get(key)
            if value is not None:
                result[key] = value
        return result

    def _load_cached_project_config(self) -> dict:
        """Lazily load and cache the project's .aloop config.

        Avoids re-reading config from disk for every fork spawn or every
        agent-tool injection. The cache lives for the lifetime of the
        ALoop instance.
        """
        if self._cached_project_config is not None:
            return self._cached_project_config

        from .system_prompt import _load_aloop_config
        from . import get_project_root

        try:
            self._cached_project_config = _load_aloop_config(get_project_root())
        except (OSError, json.JSONDecodeError, KeyError):
            self._cached_project_config = {}
        return self._cached_project_config

    def _maybe_inject_agent_tool(
        self,
        *,
        tools_list: list[ToolDef],
        mode_config: dict,
        project_config: dict,
    ) -> None:
        """Inject the 'agent' tool if the current mode opts in.

        Opt-in is determined by ``spawnable_modes`` or ``can_fork`` on the
        current mode's config. For fork-inherited mode (where the child
        stream has no explicit mode= but inherited a mode label from the
        parent via _current_mode_name), this loads the mode_config from
        project_config lazily.
        """
        from .tools.agent import build_agent_tool
        from .config import validate_subagent_config

        effective_mode_config = mode_config
        effective_project_config = project_config

        # Fork-inherited mode case: _current_mode_name was set by the
        # fork branch but we never loaded a mode_config. Use the cached
        # project config to look it up.
        if self._current_mode_name and not effective_mode_config:
            effective_project_config = self._load_cached_project_config()
            modes_dict = effective_project_config.get("modes", {}) if isinstance(effective_project_config, dict) else {}
            if isinstance(modes_dict, dict):
                cfg = modes_dict.get(self._current_mode_name, {})
                effective_mode_config = cfg if isinstance(cfg, dict) else {}
            else:
                effective_mode_config = {}

        if not isinstance(effective_mode_config, dict):
            return

        spawnable = effective_mode_config.get("spawnable_modes") or []
        can_fork_flag = effective_mode_config.get("can_fork", False)

        if not spawnable and not can_fork_flag:
            return

        # Tool whitelist check: if mode defines tools and "agent" is not
        # in the list (and not "*"), the user must have explicitly opted
        # in via spawnable_modes/can_fork. Per Decision 1 Option A in the
        # plan, opting in implies tool injection — auto-add.
        # (We still skip if user already passed an "agent" tool.)
        if any(t.name == "agent" for t in tools_list):
            return

        all_modes = (
            effective_project_config.get("modes", {})
            if isinstance(effective_project_config, dict)
            else {}
        )
        if not isinstance(all_modes, dict):
            all_modes = {}

        # Runtime validation: log subagent config errors as session events
        # the first time the agent tool is injected on this ALoop instance.
        # Users with bad config get visibility without needing to run
        # `aloop config validate` separately.
        if not self._subagent_config_validated:
            self._subagent_config_validated = True
            try:
                errors = validate_subagent_config(effective_project_config or {})
            except (TypeError, AttributeError):
                errors = []
            if errors and self._current_session is not None:
                for err in errors:
                    self._current_session.log_event(
                        "subagent_config_warning", {"error": err}
                    )

        agent_tool = build_agent_tool(
            spawnable_modes=list(spawnable),
            can_fork=bool(can_fork_flag),
            all_modes=all_modes,
            parent_loop=self,
            executor=self.executor,
            current_mode_name=self._current_mode_name,
        )
        tools_list.append(agent_tool)

    async def _execute_tool(
        self,
        tool_def: ToolDef,
        args: dict,
        *,
        tool_context: dict | None = None,
        turn_id: str | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        # Priority 0: built-in permission check (before user hooks)
        from .permissions import check_permissions, PermissionDenied
        try:
            check_permissions(
                tool_def.name, args,
                allowed_tools=self._active_allowed_tools,
                permissions=self._active_permissions,
            )
        except PermissionDenied as exc:
            return ToolResult(content=str(exc.reason), is_error=True)

        # Run before_tool hooks (permissions, firebreaks, etc.)
        hook_result = run_before_tool(
            tool_def.name, args, **(tool_context or {}),
        )
        if not hook_result.get("allow", True):
            # Check for ToolResult short-circuit from hook
            if "tool_result" in hook_result:
                return hook_result["tool_result"]
            return ToolResult(
                content=hook_result.get("reason", f"Blocked by hook: {tool_def.name}"),
                is_error=True,
            )
        if "args" in hook_result:
            args = hook_result["args"]

        call_args = dict(args)
        # Build the context dict to inject into the tool's _context
        # parameter. This always includes turn_id and session_id if
        # known (the agent tool needs both to fork at the right point).
        ctx_to_inject: dict | None = None
        if tool_context or turn_id or session_id:
            ctx_to_inject = dict(tool_context or {})
            if turn_id is not None:
                ctx_to_inject["turn_id"] = turn_id
            if session_id is not None and "session_id" not in ctx_to_inject:
                ctx_to_inject["session_id"] = session_id

        if ctx_to_inject is not None:
            try:
                sig = inspect.signature(tool_def.execute)
                accepts_var_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                if "_context" in sig.parameters or accepts_var_kwargs:
                    call_args["_context"] = ctx_to_inject
            except (TypeError, ValueError):  # pragma: no cover - builtins/callables without signature
                pass

        result = tool_def.execute(**call_args)
        if inspect.isawaitable(result):
            result = await result

        if isinstance(result, ToolResult):
            return result
        if isinstance(result, dict):
            return ToolResult(content=json.dumps(result))
        return ToolResult(content=str(result))

    def _accumulate_tool_call(self, tool_calls: list[dict], delta: dict) -> None:
        idx = int(delta.get("index", 0) or 0)
        while idx >= len(tool_calls):
            tool_calls.append({"id": "", "function": {"name": "", "arguments": ""}})

        if delta.get("id"):
            tool_calls[idx]["id"] = delta["id"]

        fn = delta.get("function", {})
        if fn.get("name"):
            tool_calls[idx]["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            tool_calls[idx]["function"]["arguments"] += fn["arguments"]

    async def _stream_completion(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None,
        tools: list[dict] | None,
        response_format: dict | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
        # Per-stream()-call previous_response_id chain state for the
        # Responses API path. None (e.g. from complete()) disables chaining.
        chain: dict | None = None,
    ) -> AsyncIterator[dict]:
        # Native Responses API providers (xAI) use a different wire format;
        # the transport lives in responses_api.py and yields the same
        # normalized deltas, so everything below stays chat-completions only.
        if self.provider.api == "responses":
            from .responses_api import stream_responses

            async for delta in stream_responses(
                model_config=self.model_config,
                provider=self.provider,
                api_key=self.api_key,
                messages=messages,
                system_prompt=system_prompt,
                tool_schemas=tools,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                chain=chain,
                prompt_cache_key=(self._current_session.session_id if getattr(self, "_current_session", None) else None),
                max_retry_delay=self.max_retry_delay,
            ):
                yield delta
            return

        payload: dict[str, Any] = {
            "model": self.model_config.id,
            "messages": (
                ([{"role": "system", "content": system_prompt}] if system_prompt else [])
                + wire_messages(messages, strict=self.provider.strict_payload)
            ),
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens if max_tokens is not None else min(8192, self.model_config.max_output),
        }

        if temperature is not None:
            payload["temperature"] = temperature

        if response_format:
            payload["response_format"] = response_format

        if tools and self.model_config.supports_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        routing = provider_routing(self.model_config) if self.provider.supports_provider_routing else None
        if routing:
            payload["provider"] = routing

        # Reasoning controls (DeepSeek V4 and other reasoning-capable providers).
        if self.provider.supports_provider_routing:
            # OpenRouter normalizes reasoning across providers via a unified
            # `reasoning` object; provider-native fields like `thinking` /
            # `reasoning_effort` are dropped for models that don't list them
            # in supported_parameters. Map onto the unified shape.
            reasoning_payload: dict[str, Any] = {}
            if thinking == "enabled":
                reasoning_payload["enabled"] = True
            elif thinking == "disabled":
                reasoning_payload["enabled"] = False
            if reasoning_effort and thinking != "disabled":
                # OpenRouter accepts effort low|medium|high; map our "max" down.
                reasoning_payload["effort"] = (
                    "high" if reasoning_effort == "max" else reasoning_effort
                )
                reasoning_payload.setdefault("enabled", True)
            if reasoning_payload:
                payload["reasoning"] = reasoning_payload
        else:
            # Direct provider endpoints: send native fields. OpenAI-compatible
            # endpoints that don't recognize them ignore unknown fields.
            if thinking in ("enabled", "disabled"):
                payload["thinking"] = {"type": thinking}
            if reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort

        headers = {"Authorization": f"Bearer {self.api_key}"}
        headers.update(self.provider.extra_headers)

        # Include api_key in body for endpoints that can't read headers (e.g. Modal)
        if self.api_key and not self.provider.strict_payload:
            payload["api_key"] = self.api_key

        for attempt in range(MAX_RETRIES + 1):
            try:
                timeout = httpx.Timeout(timeout=self.model_config.stream_timeout, connect=30.0)
                async with httpx.AsyncClient(timeout=timeout) as client:
                    async with client.stream(
                        "POST",
                        self.provider.base_url,
                        json=payload,
                        headers=headers,
                    ) as response:
                        if response.status_code in RETRYABLE_CODES and attempt < MAX_RETRIES:
                            delay = min(self.max_retry_delay, RETRY_DELAY * (2**attempt))
                            await asyncio.sleep(delay)
                            continue

                        if response.status_code != 200:
                            body = (await response.aread()).decode(errors="replace")
                            yield {
                                "type": "error",
                                "message": f"API {response.status_code}: {body[:500]}",
                            }
                            return

                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue

                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break

                            try:
                                chunk = json.loads(raw)
                            except json.JSONDecodeError:
                                continue

                            if chunk.get("error"):
                                message = chunk["error"].get("message", "Unknown API error")
                                yield {"type": "error", "message": message}
                                return

                            choice = (chunk.get("choices") or [{}])[0]
                            delta = choice.get("delta", {})

                            # Reasoning/thinking stream (DeepSeek and other
                            # reasoning models emit this alongside `content`).
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            if reasoning:
                                yield {"type": "thinking", "text": reasoning}

                            if delta.get("content"):
                                yield {"type": "text", "text": delta["content"]}

                            if delta.get("tool_calls"):
                                for tool_call in delta["tool_calls"]:
                                    merged = {**tool_call, "type": "tool_call_delta"}
                                    yield merged

                            if chunk.get("usage"):
                                # OpenRouter names the provider that served the request.
                                served = {"provider": chunk["provider"]} if chunk.get("provider") else {}
                                yield {"type": "usage", "usage": chunk["usage"], **served}

                    return

            except httpx.TimeoutException:
                if attempt < MAX_RETRIES:
                    delay = min(self.max_retry_delay, RETRY_DELAY * (2**attempt))
                    await asyncio.sleep(delay)
                    continue

                yield {"type": "error", "message": "Request timed out after retries"}
                return

            except httpx.HTTPError as exc:
                if attempt < MAX_RETRIES:
                    delay = min(self.max_retry_delay, RETRY_DELAY * (2**attempt))
                    await asyncio.sleep(delay)
                    continue

                yield {"type": "error", "message": f"HTTP error: {exc}"}
                return


# Deprecated alias — use ALoop instead
AgentLoopBackend = ALoop
