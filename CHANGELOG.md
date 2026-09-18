# Changelog

All notable changes to aloop are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.13.0] - 2026-09-17

- Responses sessions retain provider output items, including encrypted reasoning, across turns and process restarts. Stable session cache keys and content fingerprints preserve valid prefixes and invalidate edited history.
- Large tool results are saved before bounding their model-visible preview; previews include the tail. Shell output is streamed to bounded local artifacts, and file reads provide bounded windows with continuation offsets.
- Optional `CompactionSettings.max_context_tokens` limits accumulated context below the model's capacity. Defaults remain provider independent.

## [0.12.0] - 2026-09-16

### Added
- **Built-in `cerebras` provider** (`CEREBRAS_API_KEY`, OpenAI-compatible chat completions): `qwen-3.8-27b` and `gpt-oss-120b` at ~1850 tok/s, which puts a tool round in the tens of milliseconds rather than seconds. Note that OpenRouter's Cerebras endpoint carries gpt-oss alone — the qwen is reachable only first-party.
- **`ProviderConfig.strict_payload`** (default `False`, also readable from `~/.aloop/providers.json`): marks an endpoint that answers an unknown request property with a 400 instead of ignoring it. Set on the built-in `cerebras`.

### Fixed
- **`turn_id` was going out on the wire.** The payload builder stripped `_synthetic` from each message and nothing else, so aloop's own session bookkeeping rode along in every request. Every provider we had used ignores it; Cerebras rejects it, which kills an agent loop on its *second* turn — the first assistant message is the one that carries a `turn_id`. New `wire_messages()` is now the single place messages become a request body, on both the streaming and the summarize path (compaction was building its own payload from raw session messages and would have 400'd separately).

### Changed
- The two payload accommodations that exist for one provider each are now off for `strict_payload` endpoints: the body `api_key` (for Modal-style endpoints that can't read the auth header — it was being sent to *every* chat-completions provider, credentials included) and the `reasoning_content` round-trip (DeepSeek requires it back; Cerebras 400s on it). Non-strict providers are unaffected.

### Tests
- 7 new (`test_strict_payload.py`): `wire_messages` strip/keep behavior and that it doesn't mutate the caller's history, the streaming payload under both a strict and a normal provider, the summarize payload, and `strict_payload` round-tripping through a user providers.json.

## [0.11.0] - 2026-07-28

### Added
- **Prompt-cache read counting on the chat-completions path**: `cached_tokens` was previously read only on the xAI Responses path, so on every OpenAI-compatible provider — the default, OpenRouter included — prompt caching was unobservable. This matters most for providers that cache **automatically** (DeepSeek, Gemini 2.5+, Grok): there is nothing in the request to infer it from, so with no usage field read there was no way to distinguish a cached prefix from one re-billed in full. New `_cached_tokens_from_usage()` reads both conventions — flat `cached_tokens` (what `responses_api._normalize_usage` emits) and `prompt_tokens_details.cached_tokens` (OpenAI-compatible). Absent renders `0`; this is a read counter, not a measurement flag.
- **`RunResult.cached_tokens`** and **`ALoop.usage["cached_tokens"]`**: the cached portion of `input_tokens`. Cache reads bill at ~0.1x input on every provider that reports them, so this is the difference between an input-token count and an input-token *bill*. Also carried on `LOOP_END` (both exit paths) and on subagent `AgentResult.usage`.

### Fixed
- **Fork-path `cached_tokens` rollup**: `InProcessExecutor` snapshots the parent's token counters across a fork spawn and adds the child's delta back on restore. The new counter has to participate in that rollup — `cached_tokens` is a *subset* of `input_tokens`, so leaving it at the child's value while `input_tokens` rolls up would make any `cached/input` hit-rate read artificially **low**, a lie in the exact metric the counter exists to report.

### Notes
- Cached tokens are deliberately **not** discounted in the estimated `cost_usd`. The multiplier is provider-specific (~0.1x anthropic/deepseek, ~0.25x openai/gemini/grok) and guessing wrong makes the estimate lie in the other direction. Providers that report `cost_usd_exact` (xAI) already bypass the estimate entirely.

### Tests
- 5 new: both naming conventions through `complete()`, absent-renders-zero, agent-loop propagation through `LOOP_END`, and the fork rollup (extends the existing `test_fork_spawn_restores_real_aloop_state` assertions).

## [0.10.0] - 2026-07-08

### Added
- **Native xAI Responses API provider (`xai`)**: first-class support for xAI's preferred `/v1/responses` surface (their OpenAI-compat chat endpoint is the legacy layer). New `responses_api.py` transport normalizes the native wire format onto the existing agent-loop delta contract, so sessions, tools, compaction, and events all work unchanged. Built-in `xai` provider (auth via `XAI_API_KEY`, model IDs like `grok-4.5`).
- **`ProviderConfig.api` field** (`"chat_completions"` default | `"responses"`): selects the wire format per provider. User providers in `~/.aloop/providers.json` can set `"api": "responses"`.
- **Server-side tool-round chaining via `previous_response_id`**: within one `stream()` call, each tool round sends only the new `function_call_output` items and chains the rest server-side — the model keeps its (encrypted) reasoning context between rounds, and chained input bills at xAI's cached rate. A structural fingerprint guard falls back to a full history rebuild on compaction or session edits; `previous_response_not_found` (server eviction) recovers the same way. Requires `store: true`; set `ALOOP_XAI_STORE=0` to disable storage and chaining (full re-send per round, nothing retained at rest).
- **Exact provider-billed cost**: xAI usage carries `cost_in_usd_ticks` (1 tick = 1e-10 USD, includes the cached-input discount). Surfaced as `cost_usd_exact` in usage deltas and preferred over registry-price estimates in `cost_usd` / `LOOP_END` / `complete()`.
- **Structured outputs on the responses path**: chat-style `response_format` maps onto the Responses `text.format` field (`/v1/responses` rejects `response_format` outright); the `json_schema` envelope is flattened per xAI's contract.
- **Multimodal input conversion**: OpenAI chat `text` / `image_url` content blocks convert to Responses `input_text` / `input_image` blocks.

### Fixed
- **Nested reasoning effort on `/v1/responses`**: xAI silently ignores the top-level `reasoning_effort` field on the Responses endpoint (verified by live probe — reasoning-token burn stays at the default). The responses path sends the honored nested `reasoning: {"effort": ...}` object (`"max"` maps to `"high"`).
- **Compaction summarization on responses providers**: `_summarize` previously POSTed a chat-completions payload to the provider base URL, which a Responses endpoint rejects; it now speaks the native format there (non-streaming, `store: false`).

### Changed
- `_stream_completion` accepts a `chain` kwarg (per-`stream()`-call `previous_response_id` state; `None` — e.g. from `complete()` — disables chaining). Backward compatible; test doubles that patch `_stream_completion` need the extra kwarg in their signature.

### Tests
- 23 new tests: converters (history → input items, flat tools, `text.format` mapping, bookkeeping-key hygiene), SSE parsing (text/reasoning deltas, tool calls and usage from `response.completed`, exact cost), chain bookkeeping (increment-only payloads, compaction invalidation, `previous_response_not_found` fallback, `ALOOP_XAI_STORE=0`), and ALoop wiring (provider routing, exact-cost preference). Wire shapes mirror live probes against `api.x.ai`.

## [0.9.1] - 2026-06-17

*(Backfilled — this release shipped without a changelog entry.)*

### Fixed
- **OpenRouter reasoning controls**: `thinking` / `reasoning_effort` now map onto OpenRouter's unified `reasoning` object (`{"enabled": ..., "effort": ...}`) instead of the provider-native top-level fields, which OpenRouter drops for models that don't list them in `supported_parameters`. Direct providers still receive the native fields.
- **Empty tool-call arguments round-trip as `"{}"`** rather than `""` — some providers (Alibaba/qwen) 400 on an empty-string arguments field, and a persisted `""` poisoned every subsequent request in the session.

## [0.9.0] - 2026-05-29

### Added
- **Multimodal prompts on `stream()`**: `prompt` now accepts a list of OpenAI content blocks (e.g. `[{"type": "text", ...}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]`) in addition to a plain string. The blocks become the user message content verbatim and flow through to vision-capable providers; context-token estimation already handles list content (image blocks count as zero text). Backward compatible — string prompts are unchanged.
- **`max_tokens` override on `stream()`**: new optional kwarg to set the per-request output cap, threaded through to the request payload. Defaults (unchanged) to `min(8192, model.max_output)` when not supplied — pass a larger value for long outputs.

### Changed
- `ALoop.stream()` signature: `prompt: str | list[dict]` and a new `max_tokens: int | None` keyword. Both additive and backward compatible.

## [0.8.0] - 2026-05-02

### Added
- **DeepSeek provider (`deepseek`)**: built-in tested provider for DeepSeek's direct API at `https://api.deepseek.com/v1/chat/completions`. Auth via `DEEPSEEK_API_KEY`. Supports v4 model IDs (`deepseek-v4-pro`, `deepseek-v4-flash`), 1M context, tool calling, and thinking mode. Use it via `--provider deepseek` or set as default in config.
- **Reasoning / thinking mode controls**: first-class support for thinking-capable models. New `thinking` (`enabled` / `disabled`) and `reasoning_effort` (`high` / `max`) parameters work everywhere:
  - **`ALoop` constructor**: `ALoop(thinking="enabled", reasoning_effort="max", ...)` for instance-wide defaults.
  - **`stream()` / `run()` / `complete()`**: per-call kwargs that override the constructor default.
  - **Mode config**: `.aloop/config.json` modes can declare `thinking` and `reasoning_effort` fields. Per-call kwargs win, then mode, then constructor default.
  - **CLI flags**: `--thinking enabled|disabled` and `--reasoning-effort high|max` on `aloop run` and `aloop complete`.
  - Sent top-level on the request payload (`{"thinking": {"type": "enabled"}, "reasoning_effort": "max"}`); ignored by providers that don't recognize the fields.
- **Thinking event stream**: when a provider emits `reasoning_content` (DeepSeek) or `reasoning` (OpenRouter) deltas, aloop now wraps them in `THINKING_START` → `THINKING_DELTA`(s) → `THINKING_END` events on the `stream()` iterator. ACP clients (Zed, Stepwise) already render these as agent thought chunks. The CLI text formatter shows thinking dimmed inside a labeled box; the stream-json formatter emits `thinking_start` / `thinking_delta` / `thinking_end` events.
- **Reasoning round-trip**: assistant messages now persist `reasoning_content` (when present) into the conversation history. Required by DeepSeek's contract — when thinking is enabled, prior reasoning must be echoed back on subsequent turns. Other OpenAI-compatible providers ignore the field.
- **CLI printer hooks**: `on_thinking_start`, `on_thinking_delta`, `on_thinking_end` on `StreamPrinter`, `JsonStreamPrinter`, and `SilentPrinter`.

### Changed
- `_stream_completion` now accepts `thinking` and `reasoning_effort` keyword arguments. Backward compatible — existing callers unaffected.

### Tests
- 12 new tests covering the thinking-mode surface (event emission, kwarg propagation, mode plumbing, payload shape, reasoning_content delta parsing, multi-turn round-trip).
- DeepSeek added to multi-provider passthrough parametrize.

## [0.7.2] - 2026-04-15

### Added
- **`default_model` config key**: `~/.aloop/config.json` (or project-level `.aloop/config.json`) now supports a `default_model` key that's consulted during CLI model resolution. Precedence is `--model` > `--mode`'s model > `ALOOP_MODEL` env var > `default_model` from merged config > error. Applies to both `aloop run` (via `_resolve_model`) and `aloop complete`. Lets you set a frequently-used model once and drop the `--model` flag from everyday invocations.

### Changed
- **`aloop config show`**: the displayed `model:` field now reflects the runtime resolution precedence (env var > config default) rather than the previous config-first ordering, so what you see matches what you get.

## [0.7.1] - 2026-04-15

### Added
- **`aloop complete` CLI subcommand** for one-shot inference from the shell. Mirrors `ALoop.complete()` with flags for model, provider, mode-based routing, system prompt, temperature, max_tokens, JSON mode, and output format. Reads prompt from positional arg or stdin; combines both when a leading instruction is paired with piped stdin. Default output is plain text (pipe-friendly); `-o json` emits a one-line blob with `text`, `input_tokens`, `output_tokens`, `cost_usd`, and `model`. For `--mode`, only the mode's `model` and (optional) `system_prompt` are consulted — tools, max_iterations, permissions, and compaction are ignored since the completion path doesn't use them.

## [0.7.0] - 2026-04-15

### Added
- **`ALoop.complete()`:** one-shot completion method for prompt → text without the agent loop. No tools, no session, no hooks, no compaction. Uses the same provider/model/api_key configuration as `stream()` and `run()`. Returns a `RunResult` with text, token counts, and cost.
- **`_stream_completion` overrides:** optional keyword-only `temperature` and `max_tokens` parameters. Used internally by `complete()` — existing callers unaffected.

## [0.6.0] - 2026-04-06

### Added
- **Subagent support:** spawn child agents via the new built-in `agent` tool. Two paths — fork (inherit parent context via session forking + a fork-boilerplate directive) and fresh (clean session with scoped mode config). Recursive forking is allowed; fork children inherit the parent's mode label so they can spawn further.
- **`agent` built-in tool:** model-facing delegation primitive. Auto-injected into modes that opt in via `spawnable_modes` or `can_fork`. The description is computed per-call from the mode's spawnable list. Returns the child's final assistant text plus a structured lineage footer.
- **`AgentExecutor` protocol:** abstraction boundary between the agent tool and the spawn mechanism. `InProcessExecutor` is the default and only v0.6.0 implementation. A future subprocess executor can be slotted in without touching the agent tool.
- **`AgentResult` dataclass:** structured result from spawned children — `text`, `session_id`, `spawn_kind`, `mode`, `parent_session_id`, `parent_turn_id`, `usage`.
- **`extract_partial_result()`:** walks child message history backwards to find the last assistant text block. Used as fallback when a child exits without LOOP_END (e.g. hit max_iterations).
- **Mode config fields:**
  - `subagent_eligible: bool` — must be true for a mode to appear in another mode's `spawnable_modes` list.
  - `spawnable_modes: list[str]` — per-mode allowlist of modes that can be spawned via the agent tool's fresh path.
  - `can_fork: bool` — controls whether the fork path (mode omitted) is available.
- **`spawn_metadata` on sessions:** child sessions persist `kind`, `parent_session_id`, `parent_turn_id`, `spawning_mode`, `child_mode`, `timestamp` for lineage tracking. Visible in `aloop sessions info <id>`.
- **`validate_subagent_config()`:** validation function called by `aloop config validate` to catch invalid `spawnable_modes` references and missing `subagent_eligible` flags.
- **`turn_id` and `session_id` injected into `_context`:** tools that declare a `_context` parameter now receive the current `turn_id` and `session_id` automatically. The agent tool relies on this to fork at the right point.
- **Parent session save before tool loop:** when an assistant turn produces tool calls, the parent's session is now persisted before tools run. Ensures fork-during-tool-call sees the latest turn on disk.
- ~110 new tests (570 total).

### Changed
- `aloop sessions info <id>` now displays spawn metadata when present.
- `__version__` bumped to 0.6.0 (note: 0.5.0 was inadvertently shipped as 0.4.0 in `__init__.py`; this release corrects that).
- `ALoop.__init__` accepts an optional `executor: AgentExecutor` parameter.

### Fixed
- **CLI `--mode` now respects mode's tool list.** The `aloop run` subcommand was always passing `tools=ANALYSIS_TOOLS` explicitly to `stream()`, which the agent loop treats as a full override of any mode-defined tool list. Result: `aloop run --mode foo` silently ignored `foo`'s `tools: [...]` config and gave the model the default CODING_TOOLS set, breaking the structural escalation prevention model for subagents. Bug existed since v0.4.0 (when mode-tools support landed) but only became visible after v0.6.0 added the auto-injected `agent` tool and structural permission enforcement. Fix: when `--mode` is set without an explicit `--tools`, leave `tools=` unset so the mode's tool list takes effect inside `stream()`. Explicit `--tools` still wins as an override.

## [0.5.0] - 2026-04-06

### Added
- **Session forking:** branch a conversation at any turn via parent pointers with recursive chain walk. Fork creates a lightweight child session referencing the parent — no message duplication on disk. Multiple forks from the same parent share the parent's messages.
- **Turn ID persistence:** every message now carries a `turn_id` field (12-char hex). All messages within a turn share the same ID. Persisted in both `context.json` and `log.jsonl`. Turn IDs are the addressing unit for forking.
- **`stream()` fork kwargs:** `fork_from` (parent session_id), `fork_at` (turn_id, defaults to last turn), `replace_turn` (edit+rerun — truncate and replace a turn in-place).
- **`AgentSession.fork()`:** classmethod to create a forked child session. Validates parent exists and turn_id is valid.
- **`AgentSession.resolve_messages()`:** walks the parent chain recursively, returning the full message history. Auto-materializes at depth 10.
- **`AgentSession.materialize()`:** flattens the fork chain into a standalone session, severing parent dependency.
- **`AgentSession.children()`:** scans session directory for sessions forked from this one.
- **`AgentSession.fork_depth()`:** counts the depth of the fork chain.
- **`gc_sessions()`:** garbage-collects expired sessions. Materializes children before deleting parents. Walks oldest-first.
- **Compaction fork safety:** children are materialized before parent compaction, preventing broken references.
- **ACP `fork_session`:** uses real fork machinery instead of creating blank sessions. Accepts `fork_turn_id` kwarg, defaults to forking at last turn.
- **`aloop sessions` CLI subcommand:** `list`, `info <id>`, `gc [--max-age]`, `materialize <id>`.
- **[Sessions & Forking docs](docs/SESSIONS.md):** full reference for turn IDs, forking, materialization, GC, and design rationale.
- 58 new tests (447 total).

### Changed
- `list_sessions()` now returns `fork_from` and `fork_turn_id` in each session dict.
- Updated ARCHITECTURE.md, ACP.md, CLI.md, EMBEDDING.md, COMPACTION.md, README.md with forking references.

## [0.4.0] - 2026-04-03

### Added
- **Read-only exploration tools:** `grep` (wraps ripgrep), `find` (wraps fd, Python glob fallback), `ls` (pure Python readdir). Safe codebase exploration without shell access. Modeled on Pi's `readOnlyTools`.
- **Tool sets:** `CODING_TOOLS` (default — read, write, edit, bash, skill), `READONLY_TOOLS` (read, grep, find, ls, skill), `ALL_TOOLS` (everything). `ANALYSIS_TOOLS` kept as backward-compat alias for `CODING_TOOLS`.
- **Declarative permissions:** `permissions` config key in `.aloop/config.json` with path deny globs, project containment (`allow_outside_project`), additional dirs, write path restrictions. No config = no restrictions (yolo default).
- **Per-mode permissions:** modes can define `permissions` alongside `tools` for scoped restrictions.
- **`PermissionDenied`:** subclass of `ToolRejected` for permission check failures. Agents can distinguish "not allowed" from other hook rejections.
- **`"tools": ["*"]`** wildcard in mode config — selects all available tools including grep/find/ls.
- **Hardcoded safety net:** non-overridable write denies (`.git/**`, `.aloop/config.json`) and bash denies (`rm -rf /`, fork bombs, `mkfs`, `dd if=`). Always active.
- **Built-in permission hook** at priority 0 — runs before all user hooks. Enforces tool set, path restrictions, and hardcoded denies.
- **[Permissions docs](docs/PERMISSIONS.md):** full reference for security model, tool sets, config format, and design philosophy.
- 47 new tests (389 total).

### Changed
- Mode tool resolution now draws from `ALL_TOOLS` pool (was `ANALYSIS_TOOLS`), so modes can select grep/find/ls.
- Updated CONFIG.md, HOOKS.md, ARCHITECTURE.md, EMBEDDING.md, README.md with permissions references.

## [0.3.0] - 2026-04-03

### Breaking
- Renamed `AgentLoopBackend` to `ALoop` (`AgentLoopBackend` kept as deprecated alias with warning)
- Renamed `InferenceResult` to `RunResult` (`InferenceResult` kept as deprecated alias)
- `stream()` uses explicit `session_id` kwarg instead of `session_key` (`session_key` still accepted for backward compat)
- `stream()` uses explicit `context: dict` kwarg instead of `**kwargs` for hook context (`**kwargs` still accepted for backward compat)
- CLI restructured as subcommands (`aloop run`, `aloop serve`, `aloop config show`, etc.) — bare prompts still work via implicit `run` injection

### Added
- **Core API redesign:** `ALoop` class with `stream()` returning `AsyncIterator[InferenceEvent]` and `run()` returning `RunResult`
- **`LoopConfig` dataclass:** consolidates `max_iterations`, `max_session_age`, `max_session_messages`, and `compaction` settings
- **Full event protocol:** `LOOP_START`, `TURN_START`, `TEXT_DELTA`, `THINKING_DELTA`, `TOOL_START`, `TOOL_DELTA`, `TOOL_END`, `TURN_END`, `COMPACTION`, `LOOP_END`, `ERROR` — each event carries `timestamp`, `session_id`, `turn_id`, `tool_call_id`
- **`RunResult` enriched:** includes `input_tokens`, `output_tokens`, `cost_usd`, `model`, `turns`
- **Named modes:** define mode configs in `.aloop/config.json` with per-mode model, tools, system prompt, compaction, and iteration limits. `--mode` flag on CLI, `mode=` kwarg on `stream()`, `set_session_mode` in ACP. `ModeConflictError` on session mode conflicts.
- **10 hooks:** `on_loop_start`, `on_loop_end`, `on_turn_start`, `on_turn_end`, `before_tool`, `after_tool`, `on_pre_compaction`, `on_post_compaction`, `gather_context`, `register_tools`. Hook base class with optional method overrides. Priority ordering.
- **`ToolRejected` exception:** purpose-built exception for `before_tool` hooks to cancel tool calls with a reason string passed to the model
- **`@tool` decorator:** produces `ToolDef` from type hints using `Annotated[type, ToolParam(...)]`. Sync functions auto-wrapped to async. `ToolDef.timeout` for per-tool timeout override.
- **`ToolParam` dataclass:** metadata for tool parameters used with Annotated type hints
- **Unified instruction discovery:** `ALOOP.md` > `AGENTS.md` > `.agents/AGENTS.md` > `CLAUDE.md` > `.claude/CLAUDE.md` (first match wins, same chain for template and section mode)
- **Skills discovery (merged):** `.aloop/skills/` ∪ `.agents/skills/` ∪ `.claude/skills/` ∪ `~/.aloop/skills/` (project overrides global on name collision)
- **Global + project layering:** config deep-merged, hooks both run (global first), skills union by name, disable mechanism via `disabled_hooks` and `disabled_skills`
- **JSONC config:** all config files support `//` and `#` line comments. `strip_json_comments()` utility in `aloop.utils`.
- **CLI subcommands:** `run`, `serve`, `config show`, `config validate`, `providers list`, `providers validate`, `update`, `register-acpx`, `init`, `version`, `system-prompt`
- **`aloop init`:** scaffolds `.aloop/` directory with JSONC config, hooks template, and skills directory
- **`aloop config validate`:** validates all config files for JSONC parsing errors
- **`aloop config show`:** displays resolved config including instruction file, hooks, skills, provider, model
- **System prompt architecture:** section-based with 6 overridable sections, template mode with `{{tools}}`, `{{skills}}`, `{{agents_md}}` variables
- **ACP modes:** `set_session_mode` for per-session mode switching in ACP protocol

### Changed
- `InferenceEvent` now carries `timestamp`, `session_id`, `turn_id`, and `tool_call_id` fields
- System prompt sections joined with `---` dividers in section mode
- Tool merge order: mode base tools → hook tools → `extra_tools=` extends → `tools=` replaces
- Compaction hooks (`on_pre_compaction`, `on_post_compaction`) bracket the compaction operation
- `aloop serve` replaces the old `--acp` flag

## [0.2.0] - 2026-04-03

### Added
- Multi-provider support with tested registry: OpenRouter, OpenAI, Anthropic, Google (Gemini), Groq
- Community providers: Together AI, Ollama (local)
- `--provider` CLI flag to select API provider
- `aloop list-providers` to see available providers with status
- `aloop validate-provider` to test a provider's full API compatibility (streaming, tool calling, multi-turn)
- Custom providers via `~/.aloop/providers.json`
- Default provider configurable in `~/.aloop/config.json`
- Provider-aware credential management (per-provider env vars, shared credentials file)
- `aloop register-acpx` to register with acpx for ACP integration
- `aloop update` for self-updating from GitHub
- `-p` one-shot mode, `-c` continue last session, `--resume` by session ID
- `-s` named sessions for memorable IDs
- `--output-format json|stream-json` for scripting and automation
- `set_session_model` ACP support for per-session model switching via `acpx --model`
- Interactive API key setup on first run
- readline support in REPL (ctrl-a/e/w, history)
- CHANGELOG.md and release skill (`.agents/skills/release/`)
- `.agents/AGENTS.md` with CLAUDE.md symlinks for agent compatibility

### Changed
- Sessions auto-created on every invocation (no `--session` flag required)
- No built-in model registry — any model ID works directly with any provider
- No file access restrictions by default (projects add controls via hooks)
- No bash timeout cap (was 300s)
- All state under `~/.aloop/` (sessions, credentials, config)
- Removed `task_type` machinery (use constructor args and hooks instead)
- `load_session` ACP method always succeeds (creates fresh if not on disk)

## [0.1.0] - 2026-04-03

Initial release. Core agent loop, built-in tools, skill system, hook system, system prompt builder, persistent sessions with compaction, ACP server.
