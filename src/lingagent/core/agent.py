"""Pure declarative ReAct AgentLoop and default in-memory transcript store."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import inspect
import threading
import time
from typing import Any

from lingagent.core.protocols import (
    ContextStrategy,
    Provider,
    ToolContext,
    ToolDispatcher,
    TraceSink,
    TranscriptStore,
)
from lingagent.core.types import (
    AgentEvent,
    AgentRunResult,
    CancelledError,
    CompactionResult,
    ContextOverflowError,
    InvalidTranscriptError,
    LLMResponse,
    Message,
    Profile,
    ProviderError,
    ProviderRequestError,
    RateLimitError,
    RunStatus,
    StreamDelta,
    ToolCall,
    ToolResult,
    Usage,
    require_finite_float,
    require_int,
)


def _accumulate_usage(target: Usage, delta: Usage) -> None:
    """Add token counts from delta into target."""
    target.prompt_tokens += delta.prompt_tokens
    target.completion_tokens += delta.completion_tokens
    target.total_tokens += delta.total_tokens
    target.cached_tokens += delta.cached_tokens


def _clone_usage(usage: Usage) -> Usage:
    """Return an isolated shallow copy of Usage."""
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cached_tokens=usage.cached_tokens,
    )


def _serialize_usage(usage: Usage) -> dict[str, Any]:
    """Serialize Usage into a JSON-friendly dictionary for trace and event metadata."""
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.cached_tokens,
    }


def _format_tokens(count: int) -> str:
    """Format a token count compactly for status lines."""
    return f"{count / 1000:.1f}k" if count >= 1_000 else str(count)


class _StreamAttemptGate:
    """Per-attempt gate enforcing acceptingUpdates and emitted-delta retry lockout."""

    def __init__(self, emit: Callable[[StreamDelta], None]) -> None:
        self._emit = emit
        self.accepting = True
        self.emitted_delta = False

    def __call__(self, delta: StreamDelta) -> None:
        if not self.accepting or not delta.has_payload():
            return
        self.emitted_delta = True
        self._emit(delta)

    def close(self) -> None:
        self.accepting = False


def _supports_on_delta(provider: Provider) -> bool:
    """Check whether provider.chat accepts the optional on_delta keyword argument."""
    try:
        sig = inspect.signature(provider.chat)
    except (ValueError, TypeError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "on_delta" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class InMemoryTranscriptStore:
    """Default in-memory TranscriptStore used when no disk store is injected."""

    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []
        self._last_good: list[dict[str, Any]] | None = None

    def load(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._items)

    def repair_orphans(self) -> int:
        """Insert synthetic interrupted results for assistant tool_calls lacking tool responses."""
        repaired = 0
        i = 0
        while i < len(self._items):
            item = self._items[i]
            if not isinstance(item, dict):
                i += 1
                continue
            tool_calls = item.get("tool_calls")
            if (
                item.get("role") != "assistant"
                or not isinstance(tool_calls, list)
                or not tool_calls
            ):
                i += 1
                continue

            j = i + 1
            existing_ids: set[str] = set()
            while (
                j < len(self._items)
                and isinstance(self._items[j], dict)
                and self._items[j].get("role") == "tool"
            ):
                tc_id = self._items[j].get("tool_call_id")
                if isinstance(tc_id, str):
                    existing_ids.add(tc_id)
                j += 1

            missing: list[dict[str, Any]] = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id")
                if isinstance(tc_id, str) and tc_id and tc_id not in existing_ids:
                    missing.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": "[Interrupted before tool finished]",
                        }
                    )

            if missing:
                self._items[j:j] = missing
                repaired += len(missing)
            i = j + len(missing)
        return repaired

    def sync_external_edits(self) -> bool:
        return False

    def append(self, items: list[dict[str, Any]]) -> None:
        self._items.extend(copy.deepcopy(items))

    def commit_good(self) -> None:
        self._last_good = copy.deepcopy(self._items)

    def rollback_to_last_good(self) -> bool:
        if self._last_good is None:
            return False
        self._items = copy.deepcopy(self._last_good)
        return True

    def apply_replacement(self, new_items: list[dict[str, Any]]) -> None:
        self._items = copy.deepcopy(new_items)


class AgentLoop:
    """Profile-driven ReAct loop communicating exclusively via core Protocols."""

    def __init__(
        self,
        *,
        provider: Provider,
        tools: ToolDispatcher,
        tool_ctx: ToolContext,
        profile: Profile,
        system_prompt: str,
        store: TranscriptStore | None = None,
        strategy: ContextStrategy | None = None,
        trace: TraceSink | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        context_window: int | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 1.0,
        retry_max_delay_s: float = 60.0,
    ) -> None:
        max_retries = require_int(max_retries, "max_retries", min_value=0)
        base_delay = require_finite_float(retry_base_delay_s, "retry_base_delay_s", min_value=0.0)
        max_delay = require_finite_float(
            retry_max_delay_s, "retry_max_delay_s", min_value=base_delay
        )
        if context_window is not None:
            context_window = require_int(context_window, "context_window", min_value=1)

        self._provider = provider
        self._tools = tools
        self._tool_ctx = tool_ctx
        self._profile = profile
        self._system_prompt = system_prompt
        self._store: TranscriptStore = store if store is not None else InMemoryTranscriptStore()
        self._strategy = strategy
        self._trace = trace
        self._on_event = on_event
        self._context_window = context_window
        self._max_retries = max_retries
        self._retry_base_delay_s = base_delay
        self._retry_max_delay_s = max_delay

        # Fail fast on unknown tool names and keep wire tool specs stable for prompt caching.
        self._tool_specs: list[dict[str, Any]] = tools.specs(profile.enabled_tools)
        self._provider_supports_on_delta = _supports_on_delta(provider)
        self._total_usage = Usage()
        self._last_prompt_tokens = 0

    @property
    def total_usage(self) -> Usage:
        """Cumulative token usage across all runs on this AgentLoop."""
        return _clone_usage(self._total_usage)

    @property
    def last_prompt_tokens(self) -> int:
        """Most recent known prompt token count (or compacted token estimate)."""
        return self._last_prompt_tokens

    @property
    def store(self) -> TranscriptStore:
        """The TranscriptStore backing this AgentLoop."""
        return self._store

    def _emit(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
        *,
        turn: int | None = None,
    ) -> None:
        event = AgentEvent(type=event_type, data=data if data is not None else {}, turn=turn)
        if self._trace is not None:
            self._trace.on_event(event)
        if self._on_event is not None:
            self._on_event(event)

    def _emit_stream_delta(self, delta: StreamDelta, *, turn: int) -> None:
        """Forward a live streaming delta solely to on_event (never into TraceSink)."""
        if self._on_event is None:
            return
        self._on_event(AgentEvent(type="llm_delta", data=delta.to_dict(), turn=turn))

    def _build_status_line(self, turn: int, elapsed_s: float) -> str:
        parts = [f"turn={turn}/{self._profile.max_turns}"]
        if self._last_prompt_tokens > 0:
            if self._context_window is not None:
                parts.append(
                    f"tokens={_format_tokens(self._last_prompt_tokens)}/"
                    f"{_format_tokens(self._context_window)}"
                )
            else:
                parts.append(f"tokens={_format_tokens(self._last_prompt_tokens)}")
        usage = self._total_usage
        if usage.prompt_tokens > 0 or usage.completion_tokens > 0 or usage.cached_tokens > 0:
            parts.append(
                f"cum={_format_tokens(usage.prompt_tokens)} in/"
                f"{_format_tokens(usage.completion_tokens)} out/"
                f"{_format_tokens(usage.cached_tokens)} cached"
            )
        parts.append(f"elapsed={elapsed_s:.1f}s")
        return f"[status: {' | '.join(parts)}]"

    def _attach_status_line(
        self, messages: list[Message], turn: int, elapsed_s: float
    ) -> list[Message]:
        """Return a wire message view with a transient status line on the last user/tool msg."""
        if not self._profile.enable_status_line:
            return messages
        view = list(messages)
        line = self._build_status_line(turn, elapsed_s)
        for idx in range(len(view) - 1, -1, -1):
            orig = view[idx]
            if orig.role in ("user", "tool"):
                new_content = f"{orig.content}\n{line}" if orig.content else line
                view[idx] = Message(
                    role=orig.role,
                    content=new_content,
                    tool_calls=orig.tool_calls,
                    tool_call_id=orig.tool_call_id,
                    raw_extra=dict(orig.raw_extra),
                )
                break
        return view

    def _run_compaction(
        self,
        *,
        force: bool,
        focus: str | None,
        run_usage: Usage | None,
        turn: int | None,
    ) -> CompactionResult | None:
        if self._strategy is None:
            return None
        before = self._store.load()
        result = self._strategy.maybe_compact(
            before,
            context_tokens=self._last_prompt_tokens,
            context_window=self._context_window,
            provider=self._provider,
            force=force,
            focus=focus,
        )
        if result is None:
            return None
        usage_meta = _serialize_usage(result.usage) if result.usage is not None else None
        if result.usage is not None:
            # Account LLM spend even if concurrent hot edits supersede the compacted rewrite.
            _accumulate_usage(self._total_usage, result.usage)
            if run_usage is not None:
                _accumulate_usage(run_usage, result.usage)
        if not force and self._sync_external_edits():
            # Concurrent hot edits take precedence over automatic compaction.
            if usage_meta is not None:
                self._emit(
                    "compaction_superseded",
                    {"kind": result.kind, "usage": usage_meta},
                    turn=turn,
                )
            return None

        self._store.apply_replacement(result.new_items)
        if result.after_tokens > 0:
            self._last_prompt_tokens = result.after_tokens

        archived = result.archived_path.as_posix() if result.archived_path else None
        meta = {
            "kind": result.kind,
            "before_tokens": result.before_tokens,
            "after_tokens": result.after_tokens,
            "archived_path": archived,
            "usage": usage_meta,
        }
        if self._trace is not None:
            self._trace.on_edit("compaction", before, result.new_items, meta)
        self._emit("context_compacted", meta, turn=turn)
        return result

    def _call_provider_with_retry(
        self,
        wire_messages: list[Message],
        *,
        cancel: threading.Event | None,
        turn: int,
    ) -> LLMResponse:
        on_wire = self._trace.on_wire_request if self._trace is not None else None
        for attempt in range(self._max_retries + 1):
            if cancel is not None and cancel.is_set():
                raise CancelledError("Cancelled before provider request")
            gate = _StreamAttemptGate(lambda delta: self._emit_stream_delta(delta, turn=turn))
            try:
                try:
                    if self._provider_supports_on_delta:
                        return self._provider.chat(
                            self._system_prompt,
                            wire_messages,
                            self._tool_specs,
                            cancel=cancel,
                            on_wire_request=on_wire,
                            on_delta=gate,
                        )
                    return self._provider.chat(
                        self._system_prompt,
                        wire_messages,
                        self._tool_specs,
                        cancel=cancel,
                        on_wire_request=on_wire,
                    )
                finally:
                    gate.close()
            except (RateLimitError, ProviderRequestError) as exc:
                if gate.emitted_delta:
                    raise
                if isinstance(exc, ProviderRequestError) and not exc.retryable:
                    raise
                if attempt >= self._max_retries:
                    raise

                if isinstance(exc, RateLimitError) and exc.retry_after is not None:
                    delay = min(exc.retry_after, self._retry_max_delay_s)
                else:
                    delay = min(
                        self._retry_base_delay_s * (2**attempt),
                        self._retry_max_delay_s,
                    )

                self._emit(
                    "retry",
                    {
                        "attempt": attempt + 1,
                        "max_retries": self._max_retries,
                        "delay_s": delay,
                        "error": str(exc),
                    },
                    turn=turn,
                )
                if cancel is not None:
                    if cancel.wait(delay):
                        raise CancelledError("Cancelled during retry backoff") from exc
                else:
                    time.sleep(delay)

        raise AssertionError("Unreachable retry termination")  # pragma: no cover

    def compact(self, focus: str | None = None) -> CompactionResult | None:
        """Manually compact the conversation history via the configured ContextStrategy."""
        if self._strategy is None:
            return None
        self._sync_external_edits()
        return self._run_compaction(force=True, focus=focus, run_usage=None, turn=None)

    def replace_history(
        self,
        new_items: Sequence[dict[str, Any]],
        *,
        reason: str = "rewind",
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Atomically validate and replace conversation history, committing last-good state."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string.")
        eff_reason = reason.strip()

        validated: list[dict[str, Any]] = []
        for idx, item in enumerate(new_items):
            if not isinstance(item, dict):
                raise InvalidTranscriptError(
                    f"Invalid transcript item at index {idx}: "
                    f"expected dict, got {type(item).__name__}."
                )
            try:
                Message.from_dict(item)
            except ValueError as exc:
                raise InvalidTranscriptError(
                    f"Invalid transcript item at index {idx}: {exc}"
                ) from exc
            validated.append(copy.deepcopy(item))

        before = self._safe_load_for_trace() if self._trace is not None else None
        self._store.apply_replacement(validated)
        self._store.commit_good()
        self._last_prompt_tokens = 0
        if self._trace is not None and before is not None:
            self._trace.on_edit(eff_reason, before, self._store.load(), meta)

    def _safe_load_for_trace(self) -> list[dict[str, Any]]:
        try:
            return self._store.load()
        except InvalidTranscriptError:
            return []

    def _sync_external_edits(self) -> bool:
        before = self._safe_load_for_trace() if self._trace is not None else None
        edited = self._store.sync_external_edits()
        if edited and self._trace is not None and before is not None:
            self._trace.on_edit("external_edit", before, self._safe_load_for_trace(), None)
        return edited

    def _load_messages_or_invalid(self) -> list[Message]:
        raw_items = self._store.load()
        messages: list[Message] = []
        for item in raw_items:
            if not isinstance(item, dict):
                raise InvalidTranscriptError(
                    f"Invalid transcript item: expected dict, got {type(item).__name__}"
                )
            try:
                messages.append(Message.from_dict(item))
            except ValueError as exc:
                raise InvalidTranscriptError(f"Invalid transcript item: {exc}") from exc
        return messages

    def _execute_tool_calls(
        self,
        tool_calls: list[ToolCall],
        *,
        effective_cancel: threading.Event | None,
        turn: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Run tool calls sequentially; return (tool_messages, was_cancelled)."""
        tool_msgs: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            if effective_cancel is not None and effective_cancel.is_set():
                for rem in tool_calls[idx:]:
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": rem.id,
                            "content": "[Cancelled before execution]",
                        }
                    )
                return tool_msgs, True

            if tc.parse_error is not None:
                self._emit(
                    "tool_start",
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "args": tc.arguments,
                        "parse_error": tc.parse_error,
                    },
                    turn=turn,
                )
                result = ToolResult(
                    content=f"Invalid tool arguments: {tc.parse_error}",
                    is_error=True,
                )
                self._emit(
                    "tool_end",
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "is_error": True,
                        "output_file": None,
                        "content_len": len(result.content),
                    },
                    turn=turn,
                )
                tool_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": result.content})
                continue

            self._emit(
                "tool_start",
                {"id": tc.id, "name": tc.name, "args": tc.arguments},
                turn=turn,
            )
            try:
                result = self._tools.dispatch(tc.name, tc.arguments, self._tool_ctx)
            except CancelledError:
                cancelled_text = "[Cancelled before completion]"
                self._emit(
                    "tool_end",
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "is_error": True,
                        "cancelled": True,
                        "output_file": None,
                        "content_len": len(cancelled_text),
                    },
                    turn=turn,
                )
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": cancelled_text,
                    }
                )
                for rem in tool_calls[idx + 1 :]:
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": rem.id,
                            "content": "[Cancelled before execution]",
                        }
                    )
                return tool_msgs, True

            output_file = result.output_file.as_posix() if result.output_file else None
            self._emit(
                "tool_end",
                {
                    "id": tc.id,
                    "name": tc.name,
                    "is_error": result.is_error,
                    "output_file": output_file,
                    "content_len": len(result.content),
                },
                turn=turn,
            )
            tool_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": result.content})

        return tool_msgs, False

    def run(
        self,
        user_input: str,
        *,
        cancel: threading.Event | None = None,
    ) -> AgentRunResult:
        """Run one user prompt through the ReAct loop until completion or stop condition."""
        effective_cancel = cancel if cancel is not None else self._tool_ctx.cancel
        prev_ctx_cancel = self._tool_ctx.cancel
        if cancel is not None:
            self._tool_ctx.cancel = effective_cancel

        run_usage = Usage()
        completed_turns = 0
        current_turn: int | None = None
        run_started = time.monotonic()

        def finish(
            status: RunStatus,
            *,
            final_text: str | None = None,
            turns: int | None = None,
            error: str | None = None,
        ) -> AgentRunResult:
            actual_turns = completed_turns if turns is None else turns
            usage_copy = _clone_usage(run_usage)
            result = AgentRunResult(
                status=status,
                final_text=final_text,
                turns=actual_turns,
                usage=usage_copy,
                error=error,
            )
            self._emit(
                "run_end",
                {
                    "status": result.status,
                    "turns": result.turns,
                    "usage": result.usage,
                    "error": result.error,
                },
                turn=result.turns or None,
            )
            return result

        try:
            self._emit("run_start", {"user_input": user_input})

            if effective_cancel is not None and effective_cancel.is_set():
                return finish("cancelled")

            # Sync idle-period disk edits (between REPL turns) BEFORE repair_orphans/append.
            entry_edited = self._sync_external_edits()

            before_repair = self._safe_load_for_trace() if self._trace is not None else None
            repaired = self._store.repair_orphans()
            if repaired > 0 and self._trace is not None and before_repair is not None:
                self._trace.on_edit(
                    "repair_orphans",
                    before_repair,
                    self._safe_load_for_trace(),
                    {"repaired": repaired},
                )

            self._store.append([{"role": "user", "content": user_input}])

            turn = 1
            while True:
                if effective_cancel is not None and effective_cancel.is_set():
                    return finish("cancelled")
                if turn > self._profile.max_turns:
                    return finish("max_turns")

                current_turn = turn
                self._emit("turn_start", {"turn": turn}, turn=turn)

                turn_edited = self._sync_external_edits()
                edited = turn_edited or (turn == 1 and entry_edited)
                if not edited and self._strategy is not None and self._last_prompt_tokens > 0:
                    try:
                        self._run_compaction(
                            force=False, focus=None, run_usage=run_usage, turn=turn
                        )
                    except InvalidTranscriptError:
                        # Defer corrupted-transcript recovery to the request/rollback loop below.
                        pass

                retried_overflow = False
                retried_invalid = False
                while True:
                    try:
                        messages = self._load_messages_or_invalid()
                        wire_messages = self._attach_status_line(
                            messages, turn, time.monotonic() - run_started
                        )
                        response = self._call_provider_with_retry(
                            wire_messages, cancel=effective_cancel, turn=turn
                        )
                        break
                    except ContextOverflowError:
                        if not retried_overflow and self._strategy is not None:
                            retried_overflow = True
                            compacted = self._run_compaction(
                                force=True, focus=None, run_usage=run_usage, turn=turn
                            )
                            if compacted is not None:
                                continue
                        raise
                    except InvalidTranscriptError as exc:
                        if not retried_invalid:
                            before_rb = (
                                self._safe_load_for_trace() if self._trace is not None else None
                            )
                            if self._store.rollback_to_last_good():
                                retried_invalid = True
                                notice = (
                                    "[Transcript rolled back to last valid state due to "
                                    f"error: {exc}. Please continue.]"
                                )
                                if turn == 1:
                                    notice = f"{notice}\n\n{user_input}"
                                self._store.append([{"role": "user", "content": notice}])
                                if self._trace is not None and before_rb is not None:
                                    self._trace.on_edit(
                                        "rollback",
                                        before_rb,
                                        self._safe_load_for_trace(),
                                        {"error": str(exc)},
                                    )
                                continue
                        raise

                completed_turns = turn
                if self._trace is not None:
                    self._trace.on_response(response)
                _accumulate_usage(run_usage, response.usage)
                _accumulate_usage(self._total_usage, response.usage)
                if response.usage.prompt_tokens > 0:
                    self._last_prompt_tokens = response.usage.prompt_tokens

                tool_calls = response.message.tool_calls or []
                self._emit(
                    "llm_response",
                    {
                        "finish_reason": response.finish_reason,
                        "model": response.model,
                        "usage": response.usage,
                        "tool_call_count": len(tool_calls),
                        "content": response.message.content,
                    },
                    turn=turn,
                )

                if not tool_calls:
                    self._store.append([response.message.to_dict()])
                    self._store.commit_good()
                    return finish("completed", final_text=response.message.content, turns=turn)

                # Commit the request history that the provider just accepted before appending
                # new assistant tool_calls; never commit after tool execution before next LLM turn.
                self._store.commit_good()

                self._store.append([response.message.to_dict()])
                tool_msgs, was_cancelled = self._execute_tool_calls(
                    tool_calls, effective_cancel=effective_cancel, turn=turn
                )
                # Sync concurrent disk edits BEFORE appending new tool messages so disk
                # modifications made during tool runs are preserved under the new tool results.
                self._sync_external_edits()
                self._store.append(tool_msgs)
                if was_cancelled:
                    return finish("cancelled", turns=turn)

                turn += 1
        except CancelledError:
            return finish("cancelled")
        except ProviderError as exc:
            self._emit(
                "error",
                {"error": str(exc), "error_type": type(exc).__name__},
                turn=current_turn,
            )
            return finish("error", error=str(exc))
        finally:
            if cancel is not None:
                self._tool_ctx.cancel = prev_ctx_cancel
