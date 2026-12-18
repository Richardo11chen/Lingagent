"""Offline unit and integration tests for lingagent.core.agent."""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path
import sys
import threading
from typing import Any

import pytest

from lingagent.core import agent as agent_mod
from lingagent.core.agent import AgentLoop, InMemoryTranscriptStore
from lingagent.core.io import PathPolicy
from lingagent.core.protocols import ToolContext as CoreToolContext
from lingagent.core.types import (
    AgentEvent,
    AuthError,
    CancelledError,
    CompactionResult,
    ContextOverflowError,
    HookDecision,
    InvalidTranscriptError,
    LLMResponse,
    Message,
    Profile,
    ProviderRequestError,
    RateLimitError,
    StreamDelta,
    ToolCall,
    ToolResult,
    Usage,
)
from lingagent.tools.registry import ToolContext, ToolRegistry


class FakeProvider:
    def __init__(self, outcomes: list[LLMResponse | BaseException], name: str = "fake") -> None:
        self.name = name
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        cancel: threading.Event | None = None,
        on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
        on_delta: Callable[[StreamDelta], None] | None = None,
    ) -> LLMResponse:
        # Snapshot messages before any later mutation just in case.
        wire_snapshot = [m.to_dict(vendor=self.name) for m in messages]
        self.calls.append(
            {
                "system": system,
                "messages": list(messages),
                "wire": wire_snapshot,
                "tools": tools,
                "cancel": cancel,
            }
        )
        if on_wire_request is not None:
            on_wire_request({"system": system, "messages": wire_snapshot}, "messages")
        if not self._outcomes:
            raise AssertionError("FakeProvider ran out of scripted outcomes")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class FakeTools:
    def __init__(
        self,
        handler: Callable[[str, dict[str, Any], CoreToolContext], ToolResult] | None = None,
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any], threading.Event | None]] = []

    def specs(self, enabled: list[str]) -> list[dict[str, Any]]:
        if "unknown_tool" in enabled:
            raise ValueError("Unknown tool 'unknown_tool'")
        return [
            {
                "type": "function",
                "function": {"name": name, "description": name, "parameters": {"type": "object"}},
            }
            for name in enabled
        ]

    def dispatch(self, name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        self.calls.append((name, args, ctx.cancel))
        if self._handler is not None:
            return self._handler(name, args, ctx)
        return ToolResult(content=f"{name}:{args}")


class RecordingTrace:
    def __init__(self) -> None:
        self.wire_requests: list[tuple[dict[str, Any], str]] = []
        self.responses: list[LLMResponse] = []
        self.edits: list[
            tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]
        ] = []
        self.events: list[AgentEvent] = []

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
        self.wire_requests.append((body, messages_key))

    def on_response(self, response: LLMResponse) -> None:
        self.responses.append(response)

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.edits.append((kind, before, after, meta))

    def on_event(self, event: AgentEvent) -> None:
        self.events.append(event)


class RecordingStore(InMemoryTranscriptStore):
    def __init__(self, *, external_edits_sequence: list[bool] | None = None) -> None:
        super().__init__()
        self.ops: list[str] = []
        self._external_seq = list(external_edits_sequence or [])

    def repair_orphans(self) -> int:
        self.ops.append("repair_orphans")
        return super().repair_orphans()

    def sync_external_edits(self) -> bool:
        self.ops.append("sync_external_edits")
        if self._external_seq:
            return self._external_seq.pop(0)
        return super().sync_external_edits()

    def append(self, items: list[dict[str, Any]]) -> None:
        roles = ",".join(str(i.get("role")) for i in items)
        self.ops.append(f"append:{roles}")
        super().append(items)

    def commit_good(self) -> None:
        self.ops.append("commit_good")
        super().commit_good()

    def rollback_to_last_good(self) -> bool:
        self.ops.append("rollback")
        return super().rollback_to_last_good()

    def apply_replacement(self, new_items: list[dict[str, Any]]) -> None:
        self.ops.append("apply_replacement")
        super().apply_replacement(new_items)


class FakeStrategy:
    def __init__(
        self,
        results: list[CompactionResult | BaseException | None] | None = None,
        name: str = "fake_strategy",
    ) -> None:
        self.name = name
        self._results = list(results or [])
        self.calls: list[dict[str, Any]] = []

    def maybe_compact(
        self,
        items: list[dict[str, Any]],
        *,
        context_tokens: int,
        context_window: int | None,
        provider: Any,
        force: bool = False,
        focus: str | None = None,
    ) -> CompactionResult | None:
        self.calls.append(
            {
                "items": items,
                "context_tokens": context_tokens,
                "context_window": context_window,
                "force": force,
                "focus": focus,
            }
        )
        if not self._results:
            return None
        nxt = self._results.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


def _make_ctx(tmp_path: Path, name: str = "w") -> ToolContext:
    workdir = tmp_path / name
    workdir.mkdir(parents=True, exist_ok=True)
    output_dir = tmp_path / f"{name}-outputs"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)
    return ToolContext(workdir=workdir, policy=policy, output_dir=output_dir)


def _make_profile(**overrides: Any) -> Profile:
    data: dict[str, Any] = {
        "name": "assisted",
        "prompt_name": "assisted.md",
        "enabled_tools": ["read_file", "bash"],
        "enable_status_line": False,
    }
    data.update(overrides)
    return Profile(**data)


def test_single_turn_events_trace_and_usage(tmp_path: Path) -> None:
    resp = LLMResponse(
        message=Message(role="assistant", content="All done."),
        usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        finish_reason="stop",
        model="gpt-test",
    )
    provider = FakeProvider([resp])
    trace = RecordingTrace()
    events: list[AgentEvent] = []
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        trace=trace,
        on_event=events.append,
    )

    result = agent.run("Hello")
    assert result.status == "completed"
    assert result.final_text == "All done."
    assert result.turns == 1
    assert result.usage.total_tokens == 120
    assert agent.total_usage.total_tokens == 120
    assert agent.last_prompt_tokens == 100

    assert [e.type for e in events] == ["run_start", "turn_start", "llm_response", "run_end"]
    assert [e.type for e in trace.events] == [e.type for e in events]
    assert len(trace.wire_requests) == 1
    assert trace.responses == [resp]


def test_multi_turn_multiple_tools_and_repl_reuse(tmp_path: Path) -> None:
    tc1 = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    tc2 = ToolCall(id="c2", name="bash", arguments={"command": "pytest"})
    provider = FakeProvider(
        [
            LLMResponse(
                message=Message(role="assistant", content=None, tool_calls=[tc1, tc2]),
                usage=Usage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
            ),
            LLMResponse(
                message=Message(role="assistant", content="Fixed!"),
                usage=Usage(prompt_tokens=80, completion_tokens=15, total_tokens=95),
            ),
            LLMResponse(
                message=Message(role="assistant", content="Follow-up answer"),
                usage=Usage(prompt_tokens=90, completion_tokens=10, total_tokens=100),
            ),
        ]
    )
    tools = FakeTools()
    agent = AgentLoop(
        provider=provider,
        tools=tools,
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(max_turns=2),
        system_prompt="SYS",
    )

    r1 = agent.run("fix bug")
    assert r1.status == "completed"
    assert r1.turns == 2
    assert r1.usage.total_tokens == 155
    assert [c[0] for c in tools.calls] == ["read_file", "bash"]

    # Reusing the same AgentLoop resets per-run max_turns while accumulating session usage.
    r2 = agent.run("another question")
    assert r2.status == "completed"
    assert r2.turns == 1
    assert r2.usage.total_tokens == 100
    assert agent.total_usage.total_tokens == 255


def test_two_agent_instances_concurrent_isolated(tmp_path: Path) -> None:
    def slow_provider(label: str) -> FakeProvider:
        return FakeProvider(
            [
                LLMResponse(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ToolCall(id=f"{label}_1", name="read_file", arguments={"p": label})
                        ],
                    ),
                    usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                ),
                LLMResponse(
                    message=Message(role="assistant", content=f"done-{label}"),
                    usage=Usage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                ),
            ]
        )

    a1 = AgentLoop(
        provider=slow_provider("A"),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w1"),
        profile=_make_profile(enabled_tools=["read_file"]),
        system_prompt="SYS-A",
    )
    a2 = AgentLoop(
        provider=slow_provider("B"),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w2"),
        profile=_make_profile(enabled_tools=["read_file"]),
        system_prompt="SYS-B",
    )

    results: dict[str, Any] = {}
    t1 = threading.Thread(target=lambda: results.__setitem__("a1", a1.run("task A")))
    t2 = threading.Thread(target=lambda: results.__setitem__("a2", a2.run("task B")))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert results["a1"].final_text == "done-A"
    assert results["a2"].final_text == "done-B"
    assert a1.total_usage.total_tokens == 40
    assert a2.total_usage.total_tokens == 40
    assert a1.store.load()[0]["content"] == "task A"
    assert a2.store.load()[0]["content"] == "task B"


def test_parse_error_short_circuits_dispatch_and_recovers(tmp_path: Path) -> None:
    bad_tc = ToolCall(
        id="bad_1",
        name="read_file",
        arguments={},
        raw_arguments="{broken",
        parse_error="Invalid JSON",
    )
    provider = FakeProvider(
        [
            LLMResponse(message=Message(role="assistant", content=None, tool_calls=[bad_tc])),
            LLMResponse(message=Message(role="assistant", content="Corrected!")),
        ]
    )
    tools = FakeTools()
    events: list[AgentEvent] = []
    agent = AgentLoop(
        provider=provider,
        tools=tools,
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        on_event=events.append,
    )

    res = agent.run("do something")
    assert res.status == "completed"
    assert res.final_text == "Corrected!"
    assert tools.calls == []  # dispatch never invoked for parse_error tool call
    assert [e.type for e in events].count("tool_start") == 1
    assert [e.type for e in events].count("tool_end") == 1

    tool_msg = next(m for m in agent.store.load() if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "bad_1"
    assert "Invalid JSON" in tool_msg["content"]


def test_real_tool_registry_and_hook_integration(tmp_path: Path) -> None:
    class DemoTool:
        name = "demo"
        description = "demo tool"
        parameters: dict[str, Any] = {
            "type": "object",
            "properties": {"action": {"type": "string"}},
            "required": ["action"],
        }
        max_output_chars: int | None = None

        def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
            if args["action"] == "boom":
                raise RuntimeError("disk on fire")
            return ToolResult(content="executed")

    class GuardHook:
        def before_tool(self, name: str, args: dict[str, Any], ctx: Any) -> HookDecision:
            if args.get("action") == "blocked":
                return HookDecision(allow=False, reason="policy forbids")
            return HookDecision()

        def after_tool(self, name: str, args: dict[str, Any], result: ToolResult, ctx: Any) -> None:
            return None

    registry = ToolRegistry([DemoTool()], hooks=[GuardHook()])
    provider = FakeProvider(
        [
            LLMResponse(
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(id="t1", name="demo", arguments={"action": "blocked"}),
                        ToolCall(id="t2", name="demo", arguments={"action": "boom"}),
                    ],
                )
            ),
            LLMResponse(message=Message(role="assistant", content="Handled errors.")),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=registry,
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(enabled_tools=["demo"]),
        system_prompt="SYS",
    )

    res = agent.run("test hooks")
    assert res.status == "completed"
    tool_contents = [m["content"] for m in agent.store.load() if m["role"] == "tool"]
    assert "denied by hook: policy forbids" in tool_contents[0]
    assert "RuntimeError: disk on fire" in tool_contents[1]


def test_rate_limit_and_retryable_request_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(agent_mod.time, "sleep", sleeps.append)

    provider = FakeProvider(
        [
            RateLimitError(retry_after=2.5, message="slow down"),
            RateLimitError(retry_after=999.0, message="capped"),
            RateLimitError(retry_after=float("nan"), message="fallback backoff"),
            ProviderRequestError(status=503, retryable=True, message="unavailable"),
            LLMResponse(message=Message(role="assistant", content="Recovered")),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        max_retries=4,
        retry_base_delay_s=1.0,
        retry_max_delay_s=10.0,
    )

    res = agent.run("hello")
    assert res.status == "completed"
    assert res.final_text == "Recovered"
    assert sleeps == [2.5, 10.0, 4.0, 8.0]

    # Retry exhaustion ends with status="error" and emits error + run_end.
    exhaust_provider = FakeProvider(
        [
            ProviderRequestError(status=502, retryable=True, message="bad gateway"),
            ProviderRequestError(status=502, retryable=True, message="still bad"),
        ]
    )
    events: list[AgentEvent] = []
    agent2 = AgentLoop(
        provider=exhaust_provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w2"),
        profile=_make_profile(),
        system_prompt="SYS",
        max_retries=1,
        retry_base_delay_s=0.1,
        on_event=events.append,
    )
    res2 = agent2.run("hello")
    assert res2.status == "error"
    assert res2.error is not None and "still bad" in res2.error
    assert [e.type for e in events] == ["run_start", "turn_start", "retry", "error", "run_end"]


def test_non_retryable_errors_do_not_retry(tmp_path: Path) -> None:
    for exc in (
        AuthError("invalid key"),
        ProviderRequestError(status=400, retryable=False, message="bad request"),
    ):
        provider = FakeProvider([exc])
        events: list[AgentEvent] = []
        agent = AgentLoop(
            provider=provider,
            tools=FakeTools(),
            tool_ctx=_make_ctx(tmp_path),
            profile=_make_profile(),
            system_prompt="SYS",
            max_retries=3,
            on_event=events.append,
        )
        res = agent.run("hi")
        assert res.status == "error"
        assert len(provider.calls) == 1
        assert all(e.type != "retry" for e in events)


def test_context_overflow_recovery_and_compaction_provider_error(tmp_path: Path) -> None:
    compacted_items = [{"role": "user", "content": "summarized prompt"}]
    strategy = FakeStrategy(
        [
            CompactionResult(
                new_items=compacted_items,
                kind="summary",
                before_tokens=90_000,
                after_tokens=15_000,
                usage=Usage(prompt_tokens=500, completion_tokens=100, total_tokens=600),
            )
        ]
    )
    provider = FakeProvider(
        [
            ContextOverflowError("too many tokens"),
            LLMResponse(message=Message(role="assistant", content="Recovered after compact")),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        strategy=strategy,
    )
    res = agent.run("very big prompt")
    assert res.status == "completed"
    assert len(strategy.calls) == 1
    assert strategy.calls[0]["force"] is True
    assert agent.last_prompt_tokens == 15_000
    assert res.usage.total_tokens == 600

    # Repeated overflow must not infinite-loop.
    strategy2 = FakeStrategy(
        [
            CompactionResult(new_items=compacted_items, kind="summary"),
            CompactionResult(new_items=compacted_items, kind="summary"),
        ]
    )
    provider2 = FakeProvider([ContextOverflowError("still too big"), ContextOverflowError("nope")])
    agent2 = AgentLoop(
        provider=provider2,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w2"),
        profile=_make_profile(),
        system_prompt="SYS",
        strategy=strategy2,
    )
    res2 = agent2.run("huge")
    assert res2.status == "error"
    assert len(strategy2.calls) == 1

    # ProviderError inside compaction during run() becomes error + run_end,
    # whereas direct agent.compact() propagates ProviderError to the caller.
    events3: list[AgentEvent] = []
    agent3 = AgentLoop(
        provider=FakeProvider([ContextOverflowError("overflow")]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w3"),
        profile=_make_profile(),
        system_prompt="SYS",
        strategy=FakeStrategy([AuthError("compact key invalid")]),
        on_event=events3.append,
    )
    res3 = agent3.run("trigger")
    assert res3.status == "error"
    assert "compact key invalid" in (res3.error or "")
    assert [e.type for e in events3][-2:] == ["error", "run_end"]

    agent4 = AgentLoop(
        provider=FakeProvider([]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w4"),
        profile=_make_profile(),
        system_prompt="SYS",
        strategy=FakeStrategy([AuthError("manual compact auth err")]),
    )
    with pytest.raises(AuthError, match="manual compact auth err"):
        agent4.compact("focus")


def test_invalid_transcript_rollback_paths_and_corrupted_dict(tmp_path: Path) -> None:
    # 1. Turn 2 rollback after a previous commit_good succeeds and emits trace.on_edit("rollback").
    store = RecordingStore()
    trace = RecordingTrace()
    provider = FakeProvider(
        [
            LLMResponse(
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[ToolCall(id="c1", name="read_file", arguments={})],
                )
            ),
            InvalidTranscriptError("broken hot edit"),
            LLMResponse(message=Message(role="assistant", content="Recovered turn 2")),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
        trace=trace,
    )
    res = agent.run("start")
    assert res.status == "completed"
    assert res.final_text == "Recovered turn 2"
    assert any(kind == "rollback" for kind, _, _, _ in trace.edits)

    # 2. Turn 1 rollback preserves user_input when invalid dict sits in store before run().
    store2 = RecordingStore()
    store2.append([{"role": "user", "content": "prev"}, {"role": "assistant", "content": "ok"}])
    store2.commit_good()
    store2.append([{"role": "hacker", "content": "corrupt"}])
    provider2 = FakeProvider([LLMResponse(message=Message(role="assistant", content="Got it"))])
    agent2 = AgentLoop(
        provider=provider2,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w2"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store2,
    )
    res2 = agent2.run("my real prompt")
    assert res2.status == "completed"
    sent_contents = [m.content or "" for m in provider2.calls[0]["messages"]]
    assert any("my real prompt" in c and "rolled back" in c for c in sent_contents)

    # 3. Never-committed store returns False from rollback_to_last_good() -> status="error".
    fresh_store = RecordingStore()
    agent3 = AgentLoop(
        provider=FakeProvider([InvalidTranscriptError("bad transcript")]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w3"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=fresh_store,
    )
    res3 = agent3.run("hello")
    assert res3.status == "error"
    assert len(fresh_store.load()) == 1  # did NOT wipe history to []

    # 4. With trace enabled, a store whose load() raises InvalidTranscriptError (e.g. bad JSON)
    #    must still roll back cleanly instead of failing again inside before_rb tracing.
    class CorruptLoadStore(RecordingStore):
        def __init__(self) -> None:
            super().__init__()
            self._corrupt = False

        def load(self) -> list[dict[str, Any]]:
            if self._corrupt:
                raise InvalidTranscriptError("corrupt transcript json")
            return super().load()

        def rollback_to_last_good(self) -> bool:
            self._corrupt = False
            return super().rollback_to_last_good()

    corrupt_store = CorruptLoadStore()
    corrupt_store.append(
        [{"role": "user", "content": "prev"}, {"role": "assistant", "content": "ok"}]
    )
    corrupt_store.commit_good()
    corrupt_store._corrupt = True
    trace4 = RecordingTrace()
    agent4 = AgentLoop(
        provider=FakeProvider(
            [LLMResponse(message=Message(role="assistant", content="Recovered json"))]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w4"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=corrupt_store,
        trace=trace4,
    )
    res4 = agent4.run("recover me")
    assert res4.status == "completed"
    assert res4.final_text == "Recovered json"
    rb_edits = [e for e in trace4.edits if e[0] == "rollback"]
    assert len(rb_edits) == 1
    assert rb_edits[0][1] == []  # before_rb safely degraded to []

    # 5. Non-dict entry in store.load() triggers InvalidTranscriptError rollback.
    nondict_store = RecordingStore()
    nondict_store.append(
        [{"role": "user", "content": "prev"}, {"role": "assistant", "content": "ok"}]
    )
    nondict_store.commit_good()
    nondict_store._items.append("corrupt-string")  # type: ignore[arg-type]
    agent5 = AgentLoop(
        provider=FakeProvider(
            [LLMResponse(message=Message(role="assistant", content="Recovered non-dict"))]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w5"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=nondict_store,
    )
    res5 = agent5.run("handle non-dict")
    assert res5.status == "completed"
    assert res5.final_text == "Recovered non-dict"


def test_commit_good_and_sync_external_edits_ordering(tmp_path: Path) -> None:
    store = RecordingStore()
    tc = ToolCall(id="c1", name="read_file", arguments={})
    provider = FakeProvider(
        [
            LLMResponse(message=Message(role="assistant", content=None, tool_calls=[tc])),
            LLMResponse(message=Message(role="assistant", content="done")),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
    )
    res = agent.run("work")
    assert res.status == "completed"
    # Tool turn: commit_good -> append:assistant -> sync_external_edits -> append:tool
    # (no commit_good after tool execution). Text turn: append:assistant -> commit_good.
    assert store.ops == [
        "sync_external_edits",  # run() entry before repair_orphans / append:user
        "repair_orphans",
        "append:user",
        "sync_external_edits",  # turn 1 pre-request
        "commit_good",  # before appending assistant(tool_calls)
        "append:assistant",
        "sync_external_edits",  # BEFORE append:tool (P1 order fix)
        "append:tool",
        "sync_external_edits",  # turn 2 pre-request (no commit_good after tool!)
        "append:assistant",
        "commit_good",  # final text reply committed
    ]


def test_cancellation_syncs_tool_ctx_breaks_backoff_and_fills_placeholders(
    tmp_path: Path,
) -> None:
    # 1. run(..., cancel=ev) syncs tool_ctx.cancel during run and restores original in finally.
    orig_cancel = threading.Event()
    run_cancel = threading.Event()
    ctx = _make_ctx(tmp_path)
    ctx.cancel = orig_cancel

    seen_cancels: list[threading.Event | None] = []

    def tool_fn(name: str, args: dict[str, Any], tctx: CoreToolContext) -> ToolResult:
        seen_cancels.append(tctx.cancel)
        run_cancel.set()
        raise CancelledError("user hit ctrl+c")

    tc1 = ToolCall(id="t1", name="read_file", arguments={})
    tc2 = ToolCall(id="t2", name="bash", arguments={}, parse_error="broken json")
    tc3 = ToolCall(id="t3", name="bash", arguments={})
    store = RecordingStore()
    events: list[AgentEvent] = []
    agent = AgentLoop(
        provider=FakeProvider(
            [
                LLMResponse(
                    message=Message(role="assistant", content=None, tool_calls=[tc1, tc2, tc3])
                )
            ]
        ),
        tools=FakeTools(handler=tool_fn),
        tool_ctx=ctx,
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
        on_event=events.append,
    )

    res = agent.run("go", cancel=run_cancel)
    assert res.status == "cancelled"
    assert seen_cancels == [run_cancel]
    assert ctx.cancel is orig_cancel  # restored in finally
    tool_starts = [e for e in events if e.type == "tool_start"]
    tool_ends = [e for e in events if e.type == "tool_end"]
    assert len(tool_starts) == 1 and len(tool_ends) == 1
    assert tool_ends[0].data["is_error"] is True
    assert tool_ends[0].data["cancelled"] is True
    tool_msgs = [m for m in store.load() if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
        ("t1", "[Cancelled before completion]"),
        ("t2", "[Cancelled before execution]"),
        ("t3", "[Cancelled before execution]"),
    ]

    # 2. Loop-head cancel check catches cancel BEFORE parse_error tool call runs.
    pre_cancel = threading.Event()

    def cancel_first_tool(name: str, args: dict[str, Any], tctx: CoreToolContext) -> ToolResult:
        pre_cancel.set()
        return ToolResult(content="ok1")

    agent2 = AgentLoop(
        provider=FakeProvider(
            [
                LLMResponse(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ToolCall(id="a1", name="read_file", arguments={}),
                            ToolCall(id="a2", name="bash", arguments={}, parse_error="bad"),
                        ],
                    )
                )
            ]
        ),
        tools=FakeTools(handler=cancel_first_tool),
        tool_ctx=_make_ctx(tmp_path, "w2"),
        profile=_make_profile(),
        system_prompt="SYS",
    )
    res2 = agent2.run("go", cancel=pre_cancel)
    assert res2.status == "cancelled"
    msgs2 = [m for m in agent2.store.load() if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in msgs2] == [
        ("a1", "ok1"),
        ("a2", "[Cancelled before execution]"),
    ]

    # 3. Retry backoff is interrupted immediately via cancel.wait().
    retry_cancel = threading.Event()
    timer = threading.Timer(0.05, retry_cancel.set)
    timer.start()
    try:
        agent3 = AgentLoop(
            provider=FakeProvider([RateLimitError(retry_after=30.0, message="slow")]),
            tools=FakeTools(),
            tool_ctx=_make_ctx(tmp_path, "w3"),
            profile=_make_profile(),
            system_prompt="SYS",
            retry_max_delay_s=30.0,
        )
        res3 = agent3.run("wait", cancel=retry_cancel)
        assert res3.status == "cancelled"
    finally:
        timer.cancel()

    # 4. Pre-cancelled entry stops before sync/repair/append (no dangling user message).
    entry_store = RecordingStore()
    already_cancelled = threading.Event()
    already_cancelled.set()
    agent4 = AgentLoop(
        provider=FakeProvider([]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w4"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=entry_store,
    )
    before = entry_store.load()
    res4 = agent4.run("never appended", cancel=already_cancelled)
    assert res4.status == "cancelled"
    assert res4.turns == 0
    assert entry_store.load() == before
    assert entry_store.ops == []


def test_repair_orphans_runs_before_append_user_and_records_trace(tmp_path: Path) -> None:
    store = RecordingStore()
    store.append(
        [
            {"role": "user", "content": "old"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ]
    )
    store.ops.clear()

    trace = RecordingTrace()
    agent = AgentLoop(
        provider=FakeProvider([LLMResponse(message=Message(role="assistant", content="resumed"))]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
        trace=trace,
    )
    res = agent.run("continue")
    assert res.status == "completed"
    assert store.ops[:3] == ["sync_external_edits", "repair_orphans", "append:user"]
    assert trace.edits[0][0] == "repair_orphans"
    assert trace.edits[0][3] == {"repaired": 1}
    loaded = store.load()
    assert loaded[3] == {
        "role": "tool",
        "tool_call_id": "c2",
        "content": "[Interrupted before tool finished]",
    }
    assert loaded[4] == {"role": "user", "content": "continue"}


def test_max_turns_cutoff(tmp_path: Path) -> None:
    # max_turns cutoff
    tc = ToolCall(id="c1", name="read_file", arguments={})
    agent_turns = AgentLoop(
        provider=FakeProvider(
            [LLMResponse(message=Message(role="assistant", content=None, tool_calls=[tc]))]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(max_turns=1),
        system_prompt="SYS",
    )
    res_turns = agent_turns.run("loop")
    assert res_turns.status == "max_turns"
    assert res_turns.turns == 1


def test_status_line_wire_only_and_preserves_metadata(tmp_path: Path) -> None:
    store = RecordingStore()
    store.append(
        [
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
                "reasoning_content": "thought",
                "raw_extra": {"_vendor": "fake"},
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": None,
                "custom_meta": 42,
                "raw_extra": {"_vendor": "fake"},
            },
        ]
    )
    provider = FakeProvider(
        [
            LLMResponse(
                message=Message(role="assistant", content="first"),
                usage=Usage(
                    prompt_tokens=2_500,
                    completion_tokens=50,
                    total_tokens=2_550,
                ),
            ),
            LLMResponse(
                message=Message(role="assistant", content="second"),
                usage=Usage(
                    prompt_tokens=3_000,
                    completion_tokens=50,
                    total_tokens=3_050,
                ),
            ),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(enable_status_line=True, max_turns=10),
        system_prompt="IMMUTABLE_SYSTEM",
        store=store,
        context_window=10_000,
    )
    agent.run("next")
    # First turn injects status line onto last user/tool message without mutating system/store.
    assert provider.calls[0]["system"] == "IMMUTABLE_SYSTEM"
    wire_msgs = provider.calls[0]["messages"]
    assert wire_msgs[-1].role == "user"
    assert "[status: turn=1/10" in (wire_msgs[-1].content or "")
    assert all("[status:" not in str(item.get("content", "")) for item in store.load())

    # Second run has tokens; also test direct _attach_status_line on tool(None).
    agent.store.append(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "content": None,
                "custom_field": "keep-me",
                "raw_extra": {"_vendor": "fake"},
            },
        ]
    )
    agent.run("follow up")
    tail_tool_msgs = [
        Message.from_dict(
            {
                "role": "tool",
                "tool_call_id": "c9",
                "content": None,
                "custom_field": "keep-me",
                "raw_extra": {"_vendor": "fake"},
            }
        )
    ]
    attached = agent._attach_status_line(tail_tool_msgs, turn=3, elapsed_s=1.5)
    assert attached[0].tool_call_id == "c9"
    assert attached[0].raw_extra == {"_vendor": "fake", "custom_field": "keep-me"}
    assert attached[0].content is not None and attached[0].content.startswith(
        "[status: turn=3/10 | tokens="
    )
    assert "cost=" not in attached[0].content


def test_compact_method_and_auto_compaction_yields_on_hot_edit(tmp_path: Path) -> None:
    compacted = CompactionResult(
        new_items=[{"role": "user", "content": "compacted"}],
        kind="manual",
        before_tokens=5_000,
        after_tokens=1_200,
        usage=Usage(prompt_tokens=200, completion_tokens=50, total_tokens=250),
    )
    strategy = FakeStrategy([compacted, compacted])
    trace = RecordingTrace()
    agent = AgentLoop(
        provider=FakeProvider([]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        strategy=strategy,
        trace=trace,
    )
    manual = agent.compact("keep errors")
    assert manual is compacted
    assert strategy.calls[0]["force"] is True
    assert strategy.calls[0]["focus"] == "keep errors"
    assert agent.last_prompt_tokens == 1_200
    assert agent.total_usage.total_tokens == 250
    assert trace.edits[-1][0] == "compaction"

    # Auto compaction yields if concurrent hot edit happened while maybe_compact was running,
    # yet still accounts any LLM token usage incurred during compaction.
    concurrent_store = RecordingStore(external_edits_sequence=[False, False, True])
    compaction_spend = Usage(prompt_tokens=300, completion_tokens=50, total_tokens=350)
    agent_concurrent = AgentLoop(
        provider=FakeProvider(
            [
                LLMResponse(
                    message=Message(role="assistant", content="kept edit"),
                    usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                )
            ]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "w2"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=concurrent_store,
        strategy=FakeStrategy(
            [
                CompactionResult(
                    new_items=[{"role": "user", "content": "stale"}],
                    kind="summary",
                    after_tokens=500,
                    usage=compaction_spend,
                )
            ]
        ),
    )
    agent_concurrent._last_prompt_tokens = 2_000
    res_c = agent_concurrent.run("user edit wins")
    assert res_c.status == "completed"
    assert "apply_replacement" not in concurrent_store.ops
    assert res_c.usage.total_tokens == 470
    assert agent_concurrent.total_usage.total_tokens == 470
    assert agent_concurrent.last_prompt_tokens == 100  # not overwritten by yielded after_tokens=500


def test_constructor_validation_and_ast_import_boundary(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    provider = FakeProvider([])
    tools = FakeTools()
    profile = _make_profile()

    with pytest.raises(ValueError, match="unknown_tool"):
        AgentLoop(
            provider=provider,
            tools=tools,
            tool_ctx=ctx,
            profile=_make_profile(enabled_tools=["unknown_tool"]),
            system_prompt="SYS",
        )

    for bad_retries in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_retries"):
            AgentLoop(
                provider=provider,
                tools=tools,
                tool_ctx=ctx,
                profile=profile,
                system_prompt="SYS",
                max_retries=bad_retries,  # type: ignore[arg-type]
            )

    for bad_delay in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="retry_base_delay_s"):
            AgentLoop(
                provider=provider,
                tools=tools,
                tool_ctx=ctx,
                profile=profile,
                system_prompt="SYS",
                retry_base_delay_s=bad_delay,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="retry_max_delay_s"):
        AgentLoop(
            provider=provider,
            tools=tools,
            tool_ctx=ctx,
            profile=profile,
            system_prompt="SYS",
            retry_base_delay_s=5.0,
            retry_max_delay_s=2.0,
        )

    for bad_win in (0, -100, True, 1.5):
        with pytest.raises(ValueError, match="context_window"):
            AgentLoop(
                provider=provider,
                tools=tools,
                tool_ctx=ctx,
                profile=profile,
                system_prompt="SYS",
                context_window=bad_win,  # type: ignore[arg-type]
            )

    # Explicit AST check: core/agent.py only imports stdlib, core.types, and core.protocols.
    agent_path = Path(agent_mod.__file__)
    tree = ast.parse(agent_path.read_text(encoding="utf-8"), filename=str(agent_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            top = node.module.split(".", 1)[0]
            assert top in sys.stdlib_module_names or node.module in (
                "lingagent.core.types",
                "lingagent.core.protocols",
            )


def test_sync_external_edits_emits_external_edit_across_all_five_sites(tmp_path: Path) -> None:
    class ScriptedHotEditStore(RecordingStore):
        def __init__(self, patches: list[list[dict[str, Any]] | str | None]) -> None:
            super().__init__()
            self._patches = list(patches)
            self._corrupt = False

        def load(self) -> list[dict[str, Any]]:
            if self._corrupt:
                raise InvalidTranscriptError("corrupt after hot edit")
            return super().load()

        def repair_orphans(self) -> int:
            self.ops.append("repair_orphans")
            if self._corrupt:
                return 0
            return InMemoryTranscriptStore.repair_orphans(self)

        def sync_external_edits(self) -> bool:
            self.ops.append("sync_external_edits")
            patch = self._patches.pop(0) if self._patches else None
            if patch == "corrupt":
                self._corrupt = True
                return True
            if isinstance(patch, list):
                self._items = list(patch)
                return True
            return False

        def append(self, items: list[dict[str, Any]]) -> None:
            roles = ",".join(str(i.get("role")) for i in items)
            self.ops.append(f"append:{roles}")
            if not self._corrupt:
                InMemoryTranscriptStore.append(self, items)

        def rollback_to_last_good(self) -> bool:
            self._corrupt = False
            return super().rollback_to_last_good()

    # Sites 2 & 3: turn pre-request (turn 1) and post-tool (before append:tool).
    store1 = ScriptedHotEditStore(
        [
            None,  # site 1: run() entry
            [{"role": "user", "content": "hot-edited pre-turn"}],  # site 2: turn 1 pre-request
            [
                {"role": "user", "content": "hot-edited pre-turn"},
                {"role": "assistant", "content": "edited-during-tool"},
            ],  # site 3: post-tool before append(tool_msgs)
            None,  # turn 2 pre-request
        ]
    )
    trace1 = RecordingTrace()
    agent1 = AgentLoop(
        provider=FakeProvider(
            [
                LLMResponse(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="c1", name="read_file", arguments={})],
                    )
                ),
                LLMResponse(message=Message(role="assistant", content="done")),
            ]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "s1"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store1,
        trace=trace1,
    )
    res1 = agent1.run("initial")
    assert res1.status == "completed"
    ext_edits1 = [e for e in trace1.edits if e[0] == "external_edit"]
    assert len(ext_edits1) == 2
    assert ext_edits1[0][1] == [{"role": "user", "content": "initial"}]
    assert ext_edits1[0][2] == [{"role": "user", "content": "hot-edited pre-turn"}]
    assert ext_edits1[0][3] is None
    assert ext_edits1[1][1] != ext_edits1[1][2]
    assert ext_edits1[1][2][-1] == {"role": "assistant", "content": "edited-during-tool"}

    # Sites 4 & 5: auto-compaction concurrent-edit supersede + manual agent.compact().
    store2 = ScriptedHotEditStore(
        [
            None,  # site 1: run() entry
            None,  # site 2: turn 1 pre-request (not edited -> enters _run_compaction)
            [{"role": "user", "content": "concurrent hot edit"}],  # site 4: supersede check
            [{"role": "user", "content": "manual pre-compact edit"}],  # site 5: agent.compact()
        ]
    )
    trace2 = RecordingTrace()
    strategy2 = FakeStrategy(
        [
            CompactionResult(new_items=[{"role": "user", "content": "stale"}], kind="summary"),
            CompactionResult(new_items=[{"role": "user", "content": "compacted"}], kind="manual"),
        ]
    )
    agent2 = AgentLoop(
        provider=FakeProvider([LLMResponse(message=Message(role="assistant", content="ok"))]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "s2"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store2,
        strategy=strategy2,
        trace=trace2,
    )
    agent2._last_prompt_tokens = 2_000
    res2 = agent2.run("start")
    assert res2.status == "completed"
    manual_res = agent2.compact()
    assert manual_res is not None
    ext_edits2 = [e for e in trace2.edits if e[0] == "external_edit"]
    assert len(ext_edits2) == 2
    assert ext_edits2[0][1] == [{"role": "user", "content": "start"}]
    assert ext_edits2[0][2] == [{"role": "user", "content": "concurrent hot edit"}]
    assert ext_edits2[1][2] == [{"role": "user", "content": "manual pre-compact edit"}]

    # Site 1 (REPL idle edit): preserved BEFORE append(user), skipping turn-1 auto-compact.
    repl_store = ScriptedHotEditStore(
        [
            None,  # run 1 entry
            None,  # run 1 turn 1
            [{"role": "user", "content": "idle-edited-history"}],  # run 2 entry (REPL idle edit)
            None,  # run 2 turn 1 (disk SHA unchanged)
        ]
    )
    repl_trace = RecordingTrace()
    repl_strategy = FakeStrategy([])
    repl_provider = FakeProvider(
        [
            LLMResponse(
                message=Message(role="assistant", content="r1"),
                usage=Usage(prompt_tokens=2_000, completion_tokens=10, total_tokens=2_010),
            ),
            LLMResponse(message=Message(role="assistant", content="r2")),
        ]
    )
    agent_repl = AgentLoop(
        provider=repl_provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "s_repl"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=repl_store,
        strategy=repl_strategy,
        trace=repl_trace,
    )
    assert agent_repl.run("turn1").status == "completed"
    assert agent_repl.run("turn2").status == "completed"
    assert repl_strategy.calls == []  # skipped turn-1 auto-compaction after idle external edit
    repl_ext = [e for e in repl_trace.edits if e[0] == "external_edit"]
    assert len(repl_ext) == 1
    assert repl_ext[0][1] == [
        {"role": "user", "content": "turn1"},
        {"role": "assistant", "content": "r1"},
    ]
    assert repl_ext[0][2] == [{"role": "user", "content": "idle-edited-history"}]
    assert [m.content for m in repl_provider.calls[1]["messages"]] == [
        "idle-edited-history",
        "turn2",
    ]

    # Site 1 (REPL idle corruption): detected BEFORE append(user) and rolls back.
    corrupt_store = ScriptedHotEditStore(["corrupt"])
    corrupt_store.append(
        [{"role": "user", "content": "good"}, {"role": "assistant", "content": "ok"}]
    )
    corrupt_store.commit_good()
    corrupt_store.ops.clear()
    trace3 = RecordingTrace()
    agent3 = AgentLoop(
        provider=FakeProvider(
            [LLMResponse(message=Message(role="assistant", content="recovered"))]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "s3"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=corrupt_store,
        trace=trace3,
    )
    res3 = agent3.run("trigger")
    assert res3.status == "completed"
    ext_edits3 = [e for e in trace3.edits if e[0] == "external_edit"]
    assert len(ext_edits3) == 1
    assert ext_edits3[0][1] == [
        {"role": "user", "content": "good"},
        {"role": "assistant", "content": "ok"},
    ]
    assert ext_edits3[0][2] == []
    assert "rollback" in corrupt_store.ops
    assert any(kind == "rollback" for kind, _, _, _ in trace3.edits)


def test_corrupt_transcript_skips_pre_turn_compaction_and_rolls_back(tmp_path: Path) -> None:
    class DeduplicatedCorruptStore(RecordingStore):
        def __init__(self) -> None:
            super().__init__()
            self._corrupt = False
            self._seen_corrupt = False

        def load(self) -> list[dict[str, Any]]:
            if self._corrupt:
                raise InvalidTranscriptError("corrupt transcript json")
            return super().load()

        def sync_external_edits(self) -> bool:
            self.ops.append("sync_external_edits")
            if self._corrupt and not self._seen_corrupt:
                self._seen_corrupt = True
                return True
            return False

        def rollback_to_last_good(self) -> bool:
            self._corrupt = False
            self._seen_corrupt = False
            return super().rollback_to_last_good()

    store = DeduplicatedCorruptStore()
    trace = RecordingTrace()
    strategy = FakeStrategy([])

    def corrupt_during_tool(name: str, args: dict[str, Any], tctx: CoreToolContext) -> ToolResult:
        store._corrupt = True
        return ToolResult(content="corrupted transcript.json")

    agent = AgentLoop(
        provider=FakeProvider(
            [
                LLMResponse(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="c1", name="bash", arguments={})],
                    ),
                    usage=Usage(prompt_tokens=1_500, completion_tokens=50, total_tokens=1_550),
                ),
                LLMResponse(message=Message(role="assistant", content="Recovered turn 2")),
            ]
        ),
        tools=FakeTools(handler=corrupt_during_tool),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
        strategy=strategy,
        trace=trace,
    )

    res = agent.run("go")
    assert res.status == "completed"
    assert res.final_text == "Recovered turn 2"
    assert strategy.calls == []
    assert "rollback" in store.ops
    assert any(kind == "rollback" for kind, _, _, _ in trace.edits)


def test_compaction_usage_metadata_and_superseded_event(tmp_path: Path) -> None:
    # 1. Successful compaction populates serialized usage dict (and None when usage is absent).
    usage1 = Usage(
        prompt_tokens=400,
        completion_tokens=80,
        total_tokens=480,
        cached_tokens=120,
    )
    strategy = FakeStrategy(
        [
            CompactionResult(
                new_items=[{"role": "user", "content": "c1"}],
                kind="summary",
                before_tokens=5_000,
                after_tokens=900,
                usage=usage1,
            ),
            CompactionResult(
                new_items=[{"role": "user", "content": "c2"}],
                kind="micro",
                before_tokens=900,
                after_tokens=600,
                usage=None,
            ),
        ]
    )
    trace = RecordingTrace()
    events: list[AgentEvent] = []
    agent = AgentLoop(
        provider=FakeProvider([]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "u1"),
        profile=_make_profile(),
        system_prompt="SYS",
        strategy=strategy,
        trace=trace,
        on_event=events.append,
    )
    agent.compact("focus one")
    agent.compact("focus two")

    expected_usage = {
        "prompt_tokens": 400,
        "completion_tokens": 80,
        "total_tokens": 480,
        "cached_tokens": 120,
    }
    compaction_edits = [e for e in trace.edits if e[0] == "compaction"]
    compaction_events = [e for e in events if e.type == "context_compacted"]
    assert len(compaction_edits) == 2
    assert len(compaction_events) == 2
    assert compaction_edits[0][3] is not None and compaction_edits[0][3]["usage"] == expected_usage
    assert compaction_events[0].data["usage"] == expected_usage
    assert compaction_edits[1][3] is not None and compaction_edits[1][3]["usage"] is None
    assert compaction_events[1].data["usage"] is None

    # 2. Superseded auto-compaction emits compaction_superseded with usage and skips replacement.
    concurrent_store = RecordingStore(external_edits_sequence=[False, False, True])
    superseded_events: list[AgentEvent] = []
    superseded_usage = Usage(
        prompt_tokens=250,
        completion_tokens=40,
        total_tokens=290,
        cached_tokens=50,
    )
    agent2 = AgentLoop(
        provider=FakeProvider([LLMResponse(message=Message(role="assistant", content="kept"))]),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "u2"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=concurrent_store,
        strategy=FakeStrategy(
            [
                CompactionResult(
                    new_items=[{"role": "user", "content": "stale"}],
                    kind="summary",
                    after_tokens=300,
                    usage=superseded_usage,
                )
            ]
        ),
        on_event=superseded_events.append,
    )
    agent2._last_prompt_tokens = 2_000
    res2 = agent2.run("hello")
    assert res2.status == "completed"
    assert "apply_replacement" not in concurrent_store.ops
    sup_evts = [e for e in superseded_events if e.type == "compaction_superseded"]
    assert len(sup_evts) == 1
    assert sup_evts[0].data == {
        "kind": "summary",
        "usage": {
            "prompt_tokens": 250,
            "completion_tokens": 40,
            "total_tokens": 290,
            "cached_tokens": 50,
        },
    }
    assert agent2.total_usage.total_tokens == 290


def test_streaming_gate_trace_isolation_and_no_retry_after_delta(tmp_path: Path) -> None:
    # 1. Legacy Provider without on_delta kwarg and uninspectable callable fall back cleanly.
    class LegacyProvider:
        def chat(
            self,
            system: str,
            messages: list[Message],
            tools: list[dict[str, Any]],
            *,
            cancel: threading.Event | None = None,
            on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
        ) -> LLMResponse:
            return LLMResponse(message=Message(role="assistant", content="legacy ok"))

    legacy_agent = AgentLoop(
        provider=LegacyProvider(),  # type: ignore[arg-type]
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "legacy"),
        profile=_make_profile(),
        system_prompt="SYS",
    )
    assert legacy_agent._provider_supports_on_delta is False
    assert legacy_agent.run("hi").final_text == "legacy ok"

    class TypeErrorProvider:
        chat = object()

    class BadSigCallable:
        @property
        def __signature__(self) -> Any:
            raise ValueError("uninspectable signature")

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("not called")

    class ValueErrorProvider:
        chat = BadSigCallable()

    assert agent_mod._supports_on_delta(TypeErrorProvider()) is False  # type: ignore[arg-type]
    assert agent_mod._supports_on_delta(ValueErrorProvider()) is False  # type: ignore[arg-type]

    # 2. acceptUpdates gate closes after return/exception; empty deltas do NOT emit or block retry.
    captured_late_cb: list[Callable[[StreamDelta], None]] = []

    class EmptyThenRetryProvider:
        name = "empty_retry"

        def __init__(self) -> None:
            self.calls = 0

        def chat(
            self,
            system: str,
            messages: list[Message],
            tools: list[dict[str, Any]],
            *,
            cancel: threading.Event | None = None,
            on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
            on_delta: Callable[[StreamDelta], None] | None = None,
        ) -> LLMResponse:
            self.calls += 1
            assert on_delta is not None
            captured_late_cb.append(on_delta)
            if self.calls == 1:
                # Empty delta has no payload -> must NOT lock retry or emit llm_delta.
                on_delta(StreamDelta(kind="text", text=""))
                raise ProviderRequestError(503, True, "transient before real tokens")
            on_delta(StreamDelta(kind="thinking", text="ponder"))
            on_delta(StreamDelta(kind="text", text="hello "))
            on_delta(StreamDelta(kind="tool_call_start", tool_call_id="c1", tool_name="bash"))
            return LLMResponse(message=Message(role="assistant", content="hello world"))

    trace = RecordingTrace()
    events: list[AgentEvent] = []
    agent = AgentLoop(
        provider=EmptyThenRetryProvider(),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "stream"),
        profile=_make_profile(),
        system_prompt="SYS",
        trace=trace,
        on_event=events.append,
        retry_base_delay_s=0.0,
        retry_max_delay_s=0.0,
    )
    res = agent.run("go")
    assert res.status == "completed"
    # Retried cleanly after empty delta and transient error.
    assert any(e.type == "retry" for e in events)
    delta_events = [e for e in events if e.type == "llm_delta"]
    assert [e.data for e in delta_events] == [
        {"kind": "thinking", "text": "ponder", "tool_call_id": None, "tool_name": None},
        {"kind": "text", "text": "hello ", "tool_call_id": None, "tool_name": None},
        {
            "kind": "tool_call_start",
            "text": "",
            "tool_call_id": "c1",
            "tool_name": "bash",
        },
    ]
    # Pure JSON dicts only (no StreamDelta object) and ZERO llm_delta inside TraceSink.
    assert all(isinstance(e.data, dict) for e in delta_events)
    assert not any(e.type == "llm_delta" for e in trace.events)

    # Late callback invocation after return is blocked by acceptingUpdates gate.
    captured_late_cb[-1](StreamDelta(kind="text", text="stale late chunk"))
    assert len([e for e in events if e.type == "llm_delta"]) == 3

    # 3. Once a payload delta is emitted, retryable errors must NOT silently retry.
    class MidStreamFailProvider:
        name = "mid_fail"

        def __init__(self) -> None:
            self.calls = 0

        def chat(
            self,
            system: str,
            messages: list[Message],
            tools: list[dict[str, Any]],
            *,
            cancel: threading.Event | None = None,
            on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
            on_delta: Callable[[StreamDelta], None] | None = None,
        ) -> LLMResponse:
            self.calls += 1
            assert on_delta is not None
            on_delta(StreamDelta(kind="text", text="partial "))
            captured_late_cb.append(on_delta)
            raise RateLimitError(0.0, "mid-stream drop")

    mid_provider = MidStreamFailProvider()
    mid_events: list[AgentEvent] = []
    mid_agent = AgentLoop(
        provider=mid_provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "midfail"),
        profile=_make_profile(),
        system_prompt="SYS",
        on_event=mid_events.append,
        retry_base_delay_s=0.0,
        retry_max_delay_s=0.0,
    )
    mid_res = mid_agent.run("go")
    assert mid_res.status == "error"
    assert mid_provider.calls == 1
    assert not any(e.type == "retry" for e in mid_events)
    # Gate also closed after exception.
    captured_late_cb[-1](StreamDelta(kind="text", text="after exception"))
    assert len([e for e in mid_events if e.type == "llm_delta"]) == 1


def test_replace_history_validates_commits_last_good_and_resets_prompt_tokens(
    tmp_path: Path,
) -> None:
    class _CorruptableStore(RecordingStore):
        def __init__(self) -> None:
            super().__init__()
            self.corrupt_load = False

        def load(self) -> list[dict[str, Any]]:
            if self.corrupt_load:
                raise InvalidTranscriptError("corrupt on disk")
            return super().load()

        def apply_replacement(self, new_items: list[dict[str, Any]]) -> None:
            self.corrupt_load = False
            super().apply_replacement(new_items)

    store = _CorruptableStore()
    trace = RecordingTrace()
    agent = AgentLoop(
        provider=FakeProvider(
            [
                LLMResponse(
                    message=Message(role="assistant", content="first"),
                    usage=Usage(prompt_tokens=1500, completion_tokens=10, total_tokens=1510),
                )
            ]
        ),
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path, "rh"),
        profile=_make_profile(),
        system_prompt="SYS",
        store=store,
        trace=trace,
    )
    res = agent.run("turn 1")
    assert res.status == "completed"
    assert agent.last_prompt_tokens == 1500

    # Invalid replacement fails cleanly before touching store or last_prompt_tokens.
    with pytest.raises(InvalidTranscriptError):
        agent.replace_history(["not-a-dict"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="reason"):
        agent.replace_history([], reason="   ")
    assert agent.last_prompt_tokens == 1500
    assert len(agent.store.load()) == 2

    # Replace succeeds even when store.load() currently raises InvalidTranscriptError.
    store.corrupt_load = True
    agent.replace_history(
        [{"role": "user", "content": "clean"}],
        reason="rewind",
        meta={"checkpoint_id": "cp-0001"},
    )
    assert agent.last_prompt_tokens == 0
    assert agent.store.load() == [{"role": "user", "content": "clean"}]
    assert store.ops[-2:] == ["apply_replacement", "commit_good"]
    store.append([{"role": "assistant", "content": "transient"}])
    assert store.rollback_to_last_good() is True
    assert agent.store.load() == [{"role": "user", "content": "clean"}]
    assert trace.edits[-1][0] == "rewind"
    assert trace.edits[-1][1] == []
    assert trace.edits[-1][2] == [{"role": "user", "content": "clean"}]
    assert trace.edits[-1][3] == {"checkpoint_id": "cp-0001"}


def _status_response(text: str, usage: Usage | None = None) -> LLMResponse:
    return LLMResponse(
        message=Message(role="assistant", content=text),
        usage=usage if usage is not None else Usage(prompt_tokens=100, completion_tokens=10),
    )


def test_status_line_cumulative_usage_and_elapsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deterministic clock: every monotonic() call advances 1.5s, so run start and the
    # request-time read are exactly 1.5s apart in each single-request run.
    clock = [1000.0]

    def fake_monotonic() -> float:
        clock[0] += 1.5
        return clock[0]

    monkeypatch.setattr(agent_mod.time, "monotonic", fake_monotonic)
    provider = FakeProvider(
        [
            _status_response(
                "a1",
                Usage(
                    prompt_tokens=2_500,
                    completion_tokens=50,
                    total_tokens=2_550,
                    cached_tokens=1_000,
                ),
            ),
            _status_response("a2"),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(enable_status_line=True, max_turns=10),
        system_prompt="SYS",
        context_window=10_000,
    )
    agent.run("q1")
    # First request: no active-context tokens yet and no cumulative spend; elapsed present.
    assert provider.calls[0]["messages"][-1].content == "q1\n[status: turn=1/10 | elapsed=1.5s]"

    agent.run("q2")
    # turn resets per run; tokens reflects last prompt; cum aggregates session usage.
    assert provider.calls[1]["messages"][-1].content == (
        "q2\n[status: turn=1/10 | tokens=2.5k/10.0k"
        " | cum=2.5k in/50 out/1.0k cached | elapsed=1.5s]"
    )
    assert "cost=" not in (provider.calls[1]["messages"][-1].content or "")
    # Wire-only invariant: nothing persisted into the store.
    assert all("[status:" not in str(item.get("content", "")) for item in agent.store.load())


def test_status_line_turn_and_elapsed_advance_within_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]

    def fake_monotonic() -> float:
        clock[0] += 2.0
        return clock[0]

    monkeypatch.setattr(agent_mod.time, "monotonic", fake_monotonic)
    tc = ToolCall(id="c1", name="read_file", arguments={})
    provider = FakeProvider(
        [
            LLMResponse(message=Message(role="assistant", content=None, tool_calls=[tc])),
            _status_response("done"),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=FakeTools(),
        tool_ctx=_make_ctx(tmp_path),
        profile=_make_profile(enable_status_line=True, max_turns=2),
        system_prompt="SYS",
    )
    res = agent.run("go")
    assert res.status == "completed"
    assert res.turns == 2
    assert provider.calls[0]["messages"][-1].content == "go\n[status: turn=1/2 | elapsed=2.0s]"
    # Step 2 rides on the tool result; elapsed keeps growing within the same run.
    assert (provider.calls[1]["messages"][-1].content or "").endswith(
        "[status: turn=2/2 | elapsed=4.0s]"
    )
