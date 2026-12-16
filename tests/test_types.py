"""Unit tests for lingagent.core.types and lingagent.core.protocols."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import threading
from typing import Any, Literal

import pytest

from lingagent.core.protocols import (
    ContextStrategy,
    Provider,
    ShellBackend,
    Tool,
    ToolContext,
    ToolDispatcher,
    ToolHook,
    TraceSink,
    TranscriptStore,
)
from lingagent.core.types import (
    MIN_TOOL_OUTPUT_MAX_CHARS,
    AgentEvent,
    AgentRunResult,
    AuthError,
    CancelledError,
    CompactionResult,
    ContextOverflowError,
    HookDecision,
    InvalidTranscriptError,
    LingAgentError,
    LLMResponse,
    Message,
    Profile,
    ProviderError,
    ProviderRequestError,
    RateLimitError,
    ShellRunResult,
    StreamDelta,
    ToolCall,
    ToolResult,
    Usage,
    require_finite_float,
    require_int,
)


def test_tool_call_round_trip_and_raw_arguments() -> None:
    raw_json = '{"path":  "a.py", "offset": 1}'
    data = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read_file", "arguments": raw_json},
    }
    tc = ToolCall.from_dict(data)
    assert tc.id == "call_1"
    assert tc.name == "read_file"
    assert tc.arguments == {"path": "a.py", "offset": 1}
    assert tc.raw_arguments == raw_json
    assert tc.parse_error is None

    serialized = tc.to_dict()
    assert serialized == data
    assert "parse_error" not in serialized

    tc_dict = ToolCall.from_dict(
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "bash", "arguments": {"command": "echo hi"}},
        }
    )
    assert tc_dict.arguments == {"command": "echo hi"}
    assert tc_dict.raw_arguments is None
    assert tc_dict.parse_error is None
    assert json.loads(tc_dict.to_dict()["function"]["arguments"]) == {"command": "echo hi"}


def test_tool_call_parse_errors_and_empty_arguments() -> None:
    empty_tc = ToolCall.from_dict(
        {
            "id": "call_empty",
            "type": "function",
            "function": {"name": "ping", "arguments": "   "},
        }
    )
    assert empty_tc.arguments == {}
    assert empty_tc.raw_arguments == "   "
    assert empty_tc.parse_error is None

    bad_json = ToolCall.from_dict(
        {
            "id": "call_bad",
            "type": "function",
            "function": {"name": "edit_file", "arguments": "{broken"},
        }
    )
    assert bad_json.arguments == {}
    assert bad_json.raw_arguments == "{broken"
    assert bad_json.parse_error is not None
    assert "Invalid JSON" in bad_json.parse_error
    dumped = bad_json.to_dict()
    assert "parse_error" not in dumped
    assert dumped["function"]["arguments"] == "{broken"

    non_obj = ToolCall.from_dict(
        {
            "id": "call_list",
            "type": "function",
            "function": {"name": "read_file", "arguments": "[1, 2, 3]"},
        }
    )
    assert non_obj.arguments == {}
    assert non_obj.parse_error is not None
    assert "JSON object" in non_obj.parse_error
    assert "parse_error" not in non_obj.to_dict()

    wrong_type = ToolCall.from_dict(
        {
            "id": "call_int",
            "type": "function",
            "function": {"name": "read_file", "arguments": 123},
        }
    )
    assert wrong_type.arguments == {}
    assert wrong_type.parse_error is not None
    assert "Unexpected arguments type" in wrong_type.parse_error


def test_message_openai_chat_round_trip() -> None:
    sys_msg = Message(role="system", content="You are helpful.")
    assert Message.from_dict(sys_msg.to_dict()) == sys_msg

    user_msg = Message(role="user", content="Hi")
    assert Message.from_dict(user_msg.to_dict()) == user_msg

    assistant_text = Message(role="assistant", content="Working on it.")
    assert Message.from_dict(assistant_text.to_dict()) == assistant_text

    tc = ToolCall(
        id="call_abc",
        name="read_file",
        arguments={"path": "README.md"},
        raw_arguments='{"path": "README.md"}',
    )
    assistant_tool = Message(role="assistant", content=None, tool_calls=[tc])
    wire = assistant_tool.to_dict()
    assert wire == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "README.md"}'},
            }
        ],
    }
    assert Message.from_dict(wire) == assistant_tool

    tool_msg = Message(role="tool", content="file contents", tool_call_id="call_abc")
    tool_wire = tool_msg.to_dict()
    assert tool_wire == {
        "role": "tool",
        "content": "file contents",
        "tool_call_id": "call_abc",
    }
    assert Message.from_dict(tool_wire) == tool_msg

    # Empty tool_calls list normalizes to None so round-trip stays identical
    empty_tc_msg = Message.from_dict({"role": "assistant", "content": "hi", "tool_calls": []})
    assert empty_tc_msg.tool_calls is None
    assert "tool_calls" not in empty_tc_msg.to_dict()
    assert Message.from_dict(empty_tc_msg.to_dict()) == empty_tc_msg


def test_message_from_dict_validation() -> None:
    with pytest.raises(ValueError, match="role"):
        Message.from_dict({"content": "missing role"})

    with pytest.raises(ValueError, match="role"):
        Message.from_dict({"role": "hacker", "content": "bad role"})

    with pytest.raises(ValueError, match="content"):
        Message.from_dict({"role": "user", "content": [{"type": "text", "text": "multimodal"}]})

    with pytest.raises(ValueError, match="content"):
        Message.from_dict({"role": "user", "content": 123})

    with pytest.raises(ValueError, match="tool_calls"):
        Message.from_dict({"role": "assistant", "content": None, "tool_calls": "bad"})

    with pytest.raises(ValueError, match="tool_calls"):
        Message.from_dict({"role": "assistant", "content": None, "tool_calls": [1]})

    with pytest.raises(ValueError, match="tool_call_id"):
        Message.from_dict({"role": "tool", "content": "ok", "tool_call_id": 42})

    with pytest.raises(ValueError, match="raw_extra"):
        Message.from_dict({"role": "user", "content": "ok", "raw_extra": ["bad"]})


def test_message_raw_extra_vendor_isolation() -> None:
    msg = Message(
        role="assistant",
        content="answer",
        raw_extra={
            "_vendor": "deepseek",
            "reasoning_content": "step-by-step",
            "role": "should_not_override",
        },
    )

    disk_dict = msg.to_dict()
    assert "raw_extra" in disk_dict
    assert disk_dict["raw_extra"]["_vendor"] == "deepseek"
    assert disk_dict["raw_extra"]["reasoning_content"] == "step-by-step"

    deepseek_wire = msg.to_dict(vendor="deepseek")
    assert deepseek_wire["role"] == "assistant"
    assert deepseek_wire["reasoning_content"] == "step-by-step"
    assert "_vendor" not in deepseek_wire
    assert "raw_extra" not in deepseek_wire

    openai_wire = msg.to_dict(vendor="openai")
    assert "reasoning_content" not in openai_wire
    assert "_vendor" not in openai_wire
    assert "raw_extra" not in openai_wire

    parsed = Message.from_dict(
        {
            "role": "assistant",
            "content": "ok",
            "reasoning_content": "thought",
            "raw_extra": {"_vendor": "deepseek"},
        }
    )
    assert parsed.raw_extra == {"_vendor": "deepseek", "reasoning_content": "thought"}


def test_other_models_and_profile_defaults() -> None:
    usage = Usage(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        cached_tokens=4,
    )
    assert usage.cached_tokens == 4

    resp = LLMResponse(
        message=Message(role="assistant", content="done"),
        usage=usage,
        finish_reason="stop",
        model="gpt-test",
    )
    assert resp.finish_reason == "stop"

    ev = AgentEvent(type="turn_start", data={"turn": 1}, turn=1)
    assert ev.timestamp > 0

    decision = HookDecision()
    assert decision.allow is True
    assert decision.reason is None
    assert decision.modified_args is None

    res = ToolResult(content="ok")
    assert res.is_error is False
    assert res.output_file is None

    shell_res = ShellRunResult(
        exit_code=0,
        output_file=Path("out.log"),
        output_preview="ok",
    )
    assert shell_res.timed_out is False
    assert shell_res.cancelled is False

    profile = Profile(
        name="assisted",
        prompt_name="assisted.md",
        enabled_tools=["read_file", "write_file", "edit_file", "bash"],
    )
    assert MIN_TOOL_OUTPUT_MAX_CHARS == 1_000
    assert profile.context_strategy == "pass_through"
    assert profile.expose_transcript_path is False
    assert profile.enable_status_line is True
    assert profile.max_turns == 100
    assert profile.tool_output_max_chars == 40_000
    assert profile.allow_outside_workdir is False
    assert profile.bash_max_timeout_s == 600

    freehand = Profile(
        name="freehand",
        prompt_name="freehand.md",
        enabled_tools=["bash"],
        bash_max_timeout_s=None,
    )
    assert freehand.bash_max_timeout_s is None

    compact_res = CompactionResult(new_items=[{"role": "system", "content": "s"}], kind="micro")
    assert compact_res.before_tokens == 0
    assert compact_res.after_tokens == 0
    assert compact_res.archived_path is None
    assert compact_res.usage is None

    run_res = AgentRunResult(status="completed", final_text="ok", turns=2)
    assert run_res.status == "completed"
    assert run_res.final_text == "ok"
    assert run_res.turns == 2
    assert run_res.usage == Usage()
    assert run_res.error is None


def test_profile_validation_fail_fast() -> None:
    base = {"name": "assisted", "prompt_name": "assisted.md", "enabled_tools": ["bash"]}

    for bad_chars in (0, -1, 999, True, 1000.5):
        with pytest.raises(ValueError, match="tool_output_max_chars"):
            Profile(**base, tool_output_max_chars=bad_chars)  # type: ignore[arg-type]

    for bad_turns in (0, -5, True, 1.5):
        with pytest.raises(ValueError, match="max_turns"):
            Profile(**base, max_turns=bad_turns)  # type: ignore[arg-type]

    for bad_timeout in (0, -10, True, 1.5):
        with pytest.raises(ValueError, match="bash_max_timeout_s"):
            Profile(**base, bash_max_timeout_s=bad_timeout)  # type: ignore[arg-type]

    min_profile = Profile(**base, tool_output_max_chars=1_000, bash_max_timeout_s=1)
    assert min_profile.tool_output_max_chars == 1_000
    assert min_profile.bash_max_timeout_s == 1


def test_require_int_and_require_finite_float() -> None:
    assert require_int(0, "n") == 0
    assert require_int(-5, "n", min_value=-5, max_value=5) == -5
    assert require_int(10, "n", min_value=0, max_value=10) == 10

    for bad_int in (True, False, 1.0, 1.5, "1", None):
        with pytest.raises(ValueError, match="n must be an int"):
            require_int(bad_int, "n")
    with pytest.raises(ValueError, match="n must be >= 1"):
        require_int(0, "n", min_value=1)
    with pytest.raises(ValueError, match="n must be <= 5"):
        require_int(6, "n", max_value=5)

    val = require_finite_float(3, "x", min_value=0.0, max_value=3.0)
    assert isinstance(val, float) and val == 3.0
    assert require_finite_float(0.0, "x", min_value=0.0) == 0.0

    for bad_float in (
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1.5",
        None,
        10**400,
    ):
        with pytest.raises(ValueError, match="x must be a finite number"):
            require_finite_float(bad_float, "x")
    with pytest.raises(ValueError, match="x must be >= 0.5"):
        require_finite_float(0.4, "x", min_value=0.5)
    with pytest.raises(ValueError, match="x must be <= 2.5"):
        require_finite_float(2.6, "x", max_value=2.5)


def test_rate_limit_error_sanitizes_retry_after() -> None:
    assert RateLimitError(None, "rl").retry_after is None
    zero = RateLimitError(0, "rl")
    assert isinstance(zero.retry_after, float) and zero.retry_after == 0.0
    two = RateLimitError(2, "rl")
    assert isinstance(two.retry_after, float) and two.retry_after == 2.0
    frac = RateLimitError(2.5, "rl")
    assert isinstance(frac.retry_after, float) and frac.retry_after == 2.5

    for bad in (True, False, float("nan"), float("inf"), float("-inf"), -1, -0.01, "5"):
        err = RateLimitError(bad, "rl")  # type: ignore[arg-type]
        assert err.retry_after is None
        assert err.message == "rl"


def test_exception_hierarchy() -> None:
    cancel_err = CancelledError("cancelled")
    assert isinstance(cancel_err, LingAgentError)
    assert not isinstance(cancel_err, ProviderError)

    rl = RateLimitError(retry_after=2.5, message="slow down")
    co = ContextOverflowError("too long")
    auth = AuthError("bad key")
    inv = InvalidTranscriptError("orphan tool_call")
    req = ProviderRequestError(status=503, retryable=True, message="unavailable")
    transport_req = ProviderRequestError(status=None, retryable=True, message="timeout")

    for err in (rl, co, auth, inv, req, transport_req):
        assert isinstance(err, ProviderError)
        assert isinstance(err, LingAgentError)

    assert rl.retry_after == 2.5
    assert rl.message == "slow down"
    assert co.message == "too long"
    assert auth.message == "bad key"
    assert inv.message == "orphan tool_call"
    assert req.status == 503
    assert req.retryable is True
    assert req.message == "unavailable"
    assert transport_req.status is None
    assert transport_req.retryable is True
    assert transport_req.message == "timeout"


def test_stage1_protocols_runtime_checkable() -> None:
    class DummyContext:
        workdir = Path(".")
        cancel: threading.Event | None = None
        api_key_env: str | None = None
        tool_output_max_chars = 40_000

        def check_read(self, raw_path: str | Path) -> Path:
            return Path(raw_path)

        def check_write(self, raw_path: str | Path) -> Path:
            return Path(raw_path)

        def next_output_path(self) -> Path:
            return Path("out.log")

        def note_file_state(self, path: Path) -> None:
            return None

        def file_state_status(self, path: Path) -> Literal["unseen", "fresh", "stale"]:
            return "fresh"

    class DummyTool:
        name = "dummy"
        description = "dummy tool"
        parameters: dict[str, Any] = {"type": "object", "properties": {}}
        max_output_chars: int | None = None

        def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
            return ToolResult(content="ok")

    class DummyHook:
        def before_tool(self, name: str, args: dict[str, Any], ctx: Any) -> HookDecision:
            return HookDecision()

        def after_tool(self, name: str, args: dict[str, Any], result: ToolResult, ctx: Any) -> None:
            return None

    class DummyDispatcher:
        def specs(self, enabled: list[str]) -> list[dict[str, Any]]:
            return []

        def dispatch(self, name: str, args: dict[str, Any], ctx: Any) -> ToolResult:
            return ToolResult(content="ok")

    class DummyShell:
        os_name = "linux"

        def run(
            self,
            command: str,
            *,
            cwd: Path,
            output_file: Path,
            timeout_s: int,
            cancel: threading.Event | None = None,
            redact_env_keys: set[str] | None = None,
        ) -> ShellRunResult:
            return ShellRunResult(exit_code=0, output_file=output_file, output_preview="")

    tool: Tool = DummyTool()
    hook: ToolHook = DummyHook()
    dispatcher: ToolDispatcher = DummyDispatcher()
    shell: ShellBackend = DummyShell()
    ctx: ToolContext = DummyContext()

    assert isinstance(tool, Tool)
    assert isinstance(hook, ToolHook)
    assert isinstance(dispatcher, ToolDispatcher)
    assert isinstance(shell, ShellBackend)
    assert isinstance(ctx, ToolContext)
    # Dummy implementations above keep ctx: Any on purpose — protocol parameter
    # contravariance means wider implementations still satisfy the tightened signature.


def test_stage2_and_stage3_protocols_runtime_checkable() -> None:
    class DummyProvider:
        name = "openai"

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
            return LLMResponse(message=Message(role="assistant", content="ok"))

    class DummyTraceSink:
        def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None:
            return None

        def on_response(self, response: LLMResponse) -> None:
            return None

        def on_edit(
            self,
            kind: str,
            before: list[dict[str, Any]],
            after: list[dict[str, Any]],
            meta: dict[str, Any] | None = None,
        ) -> None:
            return None

        def on_event(self, event: AgentEvent) -> None:
            return None

    class DummyTranscriptStore:
        def load(self) -> list[dict[str, Any]]:
            return []

        def repair_orphans(self) -> int:
            return 0

        def sync_external_edits(self) -> bool:
            return False

        def append(self, items: list[dict[str, Any]]) -> None:
            return None

        def commit_good(self) -> None:
            return None

        def rollback_to_last_good(self) -> bool:
            return False

        def apply_replacement(self, new_items: list[dict[str, Any]]) -> None:
            return None

    class DummyContextStrategy:
        name = "pass_through"

        def maybe_compact(
            self,
            items: list[dict[str, Any]],
            *,
            context_tokens: int,
            context_window: int | None,
            provider: Provider,
            force: bool = False,
            focus: str | None = None,
        ) -> CompactionResult | None:
            return None

    provider: Provider = DummyProvider()
    trace: TraceSink = DummyTraceSink()
    store: TranscriptStore = DummyTranscriptStore()
    strategy: ContextStrategy = DummyContextStrategy()

    assert isinstance(provider, Provider)
    assert isinstance(trace, TraceSink)
    assert isinstance(store, TranscriptStore)
    assert isinstance(strategy, ContextStrategy)


def test_stream_delta_payload_and_serialization() -> None:
    empty_text = StreamDelta(kind="text")
    assert empty_text.text == ""
    assert empty_text.tool_call_id is None
    assert empty_text.tool_name is None
    assert empty_text.has_payload() is False
    assert StreamDelta(kind="thinking", text="").has_payload() is False
    assert StreamDelta(kind="tool_call_args", text="").has_payload() is False

    with pytest.raises(FrozenInstanceError):
        empty_text.text = "mutated"  # type: ignore[misc]

    text_delta = StreamDelta(kind="text", text="hello")
    assert text_delta.has_payload() is True
    assert StreamDelta(kind="thinking", text="step 1").has_payload() is True
    assert StreamDelta(kind="tool_call_args", text='{"a":').has_payload() is True

    tc_start = StreamDelta(kind="tool_call_start", tool_call_id="call_1", tool_name="read_file")
    assert tc_start.has_payload() is True

    payload = tc_start.to_dict()
    assert payload == {
        "kind": "tool_call_start",
        "text": "",
        "tool_call_id": "call_1",
        "tool_name": "read_file",
    }
    assert json.loads(json.dumps(payload)) == payload
