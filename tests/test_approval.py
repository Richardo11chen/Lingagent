"""Offline unit tests for permission gating (issue #60): ApprovalHook + CLI approval prompt."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

import lingagent
from lingagent.cli.approval import _key_to_approval, _summarize_args, make_confirm_fn
from lingagent.core.io import PathPolicy
from lingagent.core.types import CancelledError, ToolResult
import lingagent.tools
from lingagent.tools import Approval, ApprovalHook, ConfirmFn
from lingagent.tools.registry import ToolContext, ToolRegistry


class _StubTool:
    """Minimal Tool stub recording executions for dispatch integration tests."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.description = "stub tool for approval tests"
        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": [],
        }
        self.max_output_chars: int | None = None
        self.calls = 0

    def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
        self.calls += 1
        return ToolResult(content="executed")


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    workdir = tmp_path / "work"
    workdir.mkdir()
    output_dir = tmp_path / "outputs"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)
    return ToolContext(
        workdir=workdir, policy=policy, output_dir=output_dir, tool_output_max_chars=1000
    )


# --- public exports & mode validation ---


def test_permission_mode_public_exports() -> None:
    assert "PermissionMode" in lingagent.__all__
    assert hasattr(lingagent, "PermissionMode")
    assert "ApprovalHook" in lingagent.__all__
    assert hasattr(lingagent, "ApprovalHook")
    for name in ("Approval", "ApprovalHook", "ConfirmFn"):
        assert name in lingagent.tools.__all__


def test_constructor_and_setter_validation() -> None:
    with pytest.raises(ValueError, match="permission_mode"):
        ApprovalHook(mode="bogus")
    hook = ApprovalHook(mode="auto")
    assert hook.mode == "auto"
    with pytest.raises(ValueError, match="permission_mode"):
        hook.set_mode("bogus")
    assert hook.mode == "auto"  # invalid set never mutates
    hook.set_mode("turbo")
    assert hook.mode == "turbo"


# --- decision matrix ---


@pytest.mark.parametrize("mode", ["request-review", "auto", "turbo"])
@pytest.mark.parametrize(
    "tool_name", ["read_file", "write_file", "edit_file", "bash", "unknown_tool"]
)
@pytest.mark.parametrize("answer", ["approve", "deny", "always"])
def test_decision_matrix(mode: str, tool_name: str, answer: Approval, ctx: ToolContext) -> None:
    asks: list[tuple[str, dict[str, Any]]] = []

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        asks.append((name, args))
        return answer

    hook = ApprovalHook(mode=mode, confirm=confirm)
    decision = hook.before_tool(tool_name, {"path": "x"}, ctx)
    needs_ask = mode == "request-review" or (mode == "auto" and tool_name != "read_file")
    if not needs_ask:
        assert decision.allow
        assert asks == []  # turbo and auto read-only never prompt
        return
    assert asks == [(tool_name, {"path": "x"})]
    if answer == "deny":
        assert not decision.allow
        assert decision.reason
    else:
        assert decision.allow


def test_headless_deny_reason_and_readonly_pass(ctx: ToolContext) -> None:
    hook = ApprovalHook(mode="auto", confirm=None)
    assert hook.before_tool("read_file", {}, ctx).allow
    denied = hook.before_tool("bash", {"command": "rm x"}, ctx)
    assert not denied.allow
    assert denied.reason is not None
    assert "--mode turbo" in denied.reason
    assert "headless" in denied.reason
    review = ApprovalHook(mode="request-review", confirm=None)
    assert not review.before_tool("read_file", {}, ctx).allow


def test_always_session_memory_and_restart_forget(ctx: ToolContext) -> None:
    asks: list[str] = []

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        asks.append(name)
        return "always"

    hook = ApprovalHook(mode="auto", confirm=confirm)
    assert hook.before_tool("bash", {}, ctx).allow
    assert hook.before_tool("bash", {}, ctx).allow
    assert asks == ["bash"]  # second dispatch skipped the prompt
    # 'always' is per tool name: another tool still asks.
    assert hook.before_tool("write_file", {}, ctx).allow
    assert asks == ["bash", "write_file"]
    # A fresh instance (restart) forgets the session allowlist.
    fresh = ApprovalHook(mode="auto", confirm=confirm)
    assert fresh.before_tool("bash", {}, ctx).allow
    assert asks == ["bash", "write_file", "bash"]


def test_always_honored_in_request_review(ctx: ToolContext) -> None:
    asks: list[str] = []

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        asks.append(name)
        return "always"

    hook = ApprovalHook(mode="request-review", confirm=confirm)
    assert hook.before_tool("read_file", {}, ctx).allow
    assert hook.before_tool("read_file", {}, ctx).allow
    assert asks == ["read_file"]


def test_mode_switch_effective_next_dispatch(ctx: ToolContext) -> None:
    asks: list[str] = []

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        asks.append(name)
        return "approve"

    hook = ApprovalHook(mode="turbo", confirm=confirm)
    assert hook.before_tool("bash", {}, ctx).allow
    assert asks == []
    hook.set_mode("auto")
    assert hook.before_tool("bash", {}, ctx).allow
    assert asks == ["bash"]


def test_cancelled_error_propagates(ctx: ToolContext) -> None:
    def confirm(name: str, args: dict[str, Any]) -> Approval:
        raise CancelledError("Ctrl+C at prompt")

    hook = ApprovalHook(mode="auto", confirm=confirm)
    with pytest.raises(CancelledError):
        hook.before_tool("bash", {}, ctx)


# --- registry dispatch integration ---


def test_dispatch_denial_text_and_approval_execution(ctx: ToolContext) -> None:
    tool = _StubTool("bash")
    answers: list[Approval] = ["deny", "approve"]
    answer_iter = iter(answers)

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        return next(answer_iter)

    registry = ToolRegistry([tool], hooks=[ApprovalHook(mode="auto", confirm=confirm)])
    denied = registry.dispatch("bash", {}, ctx)
    assert denied.is_error
    assert "denied by hook" in denied.content
    assert "approval prompt" in denied.content
    assert tool.calls == 0
    approved = registry.dispatch("bash", {}, ctx)
    assert not approved.is_error
    assert approved.content == "executed"
    assert tool.calls == 1


def test_invalid_args_never_reach_approval(ctx: ToolContext) -> None:
    asks: list[str] = []

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        asks.append(name)
        return "approve"

    tool = _StubTool("bash")
    registry = ToolRegistry([tool], hooks=[ApprovalHook(mode="request-review", confirm=confirm)])
    result = registry.dispatch("bash", {"bogus": 1}, ctx)
    assert result.is_error
    assert "Unknown parameter" in result.content
    assert asks == []  # dispatch validates before hooks; no prompt on invalid args
    assert tool.calls == 0


# --- CLI approval prompt (pure mapping + injected reader) ---


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("\r", "approve"),
        ("\n", "approve"),
        ("\x1b", "deny"),
        ("a", "always"),
        ("A", "always"),
        ("x", None),
        ("", None),
    ],
)
def test_key_to_approval(key: str, expected: Approval | None) -> None:
    assert _key_to_approval(key) == expected


def test_key_to_approval_ctrl_c_raises() -> None:
    with pytest.raises(CancelledError):
        _key_to_approval("\x03")


def test_confirm_fn_prompt_echo_and_unknown_keys() -> None:
    keys = iter(["x", "\r"])
    err = io.StringIO()
    confirm: ConfirmFn = make_confirm_fn(err=err, key_reader=lambda: next(keys))
    assert confirm("bash", {"command": "echo hi"}) == "approve"
    text = err.getvalue()
    assert "[approval] bash: echo hi (Enter=approve Esc=deny a=always)" in text
    assert text.endswith("approve\n")


def test_confirm_fn_deny_echo() -> None:
    err = io.StringIO()
    confirm = make_confirm_fn(err=err, key_reader=lambda: "\x1b")
    assert confirm("write_file", {"path": "a.txt"}) == "deny"
    assert err.getvalue().endswith("deny\n")


def test_summarize_args_variants() -> None:
    assert _summarize_args("bash", {"command": "echo  hi\nthere"}) == "echo hi there"
    assert _summarize_args("write_file", {"path": "a.txt", "content": "secret"}) == "a.txt"
    assert _summarize_args("edit_file", {"path": "b.txt"}) == "b.txt"
    assert _summarize_args("mystery", {"k": "v"}) == '{"k": "v"}'
    summary = _summarize_args("bash", {"command": "x" * 200})
    assert len(summary) == 120
    assert summary.endswith("...")
