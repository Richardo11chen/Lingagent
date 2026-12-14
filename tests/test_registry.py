"""Unit tests for lingagent.tools.registry middleware and ToolContext."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import pytest

from lingagent.core.io import PathPolicy
from lingagent.core.protocols import ToolContext as CoreToolContext
from lingagent.core.protocols import ToolDispatcher
from lingagent.core.types import (
    MIN_TOOL_OUTPUT_MAX_CHARS,
    CancelledError,
    HookDecision,
    ToolResult,
)
from lingagent.tools.registry import ToolContext, ToolRegistry


class FakeTool:
    def __init__(
        self,
        name: str = "fake",
        result: ToolResult | None = None,
        exc: BaseException | None = None,
        max_output_chars: int | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = "fake tool for tests"
        self.parameters = parameters or {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }
        self.max_output_chars = max_output_chars
        self._result = result if result is not None else ToolResult(content="ok")
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
        self.calls.append(args)
        if self._exc is not None:
            raise self._exc
        return self._result


class RecordingHook:
    def __init__(self, decision: HookDecision | None = None) -> None:
        self.decision = decision or HookDecision()
        self.before: list[str] = []
        self.after: list[tuple[str, ToolResult]] = []

    def before_tool(self, name: str, args: dict[str, Any], ctx: Any) -> HookDecision:
        self.before.append(name)
        return self.decision

    def after_tool(
        self, name: str, args: dict[str, Any], result: ToolResult, ctx: Any
    ) -> None:
        self.after.append((name, result))


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    workdir = tmp_path / "work"
    workdir.mkdir()
    # Runtime dirs must be physically separated from workdir (PathPolicy invariant).
    output_dir = tmp_path / "outputs"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)
    return ToolContext(
        workdir=workdir, policy=policy, output_dir=output_dir, tool_output_max_chars=1000
    )


def test_protocol_conformance(ctx: ToolContext) -> None:
    registry = ToolRegistry([FakeTool()])
    core_ctx: CoreToolContext = ctx
    dispatcher: ToolDispatcher = registry
    assert isinstance(core_ctx, CoreToolContext)
    assert isinstance(dispatcher, ToolDispatcher)


def test_specs_shape_and_unknown_enabled(ctx: ToolContext) -> None:
    tool = FakeTool()
    registry = ToolRegistry([tool])
    specs = registry.specs(["fake"])
    assert specs == [
        {
            "type": "function",
            "function": {
                "name": "fake",
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
    ]
    with pytest.raises(ValueError, match="nope"):
        registry.specs(["nope"])


def test_duplicate_tool_name_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        ToolRegistry([FakeTool(), FakeTool()])


def test_unknown_tool_returns_error_text(ctx: ToolContext) -> None:
    registry = ToolRegistry([FakeTool()])
    result = registry.dispatch("missing", {}, ctx)
    assert result.is_error
    assert "Unknown tool 'missing'" in result.content
    assert "fake" in result.content


def test_validation_missing_required(ctx: ToolContext) -> None:
    registry = ToolRegistry([FakeTool()])
    result = registry.dispatch("fake", {}, ctx)
    assert result.is_error
    assert "Missing required parameter 'path'" in result.content


def test_validation_wrong_type_and_bool_as_number(ctx: ToolContext) -> None:
    params = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
        },
        "required": [],
    }
    registry = ToolRegistry([FakeTool(parameters=params)])
    assert registry.dispatch("fake", {"count": "3"}, ctx).is_error
    assert registry.dispatch("fake", {"count": 3.5}, ctx).is_error
    assert registry.dispatch("fake", {"count": True}, ctx).is_error
    assert registry.dispatch("fake", {"ratio": False}, ctx).is_error
    assert registry.dispatch("fake", {"flag": 1}, ctx).is_error
    ok = registry.dispatch("fake", {"count": 3, "ratio": 2, "flag": True}, ctx)
    assert not ok.is_error


def test_validation_rejects_undeclared_params(ctx: ToolContext) -> None:
    registry = ToolRegistry([FakeTool()])
    result = registry.dispatch("fake", {"path": "a.txt", "made_up": 1}, ctx)
    assert result.is_error
    assert "Unknown parameter 'made_up'" in result.content


def test_hook_deny_and_modify(ctx: ToolContext) -> None:
    deny = RecordingHook(HookDecision(allow=False, reason="dangerous"))
    registry = ToolRegistry([FakeTool()], hooks=[deny])
    result = registry.dispatch("fake", {"path": "a"}, ctx)
    assert result.is_error
    assert "denied by hook: dangerous" in result.content
    assert deny.after == []  # denied call never reaches after_tool

    modify = RecordingHook(HookDecision(modified_args={"path": "rewritten"}))
    tool = FakeTool()
    registry = ToolRegistry([tool], hooks=[modify])
    assert not registry.dispatch("fake", {"path": "a"}, ctx).is_error
    assert tool.calls == [{"path": "rewritten"}]


def test_exception_becomes_error_text_and_after_hook_still_runs(ctx: ToolContext) -> None:
    hook = RecordingHook()
    tool = FakeTool(exc=RuntimeError("boom"))
    registry = ToolRegistry([tool], hooks=[hook])
    result = registry.dispatch("fake", {"path": "a"}, ctx)
    assert result.is_error
    assert "RuntimeError: boom" in result.content
    assert hook.after and hook.after[0][1] is result


def test_cancellation_propagates(ctx: ToolContext) -> None:
    registry = ToolRegistry([FakeTool(exc=CancelledError("stop"))])
    with pytest.raises(CancelledError):
        registry.dispatch("fake", {"path": "a"}, ctx)

    registry = ToolRegistry([FakeTool(exc=KeyboardInterrupt())])
    with pytest.raises(KeyboardInterrupt):
        registry.dispatch("fake", {"path": "a"}, ctx)

    ctx.cancel = threading.Event()
    ctx.cancel.set()
    registry = ToolRegistry([FakeTool()])
    with pytest.raises(CancelledError):
        registry.dispatch("fake", {"path": "a"}, ctx)


def test_truncation_spills_once_with_full_output(ctx: ToolContext) -> None:
    content = "A" * 600 + "B" * 600 + "C" * 600
    registry = ToolRegistry([FakeTool(result=ToolResult(content=content))])
    result = registry.dispatch("fake", {"path": "a"}, ctx)
    assert len(result.content) <= 1000
    assert result.output_file is not None
    assert result.output_file.read_text(encoding="utf-8") == content
    assert result.output_file.as_posix() in result.content
    assert result.content.startswith("A")
    assert result.content.endswith("C")
    assert len(list(ctx.output_dir.iterdir())) == 1


def test_truncation_no_double_spill_when_output_file_preset(ctx: ToolContext) -> None:
    preset = ctx.output_dir / "preset.log"
    preset.parent.mkdir(parents=True, exist_ok=True)
    preset.write_text("full output", encoding="utf-8")
    content = "x" * 5000
    tool = FakeTool(result=ToolResult(content=content, output_file=preset))
    registry = ToolRegistry([tool])
    result = registry.dispatch("fake", {"path": "a"}, ctx)
    assert result.output_file == preset
    assert len(result.content) <= 1000
    assert preset.as_posix() in result.content
    assert list(ctx.output_dir.iterdir()) == [preset]  # no extra spill file


def test_tool_max_output_chars_overrides_ctx(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    output_dir = tmp_path / "outputs"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)
    large_ctx = ToolContext(
        workdir=workdir,
        policy=policy,
        output_dir=output_dir,
        tool_output_max_chars=2_000,
    )
    tool = FakeTool(
        result=ToolResult(content="y" * 1_500),
        max_output_chars=MIN_TOOL_OUTPUT_MAX_CHARS,
    )
    registry = ToolRegistry([tool])
    result = registry.dispatch("fake", {"path": "a"}, large_ctx)
    assert len(result.content) <= MIN_TOOL_OUTPUT_MAX_CHARS
    assert result.output_file is not None
    assert result.output_file.read_text(encoding="utf-8") == "y" * 1_500


def test_output_counter_is_per_instance(ctx: ToolContext, tmp_path: Path) -> None:
    first = ctx.next_output_path()
    second = ctx.next_output_path()
    assert first.name == "output-0001.log"
    assert second.name == "output-0002.log"

    other = ToolContext(
        workdir=ctx.workdir, policy=ctx.policy, output_dir=tmp_path / "other-outputs"
    )
    assert other.next_output_path().name == "output-0001.log"


def test_min_tool_output_max_chars_fail_fast(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    workdir.mkdir()
    output_dir = tmp_path / "outputs"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)

    for bad in (0, -1, MIN_TOOL_OUTPUT_MAX_CHARS - 1, True, 1000.5):
        with pytest.raises(ValueError, match="tool_output_max_chars"):
            ToolContext(
                workdir=workdir,
                policy=policy,
                output_dir=output_dir,
                tool_output_max_chars=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_output_chars"):
            ToolRegistry([FakeTool(max_output_chars=bad)])  # type: ignore[arg-type]

    ok_registry = ToolRegistry([FakeTool(max_output_chars=MIN_TOOL_OUTPUT_MAX_CHARS)])
    assert ok_registry is not None


def test_truncation_returns_new_result_and_hook_keeps_original(ctx: ToolContext) -> None:
    original = ToolResult(content="q" * 5000)
    hook = RecordingHook()
    registry = ToolRegistry([FakeTool(result=original)], hooks=[hook])
    result = registry.dispatch("fake", {"path": "a"}, ctx)
    assert result is not original
    assert original.content == "q" * 5000
    assert original.output_file is None
    assert hook.after[0][1] is original
    assert len(result.content) <= 1000


def test_file_fingerprints_are_per_instance(ctx: ToolContext) -> None:
    target = ctx.workdir / "a.txt"
    target.write_text("v1", encoding="utf-8")
    assert ctx.file_state_status(target) == "unseen"
    ctx.note_file_state(target)
    assert ctx.file_state_status(target) == "fresh"
    other = ToolContext(workdir=ctx.workdir, policy=ctx.policy, output_dir=ctx.output_dir)
    assert other.file_state_status(target) == "unseen"
    target.write_text("v2 changed", encoding="utf-8")
    assert ctx.file_state_status(target) == "stale"
    ctx.note_file_state(target)
    assert ctx.file_state_status(target) == "fresh"


def test_file_fingerprint_keys_are_normalized(ctx: ToolContext) -> None:
    target = ctx.workdir / "a.txt"
    target.write_text("v1", encoding="utf-8")
    (ctx.workdir / "sub").mkdir()
    ctx.note_file_state(ctx.workdir / "sub" / ".." / "a.txt")
    assert ctx.file_state_status(target) == "fresh"
