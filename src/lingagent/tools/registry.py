"""Tool registry, per-session execution context, and unified dispatch middleware."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Literal

from lingagent.core.io import PathPolicy, atomic_write_bytes, truncate_middle
from lingagent.core.protocols import Tool, ToolHook
from lingagent.core.protocols import ToolContext as CoreToolContext
from lingagent.core.types import MIN_TOOL_OUTPUT_MAX_CHARS, CancelledError, ToolResult

_JSON_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass
class ToolContext:
    """Per-session execution context handed to every tool.

    Structurally satisfies core.protocols.ToolContext; path guarding delegates to
    PathPolicy. The output counter lives on the instance (no module-level state)
    so multiple concurrent sessions never collide.
    """

    workdir: Path
    policy: PathPolicy
    output_dir: Path
    cancel: threading.Event | None = None
    api_key_env: str | None = None
    tool_output_max_chars: int = 40_000
    _output_counter: int = field(default=0, init=False, repr=False)
    _file_states: dict[Path, tuple[int, int]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.tool_output_max_chars, bool)
            or self.tool_output_max_chars < MIN_TOOL_OUTPUT_MAX_CHARS
        ):
            raise ValueError(
                f"ToolContext.tool_output_max_chars must be >= {MIN_TOOL_OUTPUT_MAX_CHARS}, "
                f"got {self.tool_output_max_chars}"
            )

    def check_read(self, raw_path: str | Path) -> Path:
        return self.policy.check_read(raw_path)

    def check_write(self, raw_path: str | Path) -> Path:
        return self.policy.check_write(raw_path)

    def next_output_path(self) -> Path:
        self._output_counter += 1
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir / f"output-{self._output_counter:04d}.log"

    def note_file_state(self, path: Path) -> None:
        """Record (mtime_ns, size) so later edits can detect external modifications."""
        key = path.resolve(strict=False)
        try:
            st = path.stat()
        except OSError:
            self._file_states.pop(key, None)
            return
        self._file_states[key] = (st.st_mtime_ns, st.st_size)

    def file_state_status(self, path: Path) -> Literal["unseen", "fresh", "stale"]:
        """Compare the current file stat against the last noted state."""
        recorded = self._file_states.get(path.resolve(strict=False))
        if recorded is None:
            return "unseen"
        try:
            st = path.stat()
        except OSError:
            return "stale"
        return "fresh" if (st.st_mtime_ns, st.st_size) == recorded else "stale"


def _validate_args(name: str, args: dict[str, Any], parameters: dict[str, Any]) -> str | None:
    """Minimal stdlib-only schema validation; return an error message or None."""
    props: dict[str, Any] = parameters.get("properties", {})
    for key in parameters.get("required", []):
        if key not in args:
            return f"Missing required parameter '{key}' for tool '{name}'."
    for key, value in args.items():
        if key not in props:
            allowed = ", ".join(sorted(props)) or "(none)"
            return f"Unknown parameter '{key}' for tool '{name}'. Allowed parameters: {allowed}."
        json_type = props[key].get("type")
        py_type = _JSON_TYPE_MAP.get(json_type)
        if py_type is None:
            continue
        # bool is a subclass of int in Python; never accept it for numeric types.
        if json_type in ("integer", "number") and isinstance(value, bool):
            return f"Parameter '{key}' of tool '{name}' must be {json_type}, got bool."
        if not isinstance(value, py_type):
            return (
                f"Parameter '{key}' of tool '{name}' must be {json_type}, "
                f"got {type(value).__name__}."
            )
    return None


class ToolRegistry:
    """Unified middleware: lookup, validation, hooks, error-to-text, truncation."""

    def __init__(self, tools: Iterable[Tool], hooks: Sequence[ToolHook] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            if tool.max_output_chars is not None and (
                isinstance(tool.max_output_chars, bool)
                or tool.max_output_chars < MIN_TOOL_OUTPUT_MAX_CHARS
            ):
                raise ValueError(
                    f"Tool '{tool.name}' max_output_chars must be >= {MIN_TOOL_OUTPUT_MAX_CHARS}, "
                    f"got {tool.max_output_chars}"
                )
            self._tools[tool.name] = tool
        self._hooks = tuple(hooks)

    def specs(self, enabled: list[str]) -> list[dict[str, Any]]:
        """Export OpenAI function specs; unknown names fail fast at assembly time."""
        unknown = [name for name in enabled if name not in self._tools]
        if unknown:
            raise ValueError(f"Unknown tools in enabled list: {unknown}")
        return [
            {
                "type": "function",
                "function": {
                    "name": self._tools[name].name,
                    "description": self._tools[name].description,
                    "parameters": self._tools[name].parameters,
                },
            }
            for name in enabled
        ]

    def dispatch(self, name: str, args: dict[str, Any], ctx: CoreToolContext) -> ToolResult:
        if ctx.cancel is not None and ctx.cancel.is_set():
            raise CancelledError(f"Cancelled before tool '{name}'")
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(sorted(self._tools)) or "(none)"
            return ToolResult(
                content=f"Unknown tool '{name}'. Available tools: {available}.", is_error=True
            )
        error = _validate_args(name, args, tool.parameters)
        if error is not None:
            return ToolResult(content=error, is_error=True)
        for hook in self._hooks:
            decision = hook.before_tool(name, args, ctx)
            if not decision.allow:
                reason = decision.reason or "no reason given"
                return ToolResult(
                    content=f"Tool call '{name}' denied by hook: {reason}", is_error=True
                )
            if decision.modified_args is not None:
                args = decision.modified_args
        try:
            result = tool.execute(args, ctx)
        except (CancelledError, KeyboardInterrupt):
            raise  # cancellation must propagate, never become error text
        except Exception as exc:
            result = ToolResult(
                content=f"Tool '{name}' failed: {type(exc).__name__}: {exc}", is_error=True
            )
        for hook in self._hooks:
            hook.after_tool(name, args, result, ctx)
        max_chars = (
            tool.max_output_chars
            if tool.max_output_chars is not None
            else ctx.tool_output_max_chars
        )
        if len(result.content) > max_chars:
            # Return a fresh ToolResult so hooks keep holding the untouched original.
            output_file = result.output_file
            if output_file is None:
                output_file = ctx.next_output_path()
                atomic_write_bytes(output_file, result.content.encode("utf-8"))
            return ToolResult(
                content=truncate_middle(result.content, max_chars, full_path=output_file),
                is_error=result.is_error,
                output_file=output_file,
            )
        return result
