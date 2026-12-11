"""Core Protocol interfaces (Stage 1 subset)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Protocol, runtime_checkable

from lingagent.core.types import HookDecision, ShellRunResult, ToolResult


@runtime_checkable
class Tool(Protocol):
    """Protocol implemented by every built-in or plugin tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    max_output_chars: int | None

    def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult: ...


@runtime_checkable
class ToolHook(Protocol):
    """Lifecycle hook called before and after tool execution."""

    def before_tool(
        self, name: str, args: dict[str, Any], ctx: Any
    ) -> HookDecision: ...

    def after_tool(
        self, name: str, args: dict[str, Any], result: ToolResult, ctx: Any
    ) -> None: ...


@runtime_checkable
class ToolDispatcher(Protocol):
    """Protocol for exporting tool specs and dispatching tool invocations."""

    def specs(self, enabled: list[str]) -> list[dict[str, Any]]: ...

    def dispatch(
        self, name: str, args: dict[str, Any], ctx: Any
    ) -> ToolResult: ...


@runtime_checkable
class ShellBackend(Protocol):
    """Cross-platform shell execution backend protocol."""

    os_name: str

    def run(
        self,
        command: str,
        *,
        cwd: Path,
        output_file: Path,
        timeout_s: int,
        cancel: threading.Event | None = None,
        redact_env_keys: set[str] | None = None,
    ) -> ShellRunResult: ...
