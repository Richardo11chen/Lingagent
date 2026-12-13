"""Core Protocol interfaces (Stage 1 subset)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Protocol, runtime_checkable

from lingagent.core.types import HookDecision, ShellRunResult, ToolResult


@runtime_checkable
class ToolContext(Protocol):
    """Execution context consumed by tools (Stage 1 subset).

    Path guarding is exposed as methods (delegating to PathPolicy in the concrete
    implementation) so this module keeps depending only on core.types.
    """

    workdir: Path
    cancel: threading.Event | None
    api_key_env: str | None
    tool_output_max_chars: int

    def check_read(self, raw_path: str | Path) -> Path: ...

    def check_write(self, raw_path: str | Path) -> Path: ...

    def next_output_path(self) -> Path: ...


@runtime_checkable
class Tool(Protocol):
    """Protocol implemented by every built-in or plugin tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    max_output_chars: int | None

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


@runtime_checkable
class ToolHook(Protocol):
    """Lifecycle hook called before and after tool execution."""

    def before_tool(
        self, name: str, args: dict[str, Any], ctx: ToolContext
    ) -> HookDecision: ...

    def after_tool(
        self, name: str, args: dict[str, Any], result: ToolResult, ctx: ToolContext
    ) -> None: ...


@runtime_checkable
class ToolDispatcher(Protocol):
    """Protocol for exporting tool specs and dispatching tool invocations."""

    def specs(self, enabled: list[str]) -> list[dict[str, Any]]: ...

    def dispatch(
        self, name: str, args: dict[str, Any], ctx: ToolContext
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
