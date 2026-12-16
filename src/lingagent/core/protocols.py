"""Core Protocol interfaces (Stage 1-4 kernel contracts)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any, Literal, Protocol, runtime_checkable

from lingagent.core.types import (
    AgentEvent,
    CompactionResult,
    HookDecision,
    LLMResponse,
    Message,
    ShellRunResult,
    StreamDelta,
    ToolResult,
)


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

    def note_file_state(self, path: Path) -> None: ...

    def file_state_status(self, path: Path) -> Literal["unseen", "fresh", "stale"]: ...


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

    def before_tool(self, name: str, args: dict[str, Any], ctx: ToolContext) -> HookDecision: ...

    def after_tool(
        self, name: str, args: dict[str, Any], result: ToolResult, ctx: ToolContext
    ) -> None: ...


@runtime_checkable
class ToolDispatcher(Protocol):
    """Protocol for exporting tool specs and dispatching tool invocations."""

    def specs(self, enabled: list[str]) -> list[dict[str, Any]]: ...

    def dispatch(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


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


@runtime_checkable
class Provider(Protocol):
    """Protocol implemented by every LLM provider adapter."""

    name: str

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        cancel: threading.Event | None = None,
        on_wire_request: Callable[[dict[str, Any], str], None] | None = None,
        on_delta: Callable[[StreamDelta], None] | None = None,
    ) -> LLMResponse: ...


@runtime_checkable
class TraceSink(Protocol):
    """Protocol for lossless wire tracing and event observation."""

    def on_wire_request(self, body: dict[str, Any], messages_key: str) -> None: ...

    def on_response(self, response: LLMResponse) -> None: ...

    def on_edit(
        self,
        kind: str,
        before: list[dict[str, Any]],
        after: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
    ) -> None: ...

    def on_event(self, event: AgentEvent) -> None: ...


@runtime_checkable
class TranscriptStore(Protocol):
    """Protocol for conversation history storage, hot-edit sync, and rollback."""

    def load(self) -> list[dict[str, Any]]: ...

    def repair_orphans(self) -> int: ...

    def sync_external_edits(self) -> bool: ...

    def append(self, items: list[dict[str, Any]]) -> None: ...

    def commit_good(self) -> None: ...

    def rollback_to_last_good(self) -> bool: ...

    def apply_replacement(self, new_items: list[dict[str, Any]]) -> None: ...


@runtime_checkable
class ContextStrategy(Protocol):
    """Protocol for automatic or manual context compaction strategies."""

    name: str

    def maybe_compact(
        self,
        items: list[dict[str, Any]],
        *,
        context_tokens: int,
        context_window: int | None,
        provider: Provider,
        force: bool = False,
        focus: str | None = None,
    ) -> CompactionResult | None: ...
