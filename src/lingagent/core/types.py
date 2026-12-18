"""Core data models, declarative profile, and protocol exceptions for lingagent."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Literal, cast

Role = Literal["system", "user", "assistant", "tool"]
RunStatus = Literal["completed", "max_turns", "cancelled", "error"]
StreamDeltaKind = Literal["text", "thinking", "tool_call_start", "tool_call_args"]
ThinkingEffort = Literal["off", "low", "medium", "high"]
PermissionMode = Literal["request-review", "auto", "turbo"]
MIN_TOOL_OUTPUT_MAX_CHARS: int = 1_000

_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_STANDARD_MESSAGE_KEYS: frozenset[str] = frozenset(
    {"role", "content", "tool_calls", "tool_call_id", "raw_extra"}
)


def require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that value is an int (excluding bool) within optional inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate that value is a finite real number (excluding bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return result


class LingAgentError(Exception):
    """Base exception for all lingagent errors."""


class CancelledError(LingAgentError):
    """Raised when an operation is cancelled via CancelToken."""


class ProviderError(LingAgentError):
    """Base exception for normalized LLM provider errors."""


class RateLimitError(ProviderError):
    """Raised when the provider throttles requests (HTTP 429)."""

    def __init__(self, retry_after: float | None, message: str = "") -> None:
        super().__init__(message)
        if retry_after is None:
            self.retry_after: float | None = None
        else:
            try:
                self.retry_after = require_finite_float(retry_after, "retry_after", min_value=0.0)
            except ValueError:
                self.retry_after = None
        self.message = message


class ContextOverflowError(ProviderError):
    """Raised when the prompt exceeds the model context window."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


class AuthError(ProviderError):
    """Raised when provider authentication or authorization fails."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


class InvalidTranscriptError(ProviderError):
    """Raised when the provider rejects the message transcript structure."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


class ProviderRequestError(ProviderError):
    """Raised for other HTTP or transport errors from a provider."""

    def __init__(self, status: int | None, retryable: bool, message: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.message = message


@dataclass
class ToolCall:
    """Normalized representation of a model tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None
    parse_error: str | None = None  # Memory-only marker; never emitted by to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to OpenAI Chat tool_call format without memory-only fields."""
        args_str = (
            self.raw_arguments
            if self.raw_arguments is not None
            else json.dumps(self.arguments, ensure_ascii=False)
        )
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": args_str,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        """Construct a ToolCall from an OpenAI Chat tool_call dictionary."""
        call_id = str(data.get("id", ""))
        fn = data.get("function")
        fn_dict: dict[str, Any] = fn if isinstance(fn, dict) else {}
        name = str(fn_dict.get("name", ""))
        raw_args = fn_dict.get("arguments")

        arguments: dict[str, Any] = {}
        raw_arguments: str | None = None
        parse_error: str | None = None

        if isinstance(raw_args, dict):
            arguments = dict(raw_args)
        elif isinstance(raw_args, str):
            raw_arguments = raw_args
            if raw_args.strip() != "":
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    parse_error = f"Invalid JSON in tool arguments: {exc}"
                else:
                    if isinstance(parsed, dict):
                        arguments = parsed
                    else:
                        parse_error = (
                            f"Tool arguments must be a JSON object, got {type(parsed).__name__}"
                        )
        elif raw_args is not None:
            raw_arguments = str(raw_args)
            parse_error = f"Unexpected arguments type: {type(raw_args).__name__}"

        return cls(
            id=call_id,
            name=name,
            arguments=arguments,
            raw_arguments=raw_arguments,
            parse_error=parse_error,
        )


@dataclass
class ToolResult:
    """Result returned by a tool execution."""

    content: str
    is_error: bool = False
    output_file: Path | None = None


@dataclass
class ShellRunResult:
    """Low-level result returned by a ShellBackend execution."""

    exit_code: int | None
    output_file: Path
    output_preview: str
    timed_out: bool = False
    cancelled: bool = False
    output_limit_exceeded: bool = False
    elapsed_s: float = 0.0
    total_bytes: int = 0


@dataclass
class Message:
    """Single conversation message mapped 1:1 with OpenAI Chat message dicts."""

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    raw_extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, vendor: str | None = None) -> dict[str, Any]:
        """Serialize message for disk storage (vendor=None) or provider wire payload."""
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }
        if self.tool_calls:
            data["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.raw_extra:
            if vendor is None:
                data["raw_extra"] = dict(self.raw_extra)
            elif self.raw_extra.get("_vendor") == vendor:
                for key, value in self.raw_extra.items():
                    if key != "_vendor" and key not in _STANDARD_MESSAGE_KEYS:
                        data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Deserialize message from an OpenAI Chat message dict."""
        raw_role = data.get("role")
        if not isinstance(raw_role, str) or raw_role not in _VALID_ROLES:
            raise ValueError(f"Invalid message role: {raw_role!r}")
        role = cast(Role, raw_role)

        content = data.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError(f"Message content must be str or None, got {type(content).__name__}")

        raw_tool_calls = data.get("tool_calls")
        tool_calls: list[ToolCall] | None = None
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list) or not all(
                isinstance(tc, dict) for tc in raw_tool_calls
            ):
                raise ValueError("Message tool_calls must be a list of dicts or None")
            parsed_calls = [ToolCall.from_dict(tc) for tc in raw_tool_calls]
            tool_calls = parsed_calls or None

        raw_extra: dict[str, Any] = {}
        existing_extra = data.get("raw_extra")
        if existing_extra is not None and not isinstance(existing_extra, dict):
            raise ValueError(
                f"Message raw_extra must be a dict or None, got {type(existing_extra).__name__}"
            )
        if isinstance(existing_extra, dict):
            raw_extra.update(existing_extra)
        for key, value in data.items():
            if key not in _STANDARD_MESSAGE_KEYS:
                raw_extra[key] = value

        raw_tc_id = data.get("tool_call_id")
        if raw_tc_id is not None and not isinstance(raw_tc_id, str):
            raise ValueError(
                f"Message tool_call_id must be str or None, got {type(raw_tc_id).__name__}"
            )

        return cls(
            role=role,
            content=content,
            tool_calls=tool_calls,
            tool_call_id=raw_tc_id,
            raw_extra=raw_extra,
        )


@dataclass
class Usage:
    """Token accounting for a model response."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class LLMResponse:
    """Normalized response returned by a Provider."""

    message: Message
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    model: str | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(frozen=True)
class StreamDelta:
    """Single incremental streaming chunk emitted during Provider.chat()."""

    kind: StreamDeltaKind
    text: str = ""
    tool_call_id: str | None = None
    tool_name: str | None = None

    def has_payload(self) -> bool:
        """Return True when this delta carries user-visible or tool-call progress."""
        return self.text != "" or self.kind == "tool_call_start"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-serializable dict for AgentEvent.data."""
        return {
            "kind": self.kind,
            "text": self.text,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
        }


@dataclass
class AgentEvent:
    """Structured event emitted during an AgentLoop run."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)
    turn: int | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class HookDecision:
    """Decision returned by ToolHook.before_tool."""

    allow: bool = True
    reason: str | None = None
    modified_args: dict[str, Any] | None = None


@dataclass
class CompactionResult:
    """Result returned by a ContextStrategy compaction pass."""

    new_items: list[dict[str, Any]]
    kind: str  # "micro" | "summary" | "manual"
    before_tokens: int = 0
    after_tokens: int = 0
    archived_path: Path | None = None
    usage: Usage | None = None


@dataclass
class AgentRunResult:
    """Structured summary returned by AgentLoop.run()."""

    status: RunStatus
    final_text: str | None = None
    turns: int = 0
    usage: Usage = field(default_factory=Usage)
    error: str | None = None


@dataclass
class Profile:
    """Declarative orthogonal configuration driving AgentLoop behavior."""

    name: str
    prompt_name: str
    enabled_tools: list[str]
    context_strategy: str = "pass_through"
    expose_transcript_path: bool = False
    enable_status_line: bool = True
    max_turns: int = 100
    tool_output_max_chars: int = 40_000
    allow_outside_workdir: bool = False
    bash_max_timeout_s: int | None = 600

    def __post_init__(self) -> None:
        self.tool_output_max_chars = require_int(
            self.tool_output_max_chars,
            "Profile.tool_output_max_chars",
            min_value=MIN_TOOL_OUTPUT_MAX_CHARS,
        )
        self.max_turns = require_int(self.max_turns, "Profile.max_turns", min_value=1)
        if self.bash_max_timeout_s is not None:
            self.bash_max_timeout_s = require_int(
                self.bash_max_timeout_s, "Profile.bash_max_timeout_s", min_value=1
            )
