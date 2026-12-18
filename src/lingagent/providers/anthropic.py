"""Anthropic Messages provider: vendor isolation and 5-way error normalization."""

from __future__ import annotations

from collections.abc import Callable
import json
import re
import threading
from typing import Any, cast

import httpx

from lingagent.core.types import (
    AuthError,
    CancelledError,
    ContextOverflowError,
    InvalidTranscriptError,
    LLMResponse,
    Message,
    ProviderError,
    ProviderRequestError,
    RateLimitError,
    Role,
    StreamDelta,
    ToolCall,
    Usage,
    require_finite_float,
    require_int,
)
from lingagent.providers.openai_chat import (
    _parse_retry_after,
    _safe_token_count,
    _validate_thinking_effort,
)

_ANTHROPIC_VERSION = "2023-06-01"
# Neutral effort -> Anthropic thinking budget (vendor mapping stays in-provider).
_THINKING_BUDGET_TOKENS: dict[str, int] = {"low": 4096, "medium": 10240, "high": 24576}

# Anthropic 400 bodies carry either prompt-overflow or transcript-structure errors;
# classify by keyword and let anything unrecognized fall through to non-retryable.
# Position prefixes use dot notation (messages.1.content.0), not OpenAI-style
# brackets; wording comes from the official API errors page.
_OVERFLOW_RE = re.compile(
    r"prompt is too long|input too long|context[_ ]length|context window"
    r"|too many tokens|token limit|exceeds? the maximum",
    re.IGNORECASE,
)
_TRANSCRIPT_RE = re.compile(
    r"tool_use|tool_result|must be followed by|invalid message|message structure"
    r"|invalid role|unexpected role|orphan|messages\.\d+"
    r"|roles? must alternate|first message must use"
    r"|cannot be modified|bound to a different conversation"
    r"|assistant message prefill|must end with a user message",
    re.IGNORECASE,
)


class AnthropicProvider:
    """Anthropic Messages API adapter (sync POST or SSE streaming).

    All HTTP failures are normalized to the five ProviderError subclasses so the
    agent loop never sees raw status codes. No module-level mutable state: each
    instance owns its httpx client and can run concurrently with other instances.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.anthropic.com/v1",
        name: str = "anthropic",
        vendor: str | None = None,
        timeout_s: float = 120.0,
        max_tokens: int = 8192,
        stream: bool = False,
        thinking_effort: str = "off",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must be a non-empty string")
        if not model:
            raise ValueError("model must be a non-empty string")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        timeout = require_finite_float(timeout_s, "timeout_s")
        if timeout <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
        self._max_tokens = require_int(max_tokens, "max_tokens", min_value=1)
        if not isinstance(stream, bool):
            raise ValueError(f"stream must be a bool, got {stream!r}")
        self.name = name
        self._vendor = vendor if vendor is not None else name
        self._model = model
        self._stream = stream
        self._thinking_effort = _validate_thinking_effort(thinking_effort)
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
        self._api_key = api_key

    @property
    def stream(self) -> bool:
        """Whether this provider executes requests via SSE streaming."""
        return self._stream

    @property
    def thinking_effort(self) -> str:
        """Current thinking effort level; 'off' sends no thinking parameter."""
        return self._thinking_effort

    def set_thinking_effort(self, effort: str) -> None:
        """Switch thinking effort; takes effect on the next chat() request.

        Thread contract: a plain attribute assignment (atomic under the GIL),
        so a UI thread may call this while a worker thread is inside chat();
        the in-flight request keeps its original body. Invalid levels raise
        ValueError without changing the current state.
        """
        validated = _validate_thinking_effort(effort)
        self._thinking_effort = validated

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> AnthropicProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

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
        if cancel is not None and cancel.is_set():
            raise CancelledError("Provider request cancelled before sending")
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": _convert_messages(messages, vendor=self._vendor),
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = _convert_tools(tools)
        # off keeps the wire body byte-identical to pre-effort behavior. When
        # enabled, budget_tokens must stay below max_tokens, so bump max_tokens
        # internally (vendor detail never leaks past this provider).
        if self._thinking_effort != "off":
            budget = _THINKING_BUDGET_TOKENS[self._thinking_effort]
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            body["max_tokens"] = max(self._max_tokens, budget + 4096)
        if self._stream:
            body["stream"] = True
        if on_wire_request is not None:
            try:
                on_wire_request(body, "messages")
            except Exception:
                # Tracing failures must never break the real request.
                pass
        if self._stream:
            return self._chat_stream(body, cancel=cancel, on_delta=on_delta)
        try:
            response = self._client.post(
                "/messages",
                json=body,
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": _ANTHROPIC_VERSION,
                },
            )
        except httpx.TimeoutException as exc:
            raise ProviderRequestError(None, True, f"Request timed out: {exc}") from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
            raise ProviderRequestError(None, True, f"Network error: {exc}") from exc
        except httpx.HTTPError as exc:
            # Seal the boundary by base class so no raw httpx error escapes the contract.
            raise ProviderRequestError(None, False, f"HTTP client error: {exc}") from exc
        if response.status_code != 200:
            raise self._translate_error(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderRequestError(None, False, f"Response is not valid JSON: {exc}") from exc
        return self._parse_response(data)

    def _chat_stream(
        self,
        body: dict[str, Any],
        *,
        cancel: threading.Event | None,
        on_delta: Callable[[StreamDelta], None] | None,
    ) -> LLMResponse:
        stream_id: str | None = None
        stream_model: str | None = None
        stop_reason: str | None = None
        usage_acc: dict[str, Any] = {}
        saw_message = False
        blocks: dict[int, dict[str, Any]] = {}

        def merge_usage(raw: Any) -> None:
            # Two-phase usage: message_delta carries only output_tokens; never let a
            # partial dict zero the input/cache counts recorded at message_start.
            if isinstance(raw, dict):
                for key, value in raw.items():
                    if value is not None:
                        usage_acc[key] = value

        def handle_payload(payload: str, event_name: str | None) -> bool:
            nonlocal stream_id, stream_model, stop_reason, saw_message
            try:
                event = json.loads(payload)
            except ValueError as exc:
                raise ProviderRequestError(
                    None, False, f"Streaming chunk is not valid JSON: {exc}"
                ) from exc
            if not isinstance(event, dict):
                raise ProviderRequestError(
                    None, False, "Malformed streaming chunk: expected JSON object"
                )
            # Some compatible proxies omit the payload "type" and rely on the SSE
            # event: line; fall back to the tracked event name before dispatching.
            etype = event.get("type") or event_name
            if etype == "error":
                err = event.get("error")
                raise _translate_stream_error(err if isinstance(err, dict) else {})
            if etype == "message_start":
                msg = event.get("message")
                if isinstance(msg, dict):
                    saw_message = True
                    if isinstance(msg.get("id"), str):
                        stream_id = msg["id"]
                    if isinstance(msg.get("model"), str):
                        stream_model = msg["model"]
                    merge_usage(msg.get("usage"))
                return False
            if etype == "message_delta":
                delta = event.get("delta")
                if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                    stop_reason = delta["stop_reason"]
                merge_usage(event.get("usage"))
                return False
            if etype == "message_stop":
                return True
            if etype == "content_block_start":
                idx = event.get("index")
                block = event.get("content_block")
                if not isinstance(idx, int) or isinstance(idx, bool) or not isinstance(block, dict):
                    return False
                kind = block.get("type")
                if kind == "text":
                    # Some proxies seed a non-empty initial text in the start block.
                    initial = block.get("text")
                    parts = [initial] if isinstance(initial, str) and initial else []
                    blocks[idx] = {"kind": "text", "parts": parts}
                elif kind == "thinking":
                    initial_thinking = block.get("thinking")
                    thinking_parts = (
                        [initial_thinking]
                        if isinstance(initial_thinking, str) and initial_thinking
                        else []
                    )
                    initial_sig = block.get("signature")
                    blocks[idx] = {
                        "kind": "thinking",
                        "parts": thinking_parts,
                        "signature": initial_sig if isinstance(initial_sig, str) else "",
                    }
                elif kind == "redacted_thinking":
                    blocks[idx] = {"kind": "redacted", "block": dict(block)}
                elif kind == "tool_use":
                    # A proxy may deliver the full input in the start block instead
                    # of input_json_delta fragments; seed it so args are not lost.
                    initial_input = block.get("input")
                    seeded_args = (
                        [json.dumps(initial_input, ensure_ascii=False)]
                        if isinstance(initial_input, dict) and initial_input
                        else []
                    )
                    acc: dict[str, Any] = {
                        "kind": "tool",
                        "id": str(block.get("id") or ""),
                        "name": str(block.get("name") or ""),
                        "args_parts": seeded_args,
                        "started": False,
                    }
                    blocks[idx] = acc
                    if on_delta is not None and acc["name"]:
                        acc["started"] = True
                        on_delta(
                            StreamDelta(
                                kind="tool_call_start",
                                tool_call_id=acc["id"] or None,
                                tool_name=acc["name"] or None,
                            )
                        )
                return False
            if etype == "content_block_delta":
                idx = event.get("index")
                delta = event.get("delta")
                if not isinstance(idx, int) or isinstance(idx, bool) or not isinstance(delta, dict):
                    return False
                rec = blocks.get(idx)
                if rec is None:
                    return False
                dtype = delta.get("type")
                if dtype == "text_delta" and rec["kind"] == "text":
                    piece = delta.get("text")
                    if isinstance(piece, str) and piece:
                        rec["parts"].append(piece)
                        if on_delta is not None:
                            on_delta(StreamDelta(kind="text", text=piece))
                elif dtype == "thinking_delta" and rec["kind"] == "thinking":
                    piece = delta.get("thinking")
                    if isinstance(piece, str) and piece:
                        rec["parts"].append(piece)
                        if on_delta is not None:
                            on_delta(StreamDelta(kind="thinking", text=piece))
                elif dtype == "signature_delta" and rec["kind"] == "thinking":
                    sig = delta.get("signature")
                    if isinstance(sig, str):
                        # The standard API sends the signature as a single fragment and
                        # the official Python SDK replaces on each delta; += is equivalent
                        # there and also tolerates proxies that split it into fragments.
                        rec["signature"] += sig
                elif dtype == "input_json_delta" and rec["kind"] == "tool":
                    piece = delta.get("partial_json")
                    if isinstance(piece, str) and piece:
                        if not rec["started"]:
                            rec["started"] = True
                            if on_delta is not None:
                                on_delta(
                                    StreamDelta(
                                        kind="tool_call_start",
                                        tool_call_id=rec["id"] or None,
                                        tool_name=rec["name"] or None,
                                    )
                                )
                        rec["args_parts"].append(piece)
                        if on_delta is not None:
                            on_delta(
                                StreamDelta(
                                    kind="tool_call_args",
                                    text=piece,
                                    tool_call_id=rec["id"] or None,
                                    tool_name=rec["name"] or None,
                                )
                            )
                return False
            # ping / content_block_stop / unknown events carry no assembly state.
            return False

        try:
            with self._client.stream(
                "POST",
                "/messages",
                json=body,
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": _ANTHROPIC_VERSION,
                    "Accept": "text/event-stream",
                },
            ) as response:
                if cancel is not None and cancel.is_set():
                    raise CancelledError("Provider stream cancelled")
                if response.status_code != 200:
                    # Read the body before translating, else httpx raises ResponseNotRead.
                    response.read()
                    raise self._translate_error(response)

                data_lines: list[str] = []
                event_name: str | None = None
                done = False
                for line in response.iter_lines():
                    if cancel is not None and cancel.is_set():
                        raise CancelledError("Provider stream cancelled")
                    if line == "":
                        if data_lines:
                            payload = "\n".join(data_lines)
                            data_lines.clear()
                            if handle_payload(payload, event_name):
                                done = True
                                break
                        event_name = None
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        value = line[6:].strip()
                        event_name = value or None
                        continue
                    if line.startswith("data:"):
                        value = line[5:]
                        if value.startswith(" "):
                            value = value[1:]
                        data_lines.append(value)

                if not done and data_lines:
                    handle_payload("\n".join(data_lines), event_name)
        except httpx.TimeoutException as exc:
            raise ProviderRequestError(None, True, f"Request timed out: {exc}") from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
            raise ProviderRequestError(None, True, f"Network error: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(None, False, f"HTTP client error: {exc}") from exc

        if not saw_message and not blocks:
            raise ProviderRequestError(
                None, False, "Malformed streaming response: no message received"
            )

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking_blocks: list[dict[str, Any]] = []
        for idx in sorted(blocks):
            rec = blocks[idx]
            if rec["kind"] == "text":
                text = "".join(rec["parts"])
                if text:
                    content_parts.append(text)
            elif rec["kind"] == "thinking":
                thinking_blocks.append(
                    {
                        "type": "thinking",
                        "thinking": "".join(rec["parts"]),
                        "signature": rec["signature"],
                    }
                )
            elif rec["kind"] == "redacted":
                thinking_blocks.append(rec["block"])
            elif rec["kind"] == "tool":
                tool_calls.append(
                    ToolCall.from_dict(
                        {
                            "id": rec["id"],
                            "type": "function",
                            "function": {
                                "name": rec["name"],
                                "arguments": "".join(rec["args_parts"]),
                            },
                        }
                    )
                )
        raw_extra: dict[str, Any] = {}
        if thinking_blocks:
            raw_extra["thinking_blocks"] = thinking_blocks
            raw_extra["_vendor"] = self._vendor
        content: str | None = "".join(content_parts) if content_parts else None
        message = Message(
            role=cast(Role, "assistant"),
            content=content,
            tool_calls=tool_calls or None,
            raw_extra=raw_extra,
        )
        compact_raw: dict[str, Any] = {
            "stream": True,
            "id": stream_id,
            "model": stream_model,
            "stop_reason": stop_reason,
            "usage": usage_acc or None,
        }
        return LLMResponse(
            message=message,
            usage=_parse_usage(usage_acc),
            finish_reason=stop_reason,
            model=stream_model,
            raw_response=compact_raw,
        )

    def _translate_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            error = {}
        err_type = str(error.get("type") or "")
        message = str(error.get("message") or response.text[:200])
        haystack = f"{err_type} {message}"
        if status in (401, 403) or err_type in ("authentication_error", "permission_error"):
            return AuthError(message)
        if status == 429 or err_type == "rate_limit_error":
            return RateLimitError(_parse_retry_after(response.headers.get("Retry-After")), message)
        if status == 413 or err_type == "request_too_large":
            return ContextOverflowError(message)
        if status == 529 or err_type == "overloaded_error":
            return ProviderRequestError(status, True, message)
        if status in (408, 409) or status >= 500:
            return ProviderRequestError(status, True, message)
        if status in (400, 422):
            if _OVERFLOW_RE.search(haystack):
                return ContextOverflowError(message)
            if _TRANSCRIPT_RE.search(haystack):
                return InvalidTranscriptError(message)
        return ProviderRequestError(status, False, message)

    def _parse_response(self, data: Any) -> LLMResponse:
        if not isinstance(data, dict) or not isinstance(data.get("content"), list):
            raise ProviderRequestError(None, False, "Malformed response: missing content list")
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking_blocks: list[dict[str, Any]] = []
        for block in data["content"]:
            if not isinstance(block, dict):
                raise ProviderRequestError(
                    None, False, "Malformed response: content block must be an object"
                )
            kind = block.get("type")
            if kind == "text":
                text = block.get("text")
                if isinstance(text, str):
                    content_parts.append(text)
            elif kind == "tool_use":
                tool_calls.append(_tool_call_from_block(block))
            elif kind in ("thinking", "redacted_thinking"):
                thinking_blocks.append(block)
            # Unknown block types are kept out of content but preserved in raw_response.
        raw_extra: dict[str, Any] = {}
        if thinking_blocks:
            raw_extra["thinking_blocks"] = thinking_blocks
            raw_extra["_vendor"] = self._vendor
        content: str | None = "".join(content_parts) if content_parts else None
        if content == "" and tool_calls:
            content = None
        message = Message(
            role=cast(Role, "assistant"),
            content=content,
            tool_calls=tool_calls or None,
            raw_extra=raw_extra,
        )
        return LLMResponse(
            message=message,
            usage=_parse_usage(data.get("usage")),
            finish_reason=data.get("stop_reason"),
            model=data.get("model"),
            raw_response=data,
        )


def _translate_stream_error(error: dict[str, Any]) -> ProviderError:
    """Translate an in-stream Anthropic error event into the 5 ProviderError subclasses."""
    err_type = str(error.get("type") or "")
    raw_msg = error.get("message")
    message = str(raw_msg) if raw_msg is not None else json.dumps(error, ensure_ascii=False)[:200]
    if err_type in ("authentication_error", "permission_error"):
        return AuthError(message)
    if err_type == "rate_limit_error":
        return RateLimitError(None, message)
    if err_type == "request_too_large":
        return ContextOverflowError(message)
    if err_type == "overloaded_error":
        # Spec: in-stream overloaded_error carries the 529 semantics.
        return ProviderRequestError(529, True, message)
    if err_type == "api_error":
        return ProviderRequestError(None, True, message)
    if err_type == "invalid_request_error":
        if _OVERFLOW_RE.search(message):
            return ContextOverflowError(message)
        if _TRANSCRIPT_RE.search(message):
            return InvalidTranscriptError(message)
    return ProviderRequestError(None, False, message)


def _tool_call_from_block(block: dict[str, Any]) -> ToolCall:
    """Build a ToolCall from a tool_use block, reusing from_dict parse_error self-healing."""
    raw_input = block.get("input")
    arguments = json.dumps(raw_input, ensure_ascii=False) if raw_input is not None else ""
    return ToolCall.from_dict(
        {
            "id": block.get("id") or "",
            "type": "function",
            "function": {"name": block.get("name") or "", "arguments": arguments},
        }
    )


def _convert_messages(messages: list[Message], *, vendor: str) -> list[dict[str, Any]]:
    """Convert OpenAI-shaped Messages to Anthropic blocks, merging consecutive user turns."""
    converted: list[dict[str, Any]] = []
    pending_user: list[dict[str, Any]] | None = None

    def flush_user() -> None:
        nonlocal pending_user
        if pending_user is not None:
            # Anthropic rejects empty content; a turn with no visible blocks gets a
            # semantic placeholder instead of an API 400.
            blocks = pending_user or [{"type": "text", "text": "(empty)"}]
            converted.append({"role": "user", "content": blocks})
            pending_user = None

    for msg in messages:
        if msg.role == "system":
            raise InvalidTranscriptError(
                "System messages must not appear in the messages array; "
                "use the top-level system parameter."
            )
        if msg.role == "user":
            if pending_user is None:
                pending_user = []
            if msg.content:
                pending_user.append({"type": "text", "text": msg.content})
        elif msg.role == "tool":
            if pending_user is None:
                pending_user = []
            if not msg.tool_call_id:
                raise InvalidTranscriptError("Tool message is missing tool_call_id.")
            pending_user.append(
                {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content if msg.content else "(no output)",
                }
            )
        elif msg.role == "assistant":
            flush_user()
            blocks: list[dict[str, Any]] = []
            # Anthropic requires thinking blocks ahead of text/tool_use when present;
            # only unpack extras tagged with our own vendor (cross-vendor stays ignored).
            if msg.raw_extra.get("_vendor") == vendor:
                stored = msg.raw_extra.get("thinking_blocks")
                if isinstance(stored, list):
                    blocks.extend(dict(block) for block in stored if isinstance(block, dict))
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls or []:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            converted.append(
                {"role": "assistant", "content": blocks or [{"type": "text", "text": "(empty)"}]}
            )
    flush_user()
    return converted


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI function schemas to Anthropic {name, description, input_schema}."""
    converted: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if not isinstance(fn, dict):
            continue
        converted.append(
            {
                "name": fn.get("name") or "",
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def _parse_usage(raw: Any) -> Usage:
    """Map Anthropic two-phase usage fields to the cross-vendor token accounting.

    input_tokens excludes cache counts, so prompt_tokens must add both cache
    fields to keep compaction watermarks accurate.
    """
    if not isinstance(raw, dict):
        raw = {}
    input_tokens = _safe_token_count(raw.get("input_tokens"))
    cache_read = _safe_token_count(raw.get("cache_read_input_tokens"))
    cache_creation = _safe_token_count(raw.get("cache_creation_input_tokens"))
    completion = _safe_token_count(raw.get("output_tokens"))
    prompt = input_tokens + cache_read + cache_creation
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        cached_tokens=min(cache_read, prompt),
    )
