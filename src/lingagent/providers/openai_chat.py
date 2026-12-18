"""OpenAI Chat Completions provider: vendor isolation and 5-way error normalization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC
from email.utils import parsedate_to_datetime
import json
import math
import re
import threading
import time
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
)

# 400/422 bodies carry either context-overflow or transcript-structure errors;
# classify by keyword, and let anything unrecognized fall through to a
# non-retryable ProviderRequestError rather than guess a recovery path.
_OVERFLOW_RE = re.compile(
    r"context_length_exceeded|context[_ ]length|maximum context|context window"
    r"|too many tokens|token limit|input too long|prompt is too long|string too long",
    re.IGNORECASE,
)
_TRANSCRIPT_RE = re.compile(
    r"tool_call_id|tool_calls|must be followed by|invalid message|message structure"
    r"|invalid role|orphan|messages\[\d+\]",
    re.IGNORECASE,
)
_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_THINKING_EFFORT_LEVELS: frozenset[str] = frozenset({"off", "low", "medium", "high"})


def _validate_thinking_effort(effort: str) -> str:
    """Validate a neutral thinking effort level; shared by both built-in providers."""
    if effort not in _THINKING_EFFORT_LEVELS:
        allowed = ", ".join(sorted(_THINKING_EFFORT_LEVELS))
        raise ValueError(f"thinking_effort must be one of {{{allowed}}}, got {effort!r}")
    return effort


_IGNORED_DELTA_KEYS: frozenset[str] = frozenset(
    {
        "role",
        "content",
        "tool_calls",
        "tool_call_id",
        "raw_extra",
        "function_call",
        "reasoning_content",
        "reasoning",
    }
)


@dataclass
class _ToolCallAcc:
    id: str = ""
    name: str = ""
    args_parts: list[str] = field(default_factory=list)
    started: bool = False


class OpenAIChatProvider:
    """OpenAI-compatible Chat Completions adapter (sync POST or SSE streaming).

    All HTTP failures are normalized to the five ProviderError subclasses so the
    agent loop never sees raw status codes. No module-level mutable state: each
    instance owns its httpx client and can run concurrently with other instances.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        name: str = "openai",
        vendor: str | None = None,
        timeout_s: float = 120.0,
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
        """Current thinking effort level; 'off' sends no reasoning parameter."""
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

    def __enter__(self) -> OpenAIChatProvider:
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
            "messages": [{"role": "system", "content": system}]
            + [msg.to_dict(vendor=self._vendor) for msg in messages],
        }
        if tools:
            body["tools"] = tools
        # off keeps the wire body byte-identical to pre-effort behavior; unsupported
        # models surface the vendor 400 through the normal ProviderError chain.
        if self._thinking_effort != "off":
            body["reasoning_effort"] = self._thinking_effort
        if self._stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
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
                "/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except httpx.TimeoutException as exc:
            raise ProviderRequestError(None, True, f"Request timed out: {exc}") from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
            raise ProviderRequestError(None, True, f"Network error: {exc}") from exc
        except httpx.HTTPError as exc:
            # Seal the boundary by base class: DecodingError, TooManyRedirects,
            # LocalProtocolError, ... must never escape the ProviderError contract.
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
        finish_reason: str | None = None
        raw_usage: dict[str, Any] | None = None
        role = "assistant"
        content_parts: list[str] = []
        raw_extra: dict[str, Any] = {}
        tool_accs: dict[int, _ToolCallAcc] = {}
        next_fallback_idx = 0
        saw_choice = False

        def handle_payload(payload: str) -> bool:
            nonlocal stream_id, stream_model, finish_reason, raw_usage
            nonlocal role, next_fallback_idx, saw_choice
            if payload.strip() == "[DONE]":
                return True
            try:
                chunk = json.loads(payload)
            except ValueError as exc:
                raise ProviderRequestError(
                    None, False, f"Streaming chunk is not valid JSON: {exc}"
                ) from exc
            if not isinstance(chunk, dict):
                raise ProviderRequestError(
                    None, False, "Malformed streaming chunk: expected JSON object"
                )
            if isinstance(chunk.get("error"), dict):
                raise _translate_stream_error(chunk["error"])

            if isinstance(chunk.get("id"), str):
                stream_id = chunk["id"]
            if isinstance(chunk.get("model"), str):
                stream_model = chunk["model"]
            usage_obj = chunk.get("usage")
            if isinstance(usage_obj, dict) and usage_obj:
                raw_usage = usage_obj

            choices = chunk.get("choices")
            if choices is None:
                return False
            if not isinstance(choices, list):
                raise ProviderRequestError(
                    None, False, "Malformed streaming chunk: choices must be a list"
                )
            if not choices:
                return False
            choice = choices[0]
            if not isinstance(choice, dict):
                raise ProviderRequestError(
                    None, False, "Malformed streaming chunk: choice must be an object"
                )
            saw_choice = True
            if choice.get("finish_reason") is not None:
                finish_reason = choice.get("finish_reason")

            delta = choice.get("delta")
            if not isinstance(delta, dict):
                return False

            delta_role = delta.get("role")
            if isinstance(delta_role, str) and delta_role:
                role = delta_role

            for thinking_key in ("reasoning_content", "reasoning"):
                piece = delta.get(thinking_key)
                if isinstance(piece, str) and piece:
                    raw_extra[thinking_key] = str(raw_extra.get(thinking_key, "")) + piece
                    if on_delta is not None:
                        on_delta(StreamDelta(kind="thinking", text=piece))

            for key, value in delta.items():
                if key in _IGNORED_DELTA_KEYS or value is None:
                    continue
                if isinstance(value, str):
                    if value:
                        raw_extra[key] = str(raw_extra.get(key, "")) + value
                else:
                    raw_extra[key] = value

            content_piece = delta.get("content")
            if isinstance(content_piece, str):
                content_parts.append(content_piece)
                if content_piece and on_delta is not None:
                    on_delta(StreamDelta(kind="text", text=content_piece))

            raw_tcs = delta.get("tool_calls")
            if isinstance(raw_tcs, list):
                for tc_delta in raw_tcs:
                    if not isinstance(tc_delta, dict):
                        continue
                    raw_idx = tc_delta.get("index")
                    if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0:
                        idx = raw_idx
                    else:
                        idx = next_fallback_idx
                    next_fallback_idx = max(next_fallback_idx, idx + 1)

                    acc = tool_accs.get(idx)
                    if acc is None:
                        acc = _ToolCallAcc()
                        tool_accs[idx] = acc

                    tc_id = tc_delta.get("id")
                    if isinstance(tc_id, str) and tc_id and not acc.id:
                        acc.id = tc_id

                    fn = tc_delta.get("function")
                    if isinstance(fn, dict):
                        fn_name = fn.get("name")
                        if isinstance(fn_name, str) and fn_name and not acc.name:
                            acc.name = fn_name
                        if acc.name and not acc.started:
                            acc.started = True
                            if on_delta is not None:
                                on_delta(
                                    StreamDelta(
                                        kind="tool_call_start",
                                        tool_call_id=acc.id or None,
                                        tool_name=acc.name or None,
                                    )
                                )
                        args_piece = fn.get("arguments")
                        if isinstance(args_piece, str) and args_piece:
                            if not acc.started:
                                acc.started = True
                                if on_delta is not None:
                                    on_delta(
                                        StreamDelta(
                                            kind="tool_call_start",
                                            tool_call_id=acc.id or None,
                                            tool_name=acc.name or None,
                                        )
                                    )
                            acc.args_parts.append(args_piece)
                            if on_delta is not None:
                                on_delta(
                                    StreamDelta(
                                        kind="tool_call_args",
                                        text=args_piece,
                                        tool_call_id=acc.id or None,
                                        tool_name=acc.name or None,
                                    )
                                )

            return False

        try:
            with self._client.stream(
                "POST",
                "/chat/completions",
                json=body,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "text/event-stream",
                },
            ) as response:
                if cancel is not None and cancel.is_set():
                    raise CancelledError("Provider stream cancelled")
                if response.status_code != 200:
                    response.read()
                    raise self._translate_error(response)

                data_lines: list[str] = []
                done = False
                for line in response.iter_lines():
                    if cancel is not None and cancel.is_set():
                        raise CancelledError("Provider stream cancelled")
                    if line == "":
                        if data_lines:
                            payload = "\n".join(data_lines)
                            data_lines.clear()
                            if handle_payload(payload):
                                done = True
                                break
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        value = line[5:]
                        if value.startswith(" "):
                            value = value[1:]
                        data_lines.append(value)

                if not done and data_lines:
                    payload = "\n".join(data_lines)
                    data_lines.clear()
                    handle_payload(payload)
        except httpx.TimeoutException as exc:
            raise ProviderRequestError(None, True, f"Request timed out: {exc}") from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
            raise ProviderRequestError(None, True, f"Network error: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(None, False, f"HTTP client error: {exc}") from exc

        if not saw_choice and not content_parts and not tool_accs:
            raise ProviderRequestError(
                None, False, "Malformed streaming response: no choices received"
            )
        if role not in _VALID_ROLES:
            raise ProviderRequestError(
                None, False, f"Malformed response message: Invalid message role: {role!r}"
            )

        tool_calls: list[ToolCall] | None = None
        if tool_accs:
            tool_calls = [
                ToolCall.from_dict(
                    {
                        "id": tool_accs[idx].id,
                        "type": "function",
                        "function": {
                            "name": tool_accs[idx].name,
                            "arguments": "".join(tool_accs[idx].args_parts),
                        },
                    }
                )
                for idx in sorted(tool_accs)
            ]

        content: str | None = "".join(content_parts) if content_parts else None
        if content == "" and tool_calls:
            content = None
        if raw_extra:
            raw_extra["_vendor"] = self._vendor

        message = Message(
            role=cast(Role, role),
            content=content,
            tool_calls=tool_calls,
            raw_extra=raw_extra,
        )
        usage = _parse_usage(raw_usage)
        compact_raw: dict[str, Any] = {
            "stream": True,
            "id": stream_id,
            "model": stream_model,
            "finish_reason": finish_reason,
            "usage": raw_usage,
        }
        return LLMResponse(
            message=message,
            usage=usage,
            finish_reason=finish_reason,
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
        code = str(error.get("code") or error.get("type") or "")
        message = str(error.get("message") or response.text[:200])
        haystack = f"{code} {message}"
        if status in (401, 403):
            return AuthError(message)
        if status == 429:
            return RateLimitError(_parse_retry_after(response.headers.get("Retry-After")), message)
        if status == 413 or (status in (400, 422) and _OVERFLOW_RE.search(haystack)):
            return ContextOverflowError(message)
        if status in (400, 422) and _TRANSCRIPT_RE.search(haystack):
            return InvalidTranscriptError(message)
        if status in (408, 409) or status >= 500:
            return ProviderRequestError(status, True, message)
        return ProviderRequestError(status, False, message)

    def _parse_response(self, data: Any) -> LLMResponse:
        if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
            raise ProviderRequestError(None, False, "Malformed response: missing choices list")
        choices = data["choices"]
        if not choices or not isinstance(choices[0], dict):
            raise ProviderRequestError(None, False, "Malformed response: empty choices")
        choice = choices[0]
        raw_message = choice.get("message")
        if not isinstance(raw_message, dict):
            raise ProviderRequestError(None, False, "Malformed response: missing message")
        try:
            message = Message.from_dict(raw_message)
        except ValueError as exc:
            raise ProviderRequestError(None, False, f"Malformed response message: {exc}") from exc
        if message.raw_extra:
            # Tag inbound vendor extras so disk keeps them but other vendors' wire
            # payloads never unpack them.
            message.raw_extra["_vendor"] = self._vendor
        usage = _parse_usage(data.get("usage"))
        return LLMResponse(
            message=message,
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model"),
            raw_response=data,
        )


def _translate_stream_error(error: dict[str, Any]) -> ProviderError:
    """Translate an in-stream SSE error payload into the 5 ProviderError subclasses."""
    raw_code = error.get("code")
    code = str(raw_code or error.get("type") or "")
    raw_msg = error.get("message")
    message = str(raw_msg) if raw_msg is not None else json.dumps(error, ensure_ascii=False)[:200]
    raw_status = error.get("status")
    status = (
        raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
    )
    if (
        status is None
        and isinstance(raw_code, int)
        and not isinstance(raw_code, bool)
        and 100 <= raw_code <= 599
    ):
        status = raw_code
    haystack = f"{code} {message}"

    if status in (401, 403):
        return AuthError(message)
    if status == 429:
        return RateLimitError(None, message)
    if status == 413:
        return ContextOverflowError(message)
    if status in (408, 409) or (status is not None and status >= 500):
        return ProviderRequestError(status, True, message)

    if status in (None, 400, 422):
        if _OVERFLOW_RE.search(haystack):
            return ContextOverflowError(message)
        if _TRANSCRIPT_RE.search(haystack):
            return InvalidTranscriptError(message)

    if status is None:
        if re.search(r"auth|api[_ ]key|unauthorized|forbidden", haystack, re.IGNORECASE):
            return AuthError(message)
        if re.search(r"rate[_ ]?limit|too many requests", haystack, re.IGNORECASE):
            return RateLimitError(None, message)
        if re.search(
            r"overloaded|server_error|internal_error|timeout|temporarily unavailable",
            haystack,
            re.IGNORECASE,
        ):
            return ProviderRequestError(None, True, message)

    return ProviderRequestError(status, False, message)


def _parse_retry_after(value: str | None) -> float | None:
    """Parse Retry-After as delta-seconds or HTTP-date; invalid/negative -> None."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            dt = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if dt.tzinfo is None:
            # Legacy tz-less formats (e.g. asctime) are GMT by HTTP spec.
            dt = dt.replace(tzinfo=UTC)
        seconds = dt.timestamp() - time.time()
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _safe_token_count(value: Any) -> int:
    """Lenient token parse: upstream fields may be strings/NaN/negative; fall back to 0.

    Usage is an accounting side-channel; one malformed field must not discard an
    otherwise valid response.
    """
    try:
        return int(require_finite_float(value, "token_count", min_value=0.0))
    except ValueError:
        return 0


def _parse_usage(raw: Any) -> Usage:
    if not isinstance(raw, dict):
        raw = {}
    usage = Usage(
        prompt_tokens=_safe_token_count(raw.get("prompt_tokens")),
        completion_tokens=_safe_token_count(raw.get("completion_tokens")),
        total_tokens=_safe_token_count(raw.get("total_tokens")),
    )
    if usage.total_tokens == 0:
        # Some compatible endpoints omit total_tokens.
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
    details = raw.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None:
        cached = raw.get("prompt_cache_hit_tokens")  # DeepSeek flavor
    usage.cached_tokens = min(_safe_token_count(cached), usage.prompt_tokens)
    return usage
