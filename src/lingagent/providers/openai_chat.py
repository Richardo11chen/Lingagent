"""OpenAI Chat Completions provider: vendor isolation and 5-way error normalization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
import math
import re
import threading
import time
from typing import Any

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
    Usage,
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


@dataclass(frozen=True)
class Pricing:
    """Per-million-token prices for local cost estimation (USD)."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("input_per_mtok", "output_per_mtok", "cached_input_per_mtok"):
            value = getattr(self, field_name)
            if value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Pricing.{field_name} must be a finite number >= 0 or None")


class OpenAIChatProvider:
    """Synchronous OpenAI-compatible Chat Completions adapter.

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
        pricing: Pricing | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must be a non-empty string")
        if not model:
            raise ValueError("model must be a non-empty string")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be a finite number > 0, got {timeout_s}")
        self.name = name
        self._vendor = vendor if vendor is not None else name
        self._model = model
        self._pricing = pricing
        self._client = httpx.Client(
            base_url=base_url, timeout=timeout_s, transport=transport
        )
        self._api_key = api_key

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
    ) -> LLMResponse:
        # Honest cancel boundary: checked before sending; an in-flight synchronous
        # post is not interruptible (streaming in Stage 4 resolves that).
        if cancel is not None and cancel.is_set():
            raise CancelledError("Provider request cancelled before sending")
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}]
            + [msg.to_dict(vendor=self._vendor) for msg in messages],
        }
        if tools:
            body["tools"] = tools
        if on_wire_request is not None:
            try:
                on_wire_request(body, "messages")
            except Exception:
                # Tracing failures must never break the real request.
                pass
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
        usage = _parse_usage(data.get("usage"), self._pricing)
        return LLMResponse(
            message=message,
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model"),
            raw_response=data,
        )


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

    Usage is accounting side-channel; one malformed field must not discard an
    otherwise valid response. Cost is stricter (see _parse_usage).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value) or value < 0:
        return 0
    return int(value)


def _parse_usage(raw: Any, pricing: Pricing | None) -> Usage:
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
    reported_cost = raw.get("cost")  # e.g. OpenRouter includes it in the response
    # NaN/negative cost would poison the loop's budget ledger (NaN comparisons
    # are always False, silently disabling max_cost_usd), so reject strictly.
    if (
        isinstance(reported_cost, (int, float))
        and not isinstance(reported_cost, bool)
        and math.isfinite(reported_cost)
        and reported_cost >= 0
    ):
        usage.cost_usd = float(reported_cost)
    elif pricing is not None:
        cached_price = (
            pricing.cached_input_per_mtok
            if pricing.cached_input_per_mtok is not None
            else pricing.input_per_mtok
        )
        fresh_tokens = max(usage.prompt_tokens - usage.cached_tokens, 0)
        usage.cost_usd = (
            fresh_tokens * pricing.input_per_mtok
            + usage.cached_tokens * cached_price
            + usage.completion_tokens * pricing.output_per_mtok
        ) / 1_000_000
    return usage
