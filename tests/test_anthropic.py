"""Offline tests for lingagent.providers.anthropic using httpx.MockTransport (phase 1: sync)."""

from __future__ import annotations

from collections.abc import Callable
import json
import threading
from typing import Any

import httpx
import pytest

from lingagent.core.protocols import Provider
from lingagent.core.types import (
    AuthError,
    CancelledError,
    ContextOverflowError,
    InvalidTranscriptError,
    Message,
    ProviderRequestError,
    RateLimitError,
    ToolCall,
)
from lingagent.providers import AnthropicProvider, default_provider_registry

Handler = Callable[[httpx.Request], httpx.Response]


def _provider(handler: Handler, **kwargs: Any) -> AnthropicProvider:
    defaults: dict[str, Any] = {
        "api_key": "sk-ant-test",
        "model": "claude-test",
        "base_url": "https://proxy.test/v1",
    }
    defaults.update(kwargs)
    return AnthropicProvider(transport=httpx.MockTransport(handler), **defaults)


def _ok_response(
    content: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    stop_reason: str = "end_turn",
) -> httpx.Response:
    body: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "stop_reason": stop_reason,
        "model": "claude-test",
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _text_response(text: str) -> httpx.Response:
    return _ok_response([{"type": "text", "text": text}])


def _error_response(status: int, message: str, err_type: str = "", **kwargs: Any) -> httpx.Response:
    return httpx.Response(
        status, json={"type": "error", "error": {"type": err_type, "message": message}}, **kwargs
    )


def _chat(provider: AnthropicProvider, messages: list[Message] | None = None) -> Any:
    return provider.chat("SYS", messages or [Message(role="user", content="hi")], [])


# --- happy path & request shape ---


def test_success_text_response_and_protocol_conformance() -> None:
    provider = _provider(lambda req: _text_response("hello"))
    typed: Provider = provider
    assert isinstance(typed, Provider)
    result = _chat(provider)
    assert result.message.role == "assistant"
    assert result.message.content == "hello"
    assert result.finish_reason == "end_turn"
    assert result.model == "claude-test"
    assert result.raw_response is not None


def test_request_shape_headers_path_and_top_level_system() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    _chat(provider)
    req = seen[0]
    # base_url already carries /v1; the path must not double it.
    assert req.url.path == "/v1/messages"
    assert req.headers["x-api-key"] == "sk-ant-test"
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(req.content)
    assert body["system"] == "SYS"
    assert body["max_tokens"] == 8192
    assert body["model"] == "claude-test"
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert "stream" not in body


def test_wire_callback_receives_body_and_failure_is_swallowed() -> None:
    seen: list[dict[str, Any]] = []

    def on_wire(body: dict[str, Any], key: str) -> None:
        seen.append(body)
        assert key == "messages"

    provider = _provider(lambda req: _text_response("ok"))
    _chat_with_wire(provider, on_wire)
    assert seen and seen[0]["system"] == "SYS"

    def broken_wire(body: dict[str, Any], key: str) -> None:
        raise RuntimeError("trace down")

    result = _chat_with_wire(provider, broken_wire)
    assert result.message.content == "ok"


def _chat_with_wire(provider: AnthropicProvider, on_wire: Any) -> Any:
    return provider.chat("SYS", [Message(role="user", content="hi")], [], on_wire_request=on_wire)


# --- usage mapping (hand-computed from the contract formula) ---


def test_usage_cache_mapping_formula() -> None:
    usage = {
        "input_tokens": 100,
        "cache_read_input_tokens": 40,
        "cache_creation_input_tokens": 10,
        "output_tokens": 20,
    }
    provider = _provider(lambda req: _ok_response([{"type": "text", "text": "x"}], usage))
    result = _chat(provider)
    # prompt = input + cache_read + cache_creation; cached = cache_read.
    assert result.usage.prompt_tokens == 150
    assert result.usage.cached_tokens == 40
    assert result.usage.completion_tokens == 20
    assert result.usage.total_tokens == 170


def test_usage_lenient_malformed_fields_parse_to_zero() -> None:
    usage = {
        "input_tokens": 100,
        "cache_read_input_tokens": "40",
        "cache_creation_input_tokens": float("nan"),
        "output_tokens": True,
    }
    body = {
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": usage,
    }
    # stdlib dumps emits NaN, exactly the malformed-upstream scenario under test.
    response = httpx.Response(200, content=json.dumps(body))
    provider = _provider(lambda req: response)
    result = _chat(provider)
    # Lenient contract: non-numeric/NaN/bool fields fall back to 0, valid ints survive.
    assert result.usage.prompt_tokens == 100
    assert result.usage.cached_tokens == 0
    assert result.usage.completion_tokens == 0
    assert result.usage.total_tokens == 100
    assert result.message.content == "ok"


def test_usage_missing_is_all_zero() -> None:
    provider = _provider(lambda req: _text_response("x"))
    result = _chat(provider)
    assert result.usage.prompt_tokens == 0
    assert result.usage.total_tokens == 0


# --- message conversion iron rules ---


def test_consecutive_user_and_tool_result_merge() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    messages = [
        Message(role="user", content="a"),
        Message(role="tool", content="out", tool_call_id="t1"),
        Message(role="user", content="b"),
        Message(role="assistant", content="mid"),
        Message(role="user", content="c"),
    ]
    _chat(provider, messages)
    converted = json.loads(seen[0].content)["messages"]
    assert len(converted) == 3
    assert converted[0]["role"] == "user"
    assert converted[0]["content"] == [
        {"type": "text", "text": "a"},
        {"type": "tool_result", "tool_use_id": "t1", "content": "out"},
        {"type": "text", "text": "b"},
    ]
    assert converted[1] == {"role": "assistant", "content": [{"type": "text", "text": "mid"}]}
    assert converted[2]["content"] == [{"type": "text", "text": "c"}]


def test_empty_text_filtered_and_placeholder_fallback() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    messages = [
        Message(role="user", content=""),
        Message(role="assistant", content=None),
        Message(role="user", content="real"),
    ]
    _chat(provider, messages)
    converted = json.loads(seen[0].content)["messages"]
    # Empty user and empty assistant turns get a semantic placeholder, never an empty block.
    assert converted[0]["content"] == [{"type": "text", "text": "(empty)"}]
    assert converted[1]["content"] == [{"type": "text", "text": "(empty)"}]
    assert converted[2]["content"] == [{"type": "text", "text": "real"}]


def test_assistant_tool_calls_become_tool_use_blocks() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    tc = ToolCall(id="t1", name="bash", arguments={"command": "ls"})
    messages = [
        Message(role="user", content="go"),
        Message(role="assistant", content=None, tool_calls=[tc]),
        Message(role="tool", content="done", tool_call_id="t1"),
    ]
    _chat(provider, messages)
    converted = json.loads(seen[0].content)["messages"]
    assert converted[1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}
    ]
    assert converted[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "done"}
    ]


def test_system_in_messages_raises_invalid_transcript() -> None:
    provider = _provider(lambda req: _text_response("ok"))
    with pytest.raises(InvalidTranscriptError, match="top-level system"):
        _chat(provider, [Message(role="system", content="intruder")])


def test_tool_message_missing_id_raises_invalid_transcript() -> None:
    provider = _provider(lambda req: _text_response("ok"))
    with pytest.raises(InvalidTranscriptError, match="tool_call_id"):
        _chat(provider, [Message(role="tool", content="out")])


def test_tools_schema_conversion() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    schema = {"type": "object", "properties": {"command": {"type": "string"}}}
    tools = [
        {
            "type": "function",
            "function": {"name": "bash", "description": "run", "parameters": schema},
        }
    ]
    provider.chat("SYS", [Message(role="user", content="hi")], tools)
    converted = json.loads(seen[0].content)["tools"]
    assert converted == [{"name": "bash", "description": "run", "input_schema": schema}]


# --- response parsing & self-healing ---


def test_tool_use_block_becomes_tool_call() -> None:
    content = [
        {"type": "text", "text": "running"},
        {"type": "tool_use", "id": "tu1", "name": "bash", "input": {"command": "ls"}},
    ]
    provider = _provider(lambda req: _ok_response(content, stop_reason="tool_use"))
    result = _chat(provider)
    assert result.message.content == "running"
    assert result.message.tool_calls is not None
    tc = result.message.tool_calls[0]
    assert tc.id == "tu1"
    assert tc.name == "bash"
    assert tc.arguments == {"command": "ls"}
    assert tc.parse_error is None


def test_malformed_tool_input_parse_error_self_heals() -> None:
    content = [{"type": "tool_use", "id": "tu1", "name": "bash", "input": 42}]
    provider = _provider(lambda req: _ok_response(content, stop_reason="tool_use"))
    result = _chat(provider)
    assert result.message.tool_calls is not None
    tc = result.message.tool_calls[0]
    assert tc.parse_error is not None
    assert tc.arguments == {}
    assert result.message.content is None


def test_empty_tool_input_is_empty_object() -> None:
    content = [{"type": "tool_use", "id": "tu1", "name": "noop", "input": None}]
    provider = _provider(lambda req: _ok_response(content, stop_reason="tool_use"))
    result = _chat(provider)
    assert result.message.tool_calls is not None
    tc = result.message.tool_calls[0]
    assert tc.arguments == {}
    assert tc.parse_error is None


def test_thinking_blocks_stored_with_vendor_tag() -> None:
    thinking = {"type": "thinking", "thinking": "hmm", "signature": "sig"}
    redacted = {"type": "redacted_thinking", "data": "enc"}
    content = [thinking, redacted, {"type": "text", "text": "answer"}]
    provider = _provider(lambda req: _ok_response(content))
    result = _chat(provider)
    assert result.message.content == "answer"
    assert result.message.raw_extra["_vendor"] == "anthropic"
    assert result.message.raw_extra["thinking_blocks"] == [thinking, redacted]


def test_custom_vendor_tag() -> None:
    content = [
        {"type": "thinking", "thinking": "x", "signature": "s"},
        {"type": "text", "text": "a"},
    ]
    provider = _provider(lambda req: _ok_response(content), vendor="anthropic-proxy")
    result = _chat(provider)
    assert result.message.raw_extra["_vendor"] == "anthropic-proxy"


# --- error normalization ---


def test_error_translation_matrix() -> None:
    cases: list[tuple[httpx.Response, type[Exception], bool | None]] = [
        (_error_response(401, "bad key", "authentication_error"), AuthError, None),
        (_error_response(403, "forbidden", "permission_error"), AuthError, None),
        (
            _error_response(429, "slow down", "rate_limit_error", headers={"Retry-After": "2.5"}),
            RateLimitError,
            None,
        ),
        (_error_response(413, "too big", "request_too_large"), ContextOverflowError, None),
        (_error_response(529, "overloaded", "overloaded_error"), ProviderRequestError, True),
        (_error_response(500, "boom", "api_error"), ProviderRequestError, True),
        (
            _error_response(400, "prompt is too long: 300000 tokens", "invalid_request_error"),
            ContextOverflowError,
            None,
        ),
        (
            _error_response(400, "unexpected role in messages[1]", "invalid_request_error"),
            InvalidTranscriptError,
            None,
        ),
        (
            _error_response(400, "something else", "invalid_request_error"),
            ProviderRequestError,
            False,
        ),
        (_error_response(404, "no model", "not_found_error"), ProviderRequestError, False),
    ]
    for response, exc_type, retryable in cases:
        provider = _provider(lambda req, r=response: r)
        with pytest.raises(exc_type) as exc_info:
            _chat(provider)
        if retryable is not None:
            assert isinstance(exc_info.value, ProviderRequestError)
            assert exc_info.value.retryable is retryable
    # RateLimitError carries the parsed Retry-After.
    provider = _provider(
        lambda req: _error_response(429, "x", "rate_limit_error", headers={"Retry-After": "2.5"})
    )
    with pytest.raises(RateLimitError) as exc_info:
        _chat(provider)
    assert exc_info.value.retry_after == 2.5


def test_network_and_timeout_errors_are_retryable() -> None:
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    provider = _provider(timeout_handler)
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is True


def test_non_json_response_is_non_retryable() -> None:
    provider = _provider(lambda req: httpx.Response(200, content=b"not json"))
    with pytest.raises(ProviderRequestError, match="not valid JSON") as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is False


def test_malformed_response_missing_content() -> None:
    provider = _provider(lambda req: httpx.Response(200, json={"role": "assistant"}))
    with pytest.raises(ProviderRequestError, match="missing content"):
        _chat(provider)


# --- construction, cancel, lifecycle, registry ---


def test_constructor_validation_fail_fast() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return _text_response("ok")

    with pytest.raises(ValueError, match="api_key"):
        _provider(handler, api_key="")
    with pytest.raises(ValueError, match="model"):
        _provider(handler, model="")
    with pytest.raises(ValueError, match="base_url"):
        _provider(handler, base_url="ftp://x")
    for bad_timeout in (0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _provider(handler, timeout_s=bad_timeout)
    for bad_max_tokens in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_tokens"):
            _provider(handler, max_tokens=bad_max_tokens)
    with pytest.raises(ValueError, match="stream"):
        _provider(handler, stream="yes")


def test_cancel_before_send_never_hits_network() -> None:
    calls: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        provider.chat("SYS", [Message(role="user", content="hi")], [], cancel=cancel)
    assert calls == []


def test_close_and_context_manager() -> None:
    with _provider(lambda req: _text_response("ok")) as provider:
        assert _chat(provider).message.content == "ok"
    assert provider._client.is_closed


def test_registry_anthropic_preset() -> None:
    registry = default_provider_registry()
    assert "anthropic" in registry.names()
    provider = registry.create("anthropic", api_key="k", model="m")
    assert isinstance(provider, AnthropicProvider)
    assert provider.name == "anthropic"
    provider.close()
