"""Offline tests for lingagent.providers.anthropic using httpx.MockTransport."""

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
    tc2 = ToolCall(id="t2", name="noop", arguments={})
    messages = [
        Message(role="user", content="go"),
        Message(role="assistant", content=None, tool_calls=[tc, tc2]),
        Message(role="tool", content="done", tool_call_id="t1"),
        Message(role="tool", content="", tool_call_id="t2"),
    ]
    _chat(provider, messages)
    converted = json.loads(seen[0].content)["messages"]
    assert converted[1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}},
        {"type": "tool_use", "id": "t2", "name": "noop", "input": {}},
    ]
    # An empty tool result gets the semantic placeholder, never an empty string.
    assert converted[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "done"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "(no output)"},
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


# --- thinking round-trip (phase 2) ---


def test_thinking_round_trip_orders_blocks_before_text_and_tool_use() -> None:
    thinking = {"type": "thinking", "thinking": "hmm", "signature": "sig"}
    redacted = {"type": "redacted_thinking", "data": "enc"}
    first = _provider(
        lambda req: _ok_response([thinking, redacted, {"type": "text", "text": "answer"}])
    )
    parsed = _chat(first)

    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    second = _provider(handler)
    tc = ToolCall(id="t1", name="bash", arguments={})
    follow_up = Message(
        role="assistant",
        content=parsed.message.content,
        tool_calls=[tc],
        raw_extra=parsed.message.raw_extra,
    )
    messages = [Message(role="user", content="go"), follow_up, Message(role="user", content="next")]
    _chat(second, messages)
    converted = json.loads(seen[0].content)["messages"]
    assistant_blocks = converted[1]["content"]
    # Thinking blocks verbatim and ahead of text/tool_use; signature/data untouched.
    assert assistant_blocks == [
        thinking,
        redacted,
        {"type": "text", "text": "answer"},
        {"type": "tool_use", "id": "t1", "name": "bash", "input": {}},
    ]


def test_cross_vendor_extras_never_unpacked() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    foreign = Message(
        role="assistant",
        content="text",
        raw_extra={
            "_vendor": "openai",
            "reasoning_content": "other vendor thought",
            "thinking_blocks": [{"type": "thinking", "thinking": "x", "signature": "s"}],
        },
    )
    _chat(provider, [Message(role="user", content="go"), foreign])
    converted = json.loads(seen[0].content)["messages"]
    assert converted[1]["content"] == [{"type": "text", "text": "text"}]


def test_thinking_only_assistant_turn_keeps_blocks_without_placeholder() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    thinking = {"type": "thinking", "thinking": "only thought", "signature": "s"}
    msg = Message(
        role="assistant",
        content=None,
        raw_extra={"_vendor": "anthropic", "thinking_blocks": [thinking]},
    )
    _chat(provider, [Message(role="user", content="go"), msg])
    converted = json.loads(seen[0].content)["messages"]
    assert converted[1]["content"] == [thinking]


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


def test_default_base_url_and_timeout_match_spec() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    # Every other test overrides base_url; the spec-pinned defaults need their
    # own value-level assertions (request URL proves the /v1 path alignment too).
    with AnthropicProvider(
        api_key="k", model="m", transport=httpx.MockTransport(handler)
    ) as provider:
        _chat(provider)
        assert str(seen[0].url) == "https://api.anthropic.com/v1/messages"
        assert provider._client.timeout == httpx.Timeout(120.0)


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


# --- SSE streaming (phase 3) ---


def _sse(*events: dict[str, Any]) -> bytes:
    parts = []
    for event in events:
        parts.append(f"event: {event.get('type', 'ping')}\ndata: {json.dumps(event)}\n\n")
    return "".join(parts).encode("utf-8")


def _stream_response(*events: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(*events))


def _message_start(
    input_tokens: int = 100, cache_read: int = 0, cache_creation: int = 0
) -> dict[str, Any]:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "model": "claude-test",
            "role": "assistant",
            "content": [],
            "usage": {
                "input_tokens": input_tokens,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_creation,
            },
        },
    }


def _text_block_events(text_pieces: list[str], index: int = 0) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        }
    ]
    for piece in text_pieces:
        events.append(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": piece},
            }
        )
    events.append({"type": "content_block_stop", "index": index})
    return events


def _message_end(stop_reason: str = "end_turn", output_tokens: int = 5) -> list[dict[str, Any]]:
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": output_tokens},
        },
        {"type": "message_stop"},
    ]


def test_stream_text_deltas_final_assembly_and_compact_raw() -> None:
    events = [_message_start(), *_text_block_events(["Hel", "lo"]), *_message_end()]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    deltas: list[Any] = []
    result = provider.chat("SYS", [Message(role="user", content="hi")], [], on_delta=deltas.append)
    assert result.message.content == "Hello"
    assert result.finish_reason == "end_turn"
    assert result.model == "claude-test"
    assert [d.kind for d in deltas] == ["text", "text"]
    assert [d.text for d in deltas] == ["Hel", "lo"]
    # raw_response keeps a slim summary, never the full SSE chunk list.
    assert result.raw_response == {
        "stream": True,
        "id": "msg_1",
        "model": "claude-test",
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 100,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens": 5,
        },
    }


def test_stream_two_phase_usage_not_zeroed_by_message_delta() -> None:
    events = [
        _message_start(input_tokens=100, cache_read=40, cache_creation=10),
        *_text_block_events(["x"]),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            # Explicit None fields must not zero the message_start counts.
            "usage": {
                "input_tokens": None,
                "cache_read_input_tokens": None,
                "output_tokens": 5,
            },
        },
        {"type": "message_stop"},
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    result = _chat(provider)
    # prompt = 100 + 40 + 10; message_delta only contributes output_tokens.
    assert result.usage.prompt_tokens == 150
    assert result.usage.cached_tokens == 40
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 155


def test_stream_tool_args_aggregation_and_start_delta() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "tu1", "name": "bash", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"comm'},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": 'and":"ls"}'},
        },
        {"type": "content_block_stop", "index": 0},
        *_message_end(stop_reason="tool_use"),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    deltas: list[Any] = []
    result = provider.chat("SYS", [Message(role="user", content="hi")], [], on_delta=deltas.append)
    assert result.message.tool_calls is not None
    tc = result.message.tool_calls[0]
    assert tc.id == "tu1"
    assert tc.arguments == {"command": "ls"}
    assert tc.parse_error is None
    assert result.message.content is None
    assert [d.kind for d in deltas] == ["tool_call_start", "tool_call_args", "tool_call_args"]
    assert deltas[0].tool_name == "bash"


def test_stream_malformed_tool_json_self_heals() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "tu1", "name": "bash", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"bad":'},
        },
        {"type": "content_block_stop", "index": 0},
        *_message_end(stop_reason="tool_use"),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    result = _chat(provider)
    assert result.message.tool_calls is not None
    assert result.message.tool_calls[0].parse_error is not None
    assert result.message.tool_calls[0].arguments == {}


def test_stream_empty_tool_args_is_empty_object() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "tu1", "name": "noop", "input": {}},
        },
        {"type": "content_block_stop", "index": 0},
        *_message_end(stop_reason="tool_use"),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    result = _chat(provider)
    assert result.message.tool_calls is not None
    tc = result.message.tool_calls[0]
    assert tc.arguments == {}
    assert tc.parse_error is None


def test_stream_thinking_deltas_signature_and_redacted() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hm"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "m"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "redacted_thinking", "data": "enc"},
        },
        {"type": "content_block_stop", "index": 1},
        *_text_block_events(["answer"], index=2),
        *_message_end(),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    deltas: list[Any] = []
    result = provider.chat("SYS", [Message(role="user", content="hi")], [], on_delta=deltas.append)
    assert result.message.content == "answer"
    assert result.message.raw_extra["thinking_blocks"] == [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "redacted_thinking", "data": "enc"},
    ]
    assert result.message.raw_extra["_vendor"] == "anthropic"
    assert [d.kind for d in deltas] == ["thinking", "thinking", "text"]


def test_stream_error_event_translation() -> None:
    overload = [
        _message_start(),
        {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
    ]
    provider = _provider(lambda req: _stream_response(*overload), stream=True)
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is True
    # Spec: in-stream overloaded_error carries the 529 semantics.
    assert exc_info.value.status == 529

    rate = [
        _message_start(),
        {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}},
    ]
    provider = _provider(lambda req: _stream_response(*rate), stream=True)
    with pytest.raises(RateLimitError):
        _chat(provider)

    overflow = [
        _message_start(),
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "prompt is too long"},
        },
    ]
    provider = _provider(lambda req: _stream_response(*overflow), stream=True)
    with pytest.raises(ContextOverflowError):
        _chat(provider)


def test_stream_cancel_midway_raises_cancelled() -> None:
    events = [_message_start(), *_text_block_events(["a", "b", "c"]), *_message_end()]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    cancel = threading.Event()

    def on_delta(delta: Any) -> None:
        cancel.set()

    with pytest.raises(CancelledError):
        provider.chat(
            "SYS", [Message(role="user", content="hi")], [], cancel=cancel, on_delta=on_delta
        )


def test_stream_non_200_reads_body_before_translating() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.dumps(
            {"type": "error", "error": {"type": "overloaded_error", "message": "overloaded"}}
        ).encode("utf-8")
        # A stream-based response stays unread until read(): only this shape makes
        # the read-before-translate invariant observable under MockTransport.
        return httpx.Response(529, stream=httpx.ByteStream(body))

    provider = _provider(handler, stream=True)
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is True
    assert exc_info.value.status == 529


def test_stream_on_delta_none_still_streams() -> None:
    events = [_message_start(), *_text_block_events(["ok"]), *_message_end()]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    result = provider.chat("SYS", [Message(role="user", content="hi")], [], on_delta=None)
    assert result.message.content == "ok"
    assert result.raw_response is not None
    assert result.raw_response["stream"] is True


def test_stream_no_message_is_malformed() -> None:
    provider = _provider(lambda req: _stream_response({"type": "ping"}), stream=True)
    with pytest.raises(ProviderRequestError, match="no message received"):
        _chat(provider)


def test_stream_request_body_carries_stream_flag() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _stream_response(_message_start(), *_text_block_events(["x"]), *_message_end())

    provider = _provider(handler, stream=True)
    _chat(provider)
    body = json.loads(seen[0].content)
    assert body["stream"] is True
    assert seen[0].headers["accept"] == "text/event-stream"


# --- defensive paths & error normalization coverage ---


def test_stream_property_reflects_constructor() -> None:
    with _provider(lambda req: _text_response("ok")) as sync_provider:
        assert sync_provider.stream is False
    with _provider(lambda req: _text_response("ok"), stream=True) as stream_provider:
        assert stream_provider.stream is True


def test_sync_network_error_retryable_and_http_error_sealed() -> None:
    def connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(_provider(connect_error))
    assert exc_info.value.retryable is True

    def redirects(req: httpx.Request) -> httpx.Response:
        raise httpx.TooManyRedirects("loop", request=req)

    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(_provider(redirects))
    assert exc_info.value.retryable is False


def test_stream_network_and_timeout_normalization() -> None:
    def timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("t", request=req)

    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(_provider(timeout, stream=True))
    assert exc_info.value.retryable is True

    def connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("c", request=req)

    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(_provider(connect_error, stream=True))
    assert exc_info.value.retryable is True

    def redirects(req: httpx.Request) -> httpx.Response:
        raise httpx.TooManyRedirects("loop", request=req)

    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(_provider(redirects, stream=True))
    assert exc_info.value.retryable is False


def test_stream_malformed_chunk_json_and_non_object() -> None:
    bad_json = b"event: x\ndata: {not json\n\n"
    provider = _provider(lambda req: httpx.Response(200, content=bad_json), stream=True)
    with pytest.raises(ProviderRequestError, match="not valid JSON"):
        _chat(provider)

    array = b"event: x\ndata: [1, 2]\n\n"
    provider = _provider(lambda req: httpx.Response(200, content=array), stream=True)
    with pytest.raises(ProviderRequestError, match="expected JSON object"):
        _chat(provider)


def test_stream_malformed_event_shapes_are_skipped() -> None:
    events = [
        {"type": "message_start", "message": "not-a-dict"},
        {"type": "content_block_start", "index": "bad", "content_block": {"type": "text"}},
        {"type": "content_block_start", "index": 0, "content_block": "bad"},
        {"type": "content_block_delta", "index": "bad", "delta": {}},
        {"type": "content_block_delta", "index": 0, "delta": "bad"},
        {
            "type": "content_block_delta",
            "index": 99,
            "delta": {"type": "text_delta", "text": "orphan"},
        },
        *_text_block_events(["ok"]),
        *_message_end(),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    assert _chat(provider).message.content == "ok"


def test_stream_tool_start_deferred_to_first_fragment_when_name_missing() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "tu1", "name": "", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "{}"},
        },
        {"type": "content_block_stop", "index": 0},
        *_message_end(stop_reason="tool_use"),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    deltas: list[Any] = []
    result = provider.chat("SYS", [Message(role="user", content="hi")], [], on_delta=deltas.append)
    assert [d.kind for d in deltas] == ["tool_call_start", "tool_call_args"]
    assert result.message.tool_calls is not None
    assert result.message.tool_calls[0].arguments == {}


def test_stream_cancel_set_during_connect() -> None:
    cancel = threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        cancel.set()
        return _stream_response(_message_start(), *_text_block_events(["x"]), *_message_end())

    provider = _provider(handler, stream=True)
    with pytest.raises(CancelledError):
        provider.chat("SYS", [Message(role="user", content="hi")], [], cancel=cancel)


def test_stream_comment_lines_and_trailing_payload_without_blank_line() -> None:
    sse = b": keepalive\n\n" + _sse(_message_start(), *_text_block_events(["ok"]))
    # Strip the final blank line so the last event must be flushed at EOF.
    provider = _provider(lambda req: httpx.Response(200, content=sse.rstrip(b"\n")), stream=True)
    assert _chat(provider).message.content == "ok"


def test_sync_empty_text_block_with_tool_calls_content_none() -> None:
    content = [
        {"type": "text", "text": ""},
        {"type": "tool_use", "id": "t1", "name": "noop", "input": {}},
    ]
    provider = _provider(lambda req: _ok_response(content, stop_reason="tool_use"))
    result = _chat(provider)
    assert result.message.content is None
    assert result.message.tool_calls is not None


def test_sync_malformed_content_block_non_object() -> None:
    provider = _provider(lambda req: _ok_response(["not-a-dict"]))  # type: ignore[arg-type]
    with pytest.raises(ProviderRequestError, match="content block must be an object"):
        _chat(provider)


def test_error_translation_non_json_body_and_non_dict_error() -> None:
    provider = _provider(lambda req: httpx.Response(500, content=b"plain text failure"))
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is True
    assert "plain text failure" in str(exc_info.value)

    provider = _provider(lambda req: httpx.Response(400, json={"error": "not-a-dict"}))
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is False


def test_stream_error_event_remaining_branches() -> None:
    cases: list[tuple[str, str, type[Exception], bool | None]] = [
        ("authentication_error", "bad key", AuthError, None),
        ("request_too_large", "huge", ContextOverflowError, None),
        ("invalid_request_error", "unexpected tool_use id", InvalidTranscriptError, None),
        (
            "invalid_request_error",
            # Body without the position prefix: the keyword alone must classify it.
            "`thinking` blocks in the latest assistant message cannot be modified.",
            InvalidTranscriptError,
            None,
        ),
        # Neither regex matches: generic invalid_request falls through non-retryable.
        ("invalid_request_error", "something entirely different", ProviderRequestError, False),
        ("api_error", "internal", ProviderRequestError, True),
        ("weird_error", "unknown", ProviderRequestError, False),
    ]
    for err_type, message, exc_type, retryable in cases:
        events = [
            _message_start(),
            {"type": "error", "error": {"type": err_type, "message": message}},
        ]
        provider = _provider(lambda req, e=events: _stream_response(*e), stream=True)
        with pytest.raises(exc_type) as exc_info:
            _chat(provider)
        if retryable is not None:
            assert isinstance(exc_info.value, ProviderRequestError)
            assert exc_info.value.retryable is retryable


# --- review fixes (P1/P2) ---


def test_stream_signature_delta_fragments_accumulate() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hmm"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig-"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "part2"},
        },
        {"type": "content_block_stop", "index": 0},
        *_text_block_events(["answer"], index=1),
        *_message_end(),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    result = _chat(provider)
    # signature_delta is incremental: overwriting would truncate the signature
    # and make the next-turn thinking round-trip fail with an API 400.
    assert result.message.raw_extra["thinking_blocks"] == [
        {"type": "thinking", "thinking": "hmm", "signature": "sig-part2"}
    ]


def test_stream_event_line_fallback_when_payload_type_missing() -> None:
    # A compatible proxy may omit the payload "type" and rely on the event: line.
    def sse_without_type(*events: tuple[str, dict[str, Any]]) -> bytes:
        parts = [f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events]
        return "".join(parts).encode("utf-8")

    sse = sse_without_type(
        (
            "message_start",
            {"message": {"id": "m1", "model": "claude-test", "usage": {"input_tokens": 10}}},
        ),
        ("content_block_start", {"index": 0, "content_block": {"type": "text"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
        ("message_stop", {}),
    )
    provider = _provider(lambda req: httpx.Response(200, content=sse), stream=True)
    result = _chat(provider)
    assert result.message.content == "ok"
    assert result.model == "claude-test"

    error_sse = sse_without_type(
        ("error", {"error": {"type": "rate_limit_error", "message": "slow"}})
    )
    provider = _provider(lambda req: httpx.Response(200, content=error_sse), stream=True)
    with pytest.raises(RateLimitError):
        _chat(provider)


def test_sync_transcript_error_corpus_classification() -> None:
    # Wording corpus: official API errors page (Common validation errors) plus
    # the role-alternation bodies reported in review. Position prefixes use dot
    # notation (messages.1.content.0), never OpenAI-style brackets.
    messages = [
        "messages: roles must alternate between user and assistant",
        'first message must use the "user" role',
        "messages.1.content.0: `thinking` or `redacted_thinking` blocks in the latest "
        "assistant message cannot be modified. These blocks must remain as they were "
        "in the original response.",
        "messages.1.content.0: Invalid `signature` in `thinking` block. The block is "
        "bound to a different conversation. Remove the block, or set "
        '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block".',
        "This model does not support assistant message prefill. The conversation "
        "must end with a user message.",
        # Position-prefixed validation body with no known keyword: the dot-notation
        # position alone must classify it (bracket notation would miss it).
        "messages.1.content.0.text: Input should be a valid string",
    ]
    for message in messages:
        provider = _provider(
            lambda req, m=message: _error_response(400, m, "invalid_request_error")
        )
        with pytest.raises(InvalidTranscriptError):
            _chat(provider)
    # 422 carries the same keyword classification as 400 (openai_chat parity).
    provider = _provider(
        lambda req: _error_response(422, "unexpected tool_use id", "invalid_request_error")
    )
    with pytest.raises(InvalidTranscriptError):
        _chat(provider)
    # Capability/config 400s are not transcript corruption: rollback cannot fix them.
    provider = _provider(
        lambda req: _error_response(
            400,
            '"thinking.type.enabled" is not supported for this model.',
            "invalid_request_error",
        )
    )
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is False
    assert not isinstance(exc_info.value, InvalidTranscriptError)


def test_status_precedes_keyword_classification() -> None:
    # 500 with overflow wording stays retryable, never ContextOverflowError.
    provider = _provider(lambda req: _error_response(500, "prompt is too long", "api_error"))
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is True
    assert not isinstance(exc_info.value, ContextOverflowError)

    # 404 with structure wording stays non-retryable, never InvalidTranscriptError.
    provider = _provider(
        lambda req: _error_response(404, "tool_use id not found", "not_found_error")
    )
    with pytest.raises(ProviderRequestError) as exc_info:
        _chat(provider)
    assert exc_info.value.retryable is False
    assert not isinstance(exc_info.value, InvalidTranscriptError)


def test_stream_start_block_non_empty_initial_values() -> None:
    events = [
        _message_start(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "Hello"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": " world"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "thinking", "thinking": "hm", "signature": "s1"},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "thinking_delta", "thinking": "m"},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "signature_delta", "signature": "s2"},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "tool_use",
                "id": "tu1",
                "name": "bash",
                "input": {"command": "ls"},
            },
        },
        {"type": "content_block_stop", "index": 2},
        *_message_end(stop_reason="tool_use"),
    ]
    provider = _provider(lambda req: _stream_response(*events), stream=True)
    result = _chat(provider)
    assert result.message.content == "Hello world"
    assert result.message.raw_extra["thinking_blocks"] == [
        {"type": "thinking", "thinking": "hmm", "signature": "s1s2"}
    ]
    assert result.message.tool_calls is not None
    assert result.message.tool_calls[0].arguments == {"command": "ls"}


def test_empty_system_omitted_from_body() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _text_response("ok")

    provider = _provider(handler)
    provider.chat("", [Message(role="user", content="hi")], [])
    body = json.loads(seen[0].content)
    assert "system" not in body


# --- thinking effort (issue #54) ---


def _capturing_provider(seen: list[dict[str, Any]], **kwargs: Any) -> AnthropicProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _text_response("ok")

    return _provider(handler, **kwargs)


@pytest.mark.parametrize(
    ("level", "budget", "expected_max_tokens"),
    [
        ("off", None, 8192),
        ("low", 4096, 8192),
        ("medium", 10240, 14336),
        ("high", 24576, 28672),
    ],
)
def test_thinking_effort_budget_and_max_tokens(
    level: str, budget: int | None, expected_max_tokens: int
) -> None:
    seen: list[dict[str, Any]] = []
    provider = _capturing_provider(seen, thinking_effort=level)
    assert provider.thinking_effort == level
    _chat(provider)
    assert seen[0]["max_tokens"] == expected_max_tokens
    if budget is None:
        assert "thinking" not in seen[0]
    else:
        assert seen[0]["thinking"] == {"type": "enabled", "budget_tokens": budget}


def test_thinking_effort_bumps_small_max_tokens_but_off_keeps_it() -> None:
    seen: list[dict[str, Any]] = []
    provider = _capturing_provider(seen, thinking_effort="low", max_tokens=2000)
    _chat(provider)
    assert seen[0]["max_tokens"] == 8192  # max(2000, 4096 + 4096)

    seen_off: list[dict[str, Any]] = []
    provider_off = _capturing_provider(seen_off, max_tokens=2000)
    _chat(provider_off)
    assert seen_off[0]["max_tokens"] == 2000
    assert "thinking" not in seen_off[0]


def test_thinking_effort_constructor_rejects_invalid_level() -> None:
    with pytest.raises(ValueError, match="thinking_effort"):
        _capturing_provider([], thinking_effort="bogus")


def test_set_thinking_effort_applies_to_next_request_only() -> None:
    seen: list[dict[str, Any]] = []
    provider = _capturing_provider(seen)
    _chat(provider)
    provider.set_thinking_effort("medium")
    _chat(provider)
    assert "thinking" not in seen[0]
    assert seen[1]["thinking"] == {"type": "enabled", "budget_tokens": 10240}
    with pytest.raises(ValueError, match="thinking_effort"):
        provider.set_thinking_effort("bogus")
    assert provider.thinking_effort == "medium"


def test_thinking_enabled_multi_turn_round_trip_with_tool_calls() -> None:
    thinking = {"type": "thinking", "thinking": "plan", "signature": "sig"}
    tool_block = {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _ok_response([thinking, tool_block])

    provider = _provider(handler, thinking_effort="low")
    parsed = _chat(provider)
    assert parsed.message.raw_extra["_vendor"] == "anthropic"
    assert parsed.message.tool_calls is not None

    follow_up = Message(
        role="assistant",
        content=parsed.message.content,
        tool_calls=parsed.message.tool_calls,
        raw_extra=parsed.message.raw_extra,
    )
    messages = [
        Message(role="user", content="go"),
        follow_up,
        Message(role="user", content="next"),
    ]
    _chat(provider, messages)
    body = seen[1]
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    # Thinking blocks survive the round trip ahead of tool_use, signature intact.
    assert body["messages"][1]["content"][0] == thinking
    assert body["messages"][1]["content"][-1]["type"] == "tool_use"
