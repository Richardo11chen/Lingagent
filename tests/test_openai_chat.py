"""Offline tests for lingagent.providers.openai_chat using httpx.MockTransport."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
import json
from pathlib import Path
import threading
from typing import Any

import httpx
import pytest

from lingagent.core.agent import AgentLoop
from lingagent.core.io import PathPolicy
from lingagent.core.protocols import Provider
from lingagent.core.types import (
    AuthError,
    CancelledError,
    ContextOverflowError,
    InvalidTranscriptError,
    Message,
    Profile,
    ProviderRequestError,
    RateLimitError,
    StreamDelta,
)
from lingagent.providers import (
    OpenAIChatProvider,
    ProviderRegistry,
    default_provider_registry,
)
from lingagent.tools.registry import ToolContext, ToolRegistry

Handler = Callable[[httpx.Request], httpx.Response]


def _provider(handler: Handler, **kwargs: Any) -> OpenAIChatProvider:
    defaults: dict[str, Any] = {
        "api_key": "sk-test",
        "model": "gpt-test",
        "base_url": "https://api.test/v1",
    }
    defaults.update(kwargs)
    return OpenAIChatProvider(transport=httpx.MockTransport(handler), **defaults)


def _ok_response(message: dict[str, Any], usage: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "model": "gpt-test",
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _error_response(status: int, message: str, code: str = "", **kwargs: Any) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "code": code}}, **kwargs)


def _chat(provider: OpenAIChatProvider, messages: list[Message] | None = None) -> Any:
    return provider.chat("you are helpful", messages or [Message(role="user", content="hi")], [])


# --- happy path & parsing ---


def test_success_text_response_and_protocol_conformance() -> None:
    provider = _provider(lambda req: _ok_response({"role": "assistant", "content": "hello"}))
    typed: Provider = provider  # static structural conformance
    assert isinstance(typed, Provider)
    result = _chat(provider)
    assert result.message.role == "assistant"
    assert result.message.content == "hello"
    assert result.finish_reason == "stop"
    assert result.model == "gpt-test"
    assert result.raw_response is not None
    provider.close()


def test_tool_calls_parsed_and_bad_json_marked_not_raised() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
            },
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "bash", "arguments": "{broken json"},
            },
        ],
    }
    provider = _provider(lambda req: _ok_response(message))
    result = _chat(provider)
    calls = result.message.tool_calls
    assert calls is not None and len(calls) == 2
    assert calls[0].arguments == {"path": "a.txt"}
    assert calls[0].parse_error is None
    assert calls[1].parse_error is not None
    assert "parse_error" not in calls[1].to_dict()


def test_wire_body_system_first_and_tools_only_when_present() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _ok_response({"role": "assistant", "content": "ok"})

    provider = _provider(handler)
    _chat(provider, [Message(role="user", content="hi")])
    assert seen[0]["messages"][0] == {"role": "system", "content": "you are helpful"}
    assert seen[0]["messages"][1]["role"] == "user"
    assert "tools" not in seen[0]
    provider.chat("sys", [], [{"type": "function", "function": {"name": "bash"}}])
    assert seen[1]["tools"][0]["function"]["name"] == "bash"


def test_malformed_responses_become_non_retryable_errors() -> None:
    for body in ({}, {"choices": []}, {"choices": [{"message": {"role": "bogus"}}]}):
        provider = _provider(lambda req, b=body: httpx.Response(200, json=b))
        with pytest.raises(ProviderRequestError) as exc:
            _chat(provider)
        assert not exc.value.retryable


# --- vendor isolation ---


def test_outbound_raw_extra_only_unpacks_matching_vendor() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _ok_response({"role": "assistant", "content": "ok"})

    msg = Message(
        role="assistant",
        content="x",
        raw_extra={"_vendor": "deepseek", "reasoning_content": "thoughts"},
    )
    _chat(_provider(handler, vendor="openai"), [msg])
    assert "reasoning_content" not in seen[0]["messages"][1]
    _chat(_provider(handler, vendor="deepseek"), [msg])
    assert seen[1]["messages"][1]["reasoning_content"] == "thoughts"
    assert "_vendor" not in seen[1]["messages"][1]
    assert "raw_extra" not in seen[1]["messages"][1]


def test_inbound_vendor_extras_tagged() -> None:
    provider = _provider(
        lambda req: _ok_response(
            {"role": "assistant", "content": "x", "reasoning_content": "thoughts"}
        ),
        vendor="deepseek",
    )
    result = _chat(provider)
    assert result.message.raw_extra["reasoning_content"] == "thoughts"
    assert result.message.raw_extra["_vendor"] == "deepseek"


def test_multi_instance_independence() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content)["model"])
        return _ok_response({"role": "assistant", "content": "ok"})

    a = _provider(handler, model="model-a", vendor="va")
    b = _provider(handler, model="model-b", vendor="vb")
    _chat(a)
    _chat(b)
    assert seen == ["model-a", "model-b"]
    assert a.name == "openai" and b.name == "openai"


# --- wire tracing callback ---


def test_on_wire_request_receives_exact_body() -> None:
    captured: list[tuple[dict[str, Any], str]] = []
    sent: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return _ok_response({"role": "assistant", "content": "ok"})

    provider = _provider(handler)
    provider.chat(
        "sys",
        [Message(role="user", content="hi")],
        [],
        on_wire_request=lambda body, key: captured.append((body, key)),
    )
    assert len(captured) == 1
    assert captured[0][1] == "messages"
    assert captured[0][0] == sent[0]


def test_on_wire_request_exception_does_not_break_request() -> None:
    def broken(body: dict[str, Any], key: str) -> None:
        raise RuntimeError("trace sink down")

    provider = _provider(lambda req: _ok_response({"role": "assistant", "content": "ok"}))
    result = provider.chat("sys", [], [], on_wire_request=broken)
    assert result.message.content == "ok"


# --- error normalization ---


def test_auth_errors() -> None:
    for status in (401, 403):
        provider = _provider(lambda req, s=status: _error_response(s, "bad key"))
        with pytest.raises(AuthError):
            _chat(provider)


def test_rate_limit_retry_after_seconds() -> None:
    provider = _provider(
        lambda req: _error_response(429, "slow down", headers={"Retry-After": "2.5"})
    )
    with pytest.raises(RateLimitError) as exc:
        _chat(provider)
    assert exc.value.retry_after == 2.5


def test_rate_limit_retry_after_http_date_and_invalid() -> None:
    future = format_datetime(datetime.now(UTC) + timedelta(seconds=60))
    past = format_datetime(datetime.now(UTC) - timedelta(seconds=60))
    for header, expect_none in ((future, False), (past, True), ("garbage", True), (None, True)):
        headers = {"Retry-After": header} if header is not None else {}
        provider = _provider(lambda req, h=headers: _error_response(429, "slow", headers=h))
        with pytest.raises(RateLimitError) as exc:
            _chat(provider)
        if expect_none:
            assert exc.value.retry_after is None
        else:
            assert exc.value.retry_after is not None and 0 < exc.value.retry_after <= 60


def test_context_overflow_classification() -> None:
    cases = [
        _error_response(413, "payload too large"),
        _error_response(400, "boom", code="context_length_exceeded"),
        _error_response(400, "This model's maximum context length is 8192 tokens"),
    ]
    for response in cases:
        provider = _provider(lambda req, r=response: r)
        with pytest.raises(ContextOverflowError):
            _chat(provider)


def test_invalid_transcript_classification() -> None:
    provider = _provider(
        lambda req: _error_response(
            400,
            "An assistant message with 'tool_calls' must be followed by tool messages "
            "responding to each 'tool_call_id'",
        )
    )
    with pytest.raises(InvalidTranscriptError):
        _chat(provider)


def test_unrecognized_400_is_non_retryable() -> None:
    provider = _provider(lambda req: _error_response(400, "Invalid schema for function"))
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert exc.value.status == 400
    assert not exc.value.retryable


def test_retryable_and_non_retryable_statuses() -> None:
    for status in (408, 409, 500, 502, 503):
        provider = _provider(lambda req, s=status: _error_response(s, "transient"))
        with pytest.raises(ProviderRequestError) as exc:
            _chat(provider)
        assert exc.value.status == status and exc.value.retryable
    for status in (404, 422):
        provider = _provider(lambda req, s=status: _error_response(s, "permanent"))
        with pytest.raises(ProviderRequestError) as exc:
            _chat(provider)
        assert exc.value.status == status and not exc.value.retryable


def test_transport_errors_are_retryable_without_status() -> None:
    for failure in (
        httpx.ConnectTimeout("timeout"),
        httpx.ConnectError("refused"),
        httpx.RemoteProtocolError("bad chunk"),
    ):

        def handler(req: httpx.Request, f: Exception = failure) -> httpx.Response:
            raise f

        provider = _provider(handler)
        with pytest.raises(ProviderRequestError) as exc:
            _chat(provider)
        assert exc.value.status is None and exc.value.retryable


def test_cancel_before_send_never_hits_network() -> None:
    calls: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return _ok_response({"role": "assistant", "content": "ok"})

    provider = _provider(handler)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CancelledError):
        provider.chat("sys", [], [], cancel=cancel)
    assert calls == []


# --- usage and cached tokens ---


def test_cached_tokens_openai_and_deepseek_flavors() -> None:
    openai_usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 40}}
    deepseek_usage = {"prompt_tokens": 100, "prompt_cache_hit_tokens": 40}
    for usage in (openai_usage, deepseek_usage):
        provider = _provider(
            lambda req, u=usage: _ok_response({"role": "assistant", "content": "x"}, u)
        )
        assert _chat(provider).usage.cached_tokens == 40


def test_upstream_cost_field_silently_ignored() -> None:
    provider = _provider(
        lambda req: _ok_response(
            {"role": "assistant", "content": "x"},
            {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.002},
        )
    )
    usage = _chat(provider).usage
    assert usage.prompt_tokens == 1000
    assert usage.completion_tokens == 500
    assert usage.total_tokens == 1500
    assert not hasattr(usage, "cost_usd")


# --- construction validation & registry ---


def test_constructor_validation() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return _ok_response({"role": "assistant", "content": "x"})

    with pytest.raises(ValueError):
        _provider(handler, api_key="")
    with pytest.raises(ValueError):
        _provider(handler, model="")
    for bad_timeout in (0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _provider(handler, timeout_s=bad_timeout)


def test_registry_register_create_and_fail_fast() -> None:
    def factory(**kwargs: Any) -> OpenAIChatProvider:
        return _provider(lambda req: _ok_response({"role": "assistant", "content": "x"}), **kwargs)

    registry = ProviderRegistry()
    registry.register("mock", factory)
    assert registry.names() == ["mock"]
    assert registry.create("mock", model="m").name == "openai"
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register("mock", factory)
    with pytest.raises(ValueError, match="Unknown provider"):
        registry.create("nope")


def test_default_registry_presets() -> None:
    registry = default_provider_registry()
    assert registry.names() == ["anthropic", "openai", "openai-compatible"]
    compat = registry.create(
        "openai-compatible",
        api_key="sk-x",
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        vendor="deepseek",
    )
    assert compat.name == "openai-compatible"
    fresh = default_provider_registry()
    assert fresh is not registry  # no shared global instance


def test_request_url_and_authorization_header() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _ok_response({"role": "assistant", "content": "ok"})

    provider = _provider(handler)
    _chat(provider)
    assert str(seen[0].url) == "https://api.test/v1/chat/completions"
    assert seen[0].headers["Authorization"] == "Bearer sk-test"


def test_non_json_response_bodies() -> None:
    provider = _provider(lambda req: httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert not exc.value.retryable
    # Error paths must survive a non-JSON error body too.
    provider = _provider(lambda req: httpx.Response(502, text="<html>bad gateway</html>"))
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert exc.value.status == 502 and exc.value.retryable


def test_overflow_keywords_gated_by_status_code() -> None:
    # Gateway bodies may coincidentally contain overflow keywords; only 400/422
    # (or 413) may classify as ContextOverflowError.
    provider = _provider(lambda req: _error_response(500, "token limit reached upstream"))
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert exc.value.retryable
    provider = _provider(lambda req: _error_response(404, "string too long"))
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert not exc.value.retryable


def test_proxy_error_retryable_and_http_error_sealed() -> None:
    def proxy_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ProxyError("proxy down")

    provider = _provider(proxy_handler)
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert exc.value.status is None and exc.value.retryable

    # DecodingError is not in the enumerated retryable groups; the httpx.HTTPError
    # catch-all must still convert it instead of leaking past the contract.
    provider = _provider(
        lambda req: httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b"junk")
    )
    with pytest.raises(ProviderRequestError) as exc:
        _chat(provider)
    assert not exc.value.retryable


def test_malformed_usage_fields_parse_to_zero() -> None:
    usage = {
        "prompt_tokens": "N/A",
        "completion_tokens": {},
        "total_tokens": None,
        "prompt_tokens_details": {"cached_tokens": "x"},
    }
    provider = _provider(lambda req: _ok_response({"role": "assistant", "content": "ok"}, usage))
    result = _chat(provider)
    assert result.usage.prompt_tokens == 0
    assert result.usage.completion_tokens == 0
    assert result.usage.cached_tokens == 0
    assert result.message.content == "ok"  # response itself stays usable


def test_total_tokens_fallback_and_cached_clamp() -> None:
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 500},
    }
    provider = _provider(lambda req: _ok_response({"role": "assistant", "content": "x"}, usage))
    result = _chat(provider)
    assert result.usage.total_tokens == 140  # omitted total -> prompt + completion
    assert result.usage.cached_tokens == 100  # clamped to prompt_tokens


def test_retry_after_naive_date_assumed_utc() -> None:
    future = datetime.now(UTC) + timedelta(seconds=60)
    asctime = future.strftime("%a %b %d %H:%M:%S %Y")  # legacy tz-less format
    provider = _provider(lambda req: _error_response(429, "slow", headers={"Retry-After": asctime}))
    with pytest.raises(RateLimitError) as exc:
        _chat(provider)
    assert exc.value.retry_after is not None and 0 < exc.value.retry_after <= 60


def test_registry_preset_name_override() -> None:
    registry = default_provider_registry()
    provider = registry.create(
        "openai-compatible", api_key="sk-x", model="m", name="deepseek", vendor="deepseek"
    )
    assert provider.name == "deepseek"


def test_base_url_validation() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return _ok_response({"role": "assistant", "content": "x"})

    for bad_url in ("", "ftp://api.test", "api.test/v1"):
        with pytest.raises(ValueError, match="base_url"):
            _provider(handler, base_url=bad_url)


def test_context_manager_closes_client() -> None:
    with _provider(lambda req: _ok_response({"role": "assistant", "content": "ok"})) as p:
        assert _chat(p).message.content == "ok"
    assert p._client.is_closed


def test_agent_loop_with_real_provider(tmp_path: Path) -> None:
    # Line A + line B assembly smoke: real AgentLoop over a MockTransport provider.
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    provider = _provider(
        lambda req: _ok_response({"role": "assistant", "content": "All done."}, usage)
    )
    workdir = tmp_path / "w"
    workdir.mkdir()
    output_dir = tmp_path / "outputs"
    policy = PathPolicy.from_dirs(workdir, output_dir=output_dir)
    ctx = ToolContext(workdir=workdir, policy=policy, output_dir=output_dir)
    profile = Profile(
        name="assisted", prompt_name="assisted.md", enabled_tools=[], enable_status_line=False
    )
    agent = AgentLoop(
        provider=provider,
        tools=ToolRegistry([]),
        tool_ctx=ctx,
        profile=profile,
        system_prompt="SYS",
    )
    result = agent.run("Hello")
    assert result.status == "completed"
    assert result.final_text == "All done."
    assert result.usage.total_tokens == 15
    provider.close()


# --- SSE streaming & cancel ---


def _sse_bytes(events: list[dict[str, Any] | str]) -> bytes:
    lines: list[str] = []
    for item in events:
        if isinstance(item, str):
            lines.append(item)
        else:
            lines.append(f"data: {json.dumps(item)}")
        lines.append("")
    return ("\n".join(lines) + "\n").encode("utf-8")


class _ChunkByteStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], on_yield: Callable[[int], None] | None = None) -> None:
        self._chunks = chunks
        self._on_yield = on_yield

    def __iter__(self) -> Iterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            yield chunk
            if self._on_yield is not None:
                self._on_yield(idx)


def test_stream_constructor_validation_and_sync_default_ignores_on_delta() -> None:
    def ok_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert "stream" not in body
        return _ok_response({"role": "assistant", "content": "sync reply"})

    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="stream must be a bool"):
            _provider(ok_handler, stream=bad)

    p = _provider(ok_handler)
    assert p.stream is False
    deltas: list[StreamDelta] = []
    res = p.chat("sys", [Message(role="user", content="hi")], [], on_delta=deltas.append)
    assert res.message.content == "sync reply"
    assert deltas == []
    p.close()


def test_streaming_text_thinking_wire_and_compact_raw_response() -> None:
    wire_bodies: list[dict[str, Any]] = []
    seen_requests: list[dict[str, Any]] = []

    sse = _sse_bytes(
        [
            ": keep-alive comment",
            {
                "id": "chatcmpl-1",
                "model": "gpt-stream",
                "choices": [{"delta": {"role": "assistant", "content": ""}}],
            },
            {
                "id": "chatcmpl-1",
                "model": "gpt-stream",
                "choices": [{"delta": {"reasoning_content": "step 1"}}],
            },
            {
                "id": "chatcmpl-1",
                "model": "gpt-stream",
                "choices": [{"delta": {"reasoning": " step 2"}}],
            },
            {"id": "chatcmpl-1", "model": "gpt-stream", "choices": [{"delta": {"content": "Hel"}}]},
            {
                "id": "chatcmpl-1",
                "model": "gpt-stream",
                "choices": [{"delta": {"content": "lo!"}, "finish_reason": "stop"}],
            },
            {
                "id": "chatcmpl-1",
                "model": "gpt-stream",
                "choices": [],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 12,
                    "total_tokens": 62,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            },
            "data: [DONE]",
        ]
    )

    def handler(req: httpx.Request) -> httpx.Response:
        seen_requests.append(json.loads(req.content))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse)

    p = _provider(handler, stream=True, vendor="deepseek")
    assert p.stream is True
    deltas: list[StreamDelta] = []
    res = p.chat(
        "sys",
        [Message(role="user", content="hi")],
        [],
        on_wire_request=lambda body, key: wire_bodies.append(body),
        on_delta=deltas.append,
    )
    p.close()

    assert seen_requests[0]["stream"] is True
    assert seen_requests[0]["stream_options"] == {"include_usage": True}
    assert wire_bodies[0]["stream"] is True
    assert [(d.kind, d.text) for d in deltas] == [
        ("thinking", "step 1"),
        ("thinking", " step 2"),
        ("text", "Hel"),
        ("text", "lo!"),
    ]
    assert res.message.content == "Hello!"
    assert res.message.raw_extra["_vendor"] == "deepseek"
    assert res.message.raw_extra["reasoning_content"] == "step 1"
    assert res.message.raw_extra["reasoning"] == " step 2"
    assert res.message.to_dict(vendor="deepseek")["reasoning_content"] == "step 1"
    assert "reasoning_content" not in res.message.to_dict(vendor="openai")
    assert res.finish_reason == "stop"
    assert res.model == "gpt-stream"
    assert res.usage.prompt_tokens == 50
    assert res.usage.cached_tokens == 20
    assert res.raw_response == {
        "stream": True,
        "id": "chatcmpl-1",
        "model": "gpt-stream",
        "finish_reason": "stop",
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 12,
            "total_tokens": 62,
            "prompt_tokens_details": {"cached_tokens": 20},
        },
    }


def test_streaming_multi_index_tool_calls_parse_error_and_missing_usage() -> None:
    sse = _sse_bytes(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "function": {"name": "noop", "arguments": ""},
                                },
                                {
                                    "index": 1,
                                    "id": "call_1",
                                    "function": {"name": "read_file", "arguments": '{"path": '},
                                },
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 1, "function": {"arguments": '"a.txt"}'}},
                                {
                                    "index": 2,
                                    "id": "call_2",
                                    "function": {"name": "bash", "arguments": "{bad"},
                                },
                                {
                                    "index": 3,
                                    "id": "call_3",
                                    "function": {"name": "edit_file", "arguments": "[1, 2]"},
                                },
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            "data: [DONE]",
        ]
    )
    p = _provider(
        lambda req: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse),
        stream=True,
    )
    deltas: list[StreamDelta] = []
    res = p.chat("sys", [Message(role="user", content="go")], [], on_delta=deltas.append)
    p.close()

    assert res.message.content is None
    assert res.finish_reason == "tool_calls"
    assert res.usage.total_tokens == 0
    calls = res.message.tool_calls
    assert calls is not None and len(calls) == 4
    assert [c.id for c in calls] == ["call_0", "call_1", "call_2", "call_3"]
    assert calls[0].arguments == {} and calls[0].parse_error is None
    assert calls[1].arguments == {"path": "a.txt"} and calls[1].parse_error is None
    assert calls[2].raw_arguments == "{bad" and calls[2].parse_error is not None
    assert calls[3].raw_arguments == "[1, 2]" and calls[3].parse_error is not None
    starts = [d for d in deltas if d.kind == "tool_call_start"]
    assert [(s.tool_call_id, s.tool_name) for s in starts] == [
        ("call_0", "noop"),
        ("call_1", "read_file"),
        ("call_2", "bash"),
        ("call_3", "edit_file"),
    ]
    args_deltas = [d for d in deltas if d.kind == "tool_call_args"]
    assert [(a.tool_call_id, a.text) for a in args_deltas] == [
        ("call_1", '{"path": '),
        ("call_1", '"a.txt"}'),
        ("call_2", "{bad"),
        ("call_3", "[1, 2]"),
    ]


def test_streaming_cancel_mid_stream_even_with_on_delta_none() -> None:
    cancel = threading.Event()
    chunks = [
        _sse_bytes([{"choices": [{"delta": {"role": "assistant", "content": "part 1"}}]}]),
        _sse_bytes([{"choices": [{"delta": {"content": "part 2"}}]}]),
        _sse_bytes(["data: [DONE]"]),
    ]

    def on_yield(idx: int) -> None:
        if idx == 0:
            cancel.set()

    p = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_ChunkByteStream(chunks, on_yield=on_yield),
        ),
        stream=True,
    )
    with pytest.raises(CancelledError, match="cancelled"):
        p.chat("sys", [Message(role="user", content="hi")], [], cancel=cancel, on_delta=None)
    p.close()


def test_streaming_non_200_reads_body_before_error_translation() -> None:
    error_cases: list[tuple[int, dict[str, Any], dict[str, str], type[Exception], bool | None]] = [
        (401, {"error": {"message": "bad key"}}, {}, AuthError, None),
        (429, {"error": {"message": "slow"}}, {"Retry-After": "4"}, RateLimitError, None),
        (
            400,
            {"error": {"message": "maximum context length exceeded"}},
            {},
            ContextOverflowError,
            None,
        ),
        (400, {"error": {"message": "orphan tool_call_id"}}, {}, InvalidTranscriptError, None),
        (502, {"error": {"message": "bad gateway"}}, {}, ProviderRequestError, True),
    ]
    for status, payload, headers, exc_cls, expected_retryable in error_cases:
        raw = json.dumps(payload).encode("utf-8")
        p = _provider(
            lambda req, st=status, b=raw, h=headers: httpx.Response(
                st,
                headers={"Content-Type": "application/json", **h},
                stream=_ChunkByteStream([b]),
            ),
            stream=True,
        )
        with pytest.raises(exc_cls) as exc_info:
            _chat(p)
        if expected_retryable is not None:
            assert isinstance(exc_info.value, ProviderRequestError)
            assert exc_info.value.retryable is expected_retryable
        p.close()


def test_streaming_error_chunks_bad_json_empty_stream_and_transport_drop() -> None:
    # 1. Invalid JSON inside SSE data
    p_bad_json = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"data: {not json\n\n",
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc1:
        _chat(p_bad_json)
    assert not exc1.value.retryable

    # 2. Empty stream (only [DONE]) -> malformed
    p_empty = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"data: [DONE]\n\n",
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc2:
        _chat(p_empty)
    assert not exc2.value.retryable

    # 3. In-stream error chunk
    p_err_chunk = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_bytes(
                [{"error": {"type": "server_error", "message": "overloaded", "status": 503}}]
            ),
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc3:
        _chat(p_err_chunk)
    assert exc3.value.retryable and exc3.value.status == 503

    # 4. Mid-stream transport failure after headers -> retryable ProviderRequestError
    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield _sse_bytes([{"choices": [{"delta": {"role": "assistant", "content": "hi"}}]}])
            raise httpx.RemoteProtocolError("stream reset")

    p_drop = _provider(
        lambda req: httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=BrokenStream()
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc4:
        _chat(p_drop)
    assert exc4.value.retryable and exc4.value.status is None

    # 5. Proxy error payload carrying choices: [] after partial text must still raise.
    p_choices_err = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_bytes(
                [
                    {"choices": [{"delta": {"role": "assistant", "content": "partial"}}]},
                    {"choices": [], "error": {"message": "upstream failed", "code": 500}},
                    "data: [DONE]",
                ]
            ),
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc5:
        _chat(p_choices_err)
    assert exc5.value.retryable and exc5.value.status == 500

    # 6. 5xx in-stream error containing overflow/transcript keywords stays retryable 5xx.
    p_500_kw = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_bytes(
                [{"error": {"status": 500, "message": "upstream token limit checker crashed"}}]
            ),
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc6:
        _chat(p_500_kw)
    assert exc6.value.retryable and exc6.value.status == 500

    p_503_kw = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_bytes(
                [{"error": {"status": 503, "message": "invalid role validator failed"}}]
            ),
        ),
        stream=True,
    )
    with pytest.raises(ProviderRequestError) as exc7:
        _chat(p_503_kw)
    assert exc7.value.retryable and exc7.value.status == 503

    # 7. Empty string reasoning_content / extra fields must NOT pollute raw_extra.
    p_empty_extra = _provider(
        lambda req: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_bytes(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "role": "assistant",
                                    "reasoning_content": "",
                                    "custom_empty": "",
                                    "content": "hi",
                                },
                                "finish_reason": "stop",
                            }
                        ]
                    },
                    "data: [DONE]",
                ]
            ),
        ),
        stream=True,
    )
    res_clean = _chat(p_empty_extra)
    assert res_clean.message.content == "hi"
    assert res_clean.message.raw_extra == {}
    assert "raw_extra" not in res_clean.message.to_dict()


# --- thinking effort (issue #54) ---


def _capturing_provider(seen: list[dict[str, Any]], **kwargs: Any) -> OpenAIChatProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _ok_response({"role": "assistant", "content": "ok"})

    return _provider(handler, **kwargs)


@pytest.mark.parametrize("level", ["off", "low", "medium", "high"])
def test_thinking_effort_request_body_mapping(level: str) -> None:
    seen: list[dict[str, Any]] = []
    provider = _capturing_provider(seen, thinking_effort=level)
    assert provider.thinking_effort == level
    _chat(provider)
    if level == "off":
        assert "reasoning_effort" not in seen[0]
    else:
        assert seen[0]["reasoning_effort"] == level


def test_thinking_effort_default_off_keeps_body_minimal() -> None:
    seen: list[dict[str, Any]] = []
    provider = _capturing_provider(seen)
    assert provider.thinking_effort == "off"
    _chat(provider)
    # Non-streaming, no tools: exactly the pre-effort wire shape.
    assert set(seen[0]) == {"model", "messages"}


def test_thinking_effort_constructor_rejects_invalid_level() -> None:
    with pytest.raises(ValueError, match="thinking_effort"):
        _capturing_provider([], thinking_effort="bogus")


def test_set_thinking_effort_applies_to_next_request_only() -> None:
    seen: list[dict[str, Any]] = []
    provider = _capturing_provider(seen)
    _chat(provider)
    provider.set_thinking_effort("high")
    _chat(provider)
    assert "reasoning_effort" not in seen[0]
    assert seen[1]["reasoning_effort"] == "high"
    # Invalid switch raises and never mutates state.
    with pytest.raises(ValueError, match="thinking_effort"):
        provider.set_thinking_effort("bogus")
    assert provider.thinking_effort == "high"
    _chat(provider)
    assert seen[2]["reasoning_effort"] == "high"
