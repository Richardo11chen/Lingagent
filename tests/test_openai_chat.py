"""Offline tests for lingagent.providers.openai_chat using httpx.MockTransport."""

from __future__ import annotations

from collections.abc import Callable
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
)
from lingagent.providers import (
    OpenAIChatProvider,
    Pricing,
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


# --- usage, cached tokens, cost ---


def test_cached_tokens_openai_and_deepseek_flavors() -> None:
    openai_usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 40}}
    deepseek_usage = {"prompt_tokens": 100, "prompt_cache_hit_tokens": 40}
    for usage in (openai_usage, deepseek_usage):
        provider = _provider(
            lambda req, u=usage: _ok_response({"role": "assistant", "content": "x"}, u)
        )
        assert _chat(provider).usage.cached_tokens == 40


def test_cost_reported_by_response_wins_over_pricing() -> None:
    provider = _provider(
        lambda req: _ok_response(
            {"role": "assistant", "content": "x"},
            {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.002},
        ),
        pricing=Pricing(input_per_mtok=3.0, output_per_mtok=15.0),
    )
    assert _chat(provider).usage.cost_usd == 0.002


def test_cost_estimated_from_pricing_with_cached_discount() -> None:
    provider = _provider(
        lambda req: _ok_response(
            {"role": "assistant", "content": "x"},
            {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "prompt_tokens_details": {"cached_tokens": 200},
            },
        ),
        pricing=Pricing(input_per_mtok=3.0, output_per_mtok=15.0, cached_input_per_mtok=0.3),
    )
    expected = (800 * 3.0 + 200 * 0.3 + 500 * 15.0) / 1_000_000
    assert _chat(provider).usage.cost_usd == pytest.approx(expected)


def test_cost_none_without_pricing_or_reported_cost() -> None:
    provider = _provider(
        lambda req: _ok_response({"role": "assistant", "content": "x"}, {"prompt_tokens": 10})
    )
    assert _chat(provider).usage.cost_usd is None


# --- construction validation & registry ---


def test_constructor_and_pricing_validation() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return _ok_response({"role": "assistant", "content": "x"})

    with pytest.raises(ValueError):
        _provider(handler, api_key="")
    with pytest.raises(ValueError):
        _provider(handler, model="")
    for bad_timeout in (0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _provider(handler, timeout_s=bad_timeout)
    with pytest.raises(ValueError):
        Pricing(input_per_mtok=-1.0, output_per_mtok=1.0)
    with pytest.raises(ValueError):
        Pricing(input_per_mtok=True, output_per_mtok=1.0)
    with pytest.raises(ValueError):
        Pricing(input_per_mtok=float("nan"), output_per_mtok=1.0)
    with pytest.raises(ValueError):
        Pricing(input_per_mtok=1.0, output_per_mtok=1.0, cached_input_per_mtok=float("inf"))


def test_registry_register_create_and_fail_fast() -> None:
    def factory(**kwargs: Any) -> OpenAIChatProvider:
        return _provider(
            lambda req: _ok_response({"role": "assistant", "content": "x"}), **kwargs
        )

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
    assert registry.names() == ["openai", "openai-compatible"]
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
    provider = _provider(
        lambda req: _ok_response({"role": "assistant", "content": "ok"}, usage)
    )
    result = _chat(provider)
    assert result.usage.prompt_tokens == 0
    assert result.usage.completion_tokens == 0
    assert result.usage.cached_tokens == 0
    assert result.message.content == "ok"  # response itself stays usable


def test_cost_nan_or_negative_rejected() -> None:
    for bad_cost in (float("nan"), float("inf"), True, -1.0):
        usage = {"prompt_tokens": 1000, "completion_tokens": 500, "cost": bad_cost}
        body = {
            "choices": [
                {"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}
            ],
            "usage": usage,
        }
        # httpx's json= encoder rejects NaN; stdlib dumps emits it, which is
        # exactly the malformed-upstream scenario under test.
        response = httpx.Response(
            200, content=json.dumps(body), headers={"Content-Type": "application/json"}
        )
        provider = _provider(
            lambda req, r=response: r,
            pricing=Pricing(input_per_mtok=3.0, output_per_mtok=15.0),
        )
        expected = (1000 * 3.0 + 500 * 15.0) / 1_000_000
        assert _chat(provider).usage.cost_usd == pytest.approx(expected)
        provider = _provider(lambda req, r=response: r)
        assert _chat(provider).usage.cost_usd is None


def test_total_tokens_fallback_and_cached_clamp() -> None:
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 500},
    }
    provider = _provider(
        lambda req: _ok_response({"role": "assistant", "content": "x"}, usage)
    )
    result = _chat(provider)
    assert result.usage.total_tokens == 140  # omitted total -> prompt + completion
    assert result.usage.cached_tokens == 100  # clamped to prompt_tokens


def test_retry_after_naive_date_assumed_utc() -> None:
    future = datetime.now(UTC) + timedelta(seconds=60)
    asctime = future.strftime("%a %b %d %H:%M:%S %Y")  # legacy tz-less format
    provider = _provider(
        lambda req: _error_response(429, "slow", headers={"Retry-After": asctime})
    )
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
