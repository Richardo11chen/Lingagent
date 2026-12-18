"""Offline tests for the zero-I/O runtime configuration and assembly factory."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import threading
from typing import Any, cast

import httpx
import pytest

import lingagent
from lingagent.context import BatchThresholdStrategy, ContextStrategyRegistry
from lingagent.core.protocols import Provider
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
from lingagent.providers import AnthropicProvider, OpenAIChatProvider, ProviderRegistry
from lingagent.runtime import (
    AgentRuntime,
    ConfigError,
    RuntimeConfig,
    create_runtime,
    load_toml_config,
    resolve_runtime_config,
)
from lingagent.tools.bash import BashTool
from lingagent.tools.registry import ToolRegistry
from lingagent.trace import reconstruct_request


class _FakeShellBackend:
    os_name = "posix"

    def run(
        self,
        command: str,
        *,
        cwd: Path,
        output_file: Path,
        timeout_s: int,
        cancel: threading.Event | None = None,
        redact_env_keys: set[str] | None = None,
    ) -> ShellRunResult:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("ok\n", encoding="utf-8")
        return ShellRunResult(exit_code=0, output_file=output_file, output_preview="ok\n")


def _make_home_work(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    workdir = tmp_path / "work"
    workdir.mkdir()
    return home, workdir


def test_runtime_public_exports_and_toml_validation(tmp_path: Path) -> None:
    for sym in (
        "AgentRuntime",
        "AnthropicProvider",
        "BtwSession",
        "CheckpointRecord",
        "CheckpointStore",
        "ConfigError",
        "ContextStrategyRegistry",
        "GitCheckpointError",
        "GitShadowStore",
        "RewindResult",
        "RuntimeConfig",
        "WorkspaceRestoreResult",
        "WorkspaceSnapshot",
        "create_runtime",
        "default_context_strategy_registry",
        "load_toml_config",
        "resolve_runtime_config",
    ):
        assert sym in lingagent.__all__
        assert hasattr(lingagent, sym)
    assert lingagent.__all__[2:] == sorted(lingagent.__all__[2:])

    toml_ok = tmp_path / "good.toml"
    toml_ok.write_text(
        'model = "gpt-test"\nstream = false\ncontext_strategy = "pass_through"\n'
        'redact_env_keys = ["MY_SECRET", "GH_TOKEN"]\n',
        encoding="utf-8",
    )
    parsed = load_toml_config(toml_ok)
    assert parsed == {
        "model": "gpt-test",
        "stream": False,
        "context_strategy": "pass_through",
        "redact_env_keys": ("MY_SECRET", "GH_TOKEN"),
    }

    bad_tomls = [
        ('model = "m"\napi_key = "sk-secret"\n', "plaintext 'api_key' is forbidden"),
        ('model = "m"\nmax_tokens = 1024\n', "unknown configuration key"),
        ('model = "m"\nstream = "false"\n', "'stream' must be a boolean"),
        ('model = "m"\ncontext_strategy = "  "\n', "'context_strategy' must be a non-empty string"),
        ('model = "m"\nredact_env_keys = "MY_SECRET"\n', "must be a list of strings"),
        ('model = "m"\nredact_env_keys = [123]\n', "must be a non-empty string"),
        ('model = "m"\nredact_env_keys = ["  "]\n', "must be a non-empty string"),
    ]
    bad_path = tmp_path / "bad.toml"
    for content, match_text in bad_tomls:
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError, match=match_text):
            load_toml_config(bad_path)


def test_resolve_runtime_config_delayed_backfill_and_provider_rules(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)

    # Anthropic defaults api_key_env to ANTHROPIC_API_KEY and does NOT require base_url.
    cfg_anthropic = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"provider": "anthropic", "model": "claude-test"},
    )
    assert cfg_anthropic.api_key_env == "ANTHROPIC_API_KEY"
    assert cfg_anthropic.base_url is None
    assert cfg_anthropic.stream is True
    assert cfg_anthropic.context_strategy == "batch_threshold"
    assert cfg_anthropic.bash_max_timeout_s == 600
    assert cfg_anthropic.redact_env_keys == ()

    # Explicit base_url on anthropic still validates scheme.
    with pytest.raises(ConfigError, match="base_url must start"):
        resolve_runtime_config(
            workdir=workdir,
            env={},
            home=home,
            cwd=workdir,
            overrides={
                "provider": "anthropic",
                "model": "claude-test",
                "base_url": "ftp://proxy.test",
            },
        )

    # openai-compatible still requires base_url.
    with pytest.raises(ConfigError, match="requires 'base_url'"):
        resolve_runtime_config(
            workdir=workdir,
            env={},
            home=home,
            cwd=workdir,
            overrides={"provider": "openai-compatible", "model": "deepseek"},
        )

    # freehand profile delays backfill: bash_max_timeout_s=None, context_strategy="pass_through".
    cfg_freehand = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"profile": "freehand", "model": "gpt-test"},
    )
    assert cfg_freehand.api_key_env == "OPENAI_API_KEY"
    assert cfg_freehand.context_strategy == "pass_through"
    assert cfg_freehand.bash_max_timeout_s is None

    # Explicit overrides take priority over profile defaults.
    cfg_override = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_API_KEY_ENV": "MY_ENV_KEY"},
        home=home,
        cwd=workdir,
        overrides={
            "provider": "anthropic",
            "profile": "assisted",
            "model": "claude-test",
            "stream": False,
            "context_strategy": "pass_through",
        },
    )
    assert cfg_override.api_key_env == "MY_ENV_KEY"
    assert cfg_override.stream is False
    assert cfg_override.context_strategy == "pass_through"

    # redact_env_keys flows through as an additive tuple; empty list is legal.
    cfg_redact = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"model": "gpt-test", "redact_env_keys": ["MY_SECRET", "GH_TOKEN"]},
    )
    assert cfg_redact.redact_env_keys == ("MY_SECRET", "GH_TOKEN")
    # Python callers may pass tuples via overrides (TOML arrays arrive as lists).
    cfg_tuple = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"model": "gpt-test", "redact_env_keys": ("MY_SECRET",)},
    )
    assert cfg_tuple.redact_env_keys == ("MY_SECRET",)
    cfg_empty = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"model": "gpt-test", "redact_env_keys": []},
    )
    assert cfg_empty.redact_env_keys == ()


def test_create_runtime_wires_redact_env_keys_into_bash_tool(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    cfg = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"model": "gpt-test", "redact_env_keys": ["MY_SECRET", "GH_TOKEN"]},
    )
    runtime = create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        shell_backend_factory=lambda: _FakeShellBackend(),
    )
    try:
        # The full chain TOML -> RuntimeConfig -> BashTool must carry the keys;
        # coverage of the wiring line alone does not prove the kwarg is passed.
        registry = cast(ToolRegistry, runtime.agent._tools)
        bash = cast(BashTool, registry._tools["bash"])
        assert bash._redact_env_keys == frozenset({"MY_SECRET", "GH_TOKEN"})
    finally:
        runtime.close()


def test_create_runtime_status_line_is_freehand_only(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    for profile_name, expected in (("assisted", False), ("freehand", True)):
        cfg = resolve_runtime_config(
            workdir=workdir,
            env={},
            home=home,
            cwd=workdir,
            overrides={"model": "gpt-test", "profile": profile_name},
        )
        runtime = create_runtime(
            cfg,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )
        try:
            assert runtime.agent._profile.enable_status_line is expected
        finally:
            runtime.close()


def test_create_runtime_context_manager_stream_hooks_and_custom_strategy(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    (workdir / "note.txt").write_text("hello", encoding="utf-8")
    sess_dir = tmp_path / "sess"
    trace_dir = tmp_path / "trace"

    recorded_stream_flags: list[bool] = []
    created_providers: list[OpenAIChatProvider] = []
    turn_idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path": "note.txt"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "model": "gpt-test",
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
                ],
                "model": "gpt-test",
            },
        )

    transport = httpx.MockTransport(handler)
    reg = ProviderRegistry()

    def build_provider(**kwargs: Any) -> Provider:
        recorded_stream_flags.append(bool(kwargs.get("stream")))
        p = OpenAIChatProvider(transport=transport, **kwargs)
        created_providers.append(p)
        return p

    reg.register("openai", build_provider)

    class _CustomStrategy:
        name = "custom_strat"

        def maybe_compact(
            self,
            items: list[dict[str, Any]],
            *,
            context_tokens: int,
            context_window: int | None,
            provider: Provider,
            force: bool = False,
            focus: str | None = None,
        ) -> CompactionResult | None:
            return None

    strategy_calls: list[tuple[str, Path]] = []
    strat_reg = ContextStrategyRegistry()

    def build_custom_strategy(*, output_dir: Path) -> _CustomStrategy:
        strategy_calls.append(("custom_strat", output_dir))
        return _CustomStrategy()

    strat_reg.register("custom_strat", build_custom_strategy)

    class _RecordingHook:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def before_tool(self, name: str, args: dict[str, Any], ctx: Any) -> HookDecision:
            self.seen.append(f"before:{name}")
            return HookDecision(allow=False, reason="blocked by runtime hook")

        def after_tool(self, name: str, args: dict[str, Any], result: ToolResult, ctx: Any) -> None:
            self.seen.append(f"after:{name}")

    hook = _RecordingHook()
    events: list[AgentEvent] = []
    warnings: list[str] = []

    cfg = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        session_dir=sess_dir,
        trace_dir=trace_dir,
        overrides={
            "model": "gpt-test",
            "stream": False,
            "context_strategy": "custom_strat",
        },
    )

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        on_event=events.append,
        on_trace_warning=warnings.append,
        provider_registry=reg,
        strategy_registry=strat_reg,
        tool_hooks=[hook],
        shell_backend_factory=lambda: _FakeShellBackend(),
    ) as rt:
        assert isinstance(rt, AgentRuntime)
        assert recorded_stream_flags == [False]
        assert strategy_calls == [("custom_strat", sess_dir / "log" / "outputs")]
        assert isinstance(rt.agent._strategy, _CustomStrategy)
        res = rt.agent.run("read note", cancel=None)
        assert res.status == "completed"
        assert res.final_text == "done"
        assert hook.seen == ["before:read_file"]
        assert any(
            m.get("role") == "tool" and "blocked by runtime hook" in str(m.get("content", ""))
            for m in rt.agent.store.load()
        )
        assert any(e.type == "tool_end" and e.data.get("is_error") for e in events)
        # Verify on_trace_warning wiring when trace write hits an I/O error.
        (trace_dir / "requests.jsonl").unlink()
        (trace_dir / "requests.jsonl").mkdir()
        rt.agent.run("warn trace")
        assert any("CallTrace.on_wire_request failed" in w for w in warnings)
        assert not created_providers[0]._client.is_closed

    assert created_providers[0]._client.is_closed

    # Built-in strategy dispatch works without strategy_registry.
    cfg_batch = resolve_runtime_config(
        workdir=workdir, env={}, home=home, cwd=workdir, overrides={"model": "gpt-test"}
    )
    with create_runtime(
        cfg_batch,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=reg,
        shell_backend_factory=lambda: _FakeShellBackend(),
    ) as rt_b:
        assert isinstance(rt_b.agent._strategy, BatchThresholdStrategy)


def test_create_runtime_cleans_up_provider_on_mid_assembly_failure(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    created: list[OpenAIChatProvider] = []
    reg = ProviderRegistry()
    reg.register(
        "openai",
        lambda **kwargs: (
            created.append(
                OpenAIChatProvider(
                    transport=httpx.MockTransport(lambda req: httpx.Response(200)), **kwargs
                )
            )
            or created[-1]
        ),
    )

    # Unknown context_strategy fails BEFORE creating provider or session/trace dirs.
    bad_strat_sess = tmp_path / "sess-bad-strat"
    bad_strat_trace = tmp_path / "trace-bad-strat"
    cfg_bad_strat = RuntimeConfig(
        profile="assisted",
        provider="openai",
        model="gpt-test",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        vendor=None,
        timeout_s=30.0,
        max_turns=5,
        context_window=None,
        tool_output_max_chars=40_000,
        bash_max_timeout_s=600,
        allow_outside_workdir=False,
        workdir=workdir,
        session_dir=bad_strat_sess,
        trace_dir=bad_strat_trace,
        context_strategy="nonexistent",
    )
    with pytest.raises(
        ConfigError,
        match=r"Unsupported context_strategy: .*batch_threshold, pass_through",
    ):
        create_runtime(
            cfg_bad_strat,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=reg,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )
    assert created == []
    assert not bad_strat_sess.exists()
    assert not bad_strat_trace.exists()

    # Corrupt trace dir fails AFTER provider creation -> provider pool must still be closed.
    bad_trace = tmp_path / "corrupt-trace"
    bad_trace.mkdir()
    (bad_trace / "requests.jsonl").write_text(
        "{bad line\n" + '{"seq": 0, "message_hashes": [], "top_fields": []}\n',
        encoding="utf-8",
    )
    cfg_bad_trace = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        session_dir=tmp_path / "sess-cleanup",
        trace_dir=bad_trace,
        overrides={"model": "gpt-test"},
    )
    with pytest.raises(ConfigError, match="Failed to initialize trace directory"):
        create_runtime(
            cfg_bad_trace,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=reg,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )
    assert len(created) == 1
    assert created[0]._client.is_closed


def test_create_runtime_direct_config_guards_and_path_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workdir = _make_home_work(tmp_path)
    reg = ProviderRegistry()
    reg.register(
        "openai",
        lambda **kwargs: OpenAIChatProvider(
            transport=httpx.MockTransport(lambda req: httpx.Response(200)), **kwargs
        ),
    )
    reg.register(
        "openai-compatible",
        lambda **kwargs: OpenAIChatProvider(
            transport=httpx.MockTransport(lambda req: httpx.Response(200)),
            **{"name": "openai-compatible", **kwargs},
        ),
    )

    # 1. Direct RuntimeConfig with resume=True requires existing session_dir + transcript.json.
    for bad_sess in (None, tmp_path / "missing-resume-sess"):
        cfg_bad_resume = RuntimeConfig(
            profile="assisted",
            provider="openai",
            model="gpt-test",
            base_url=None,
            api_key_env="OPENAI_API_KEY",
            vendor=None,
            timeout_s=30.0,
            max_turns=5,
            context_window=None,
            tool_output_max_chars=40_000,
            bash_max_timeout_s=600,
            allow_outside_workdir=False,
            workdir=workdir,
            session_dir=bad_sess,
            resume=True,
            trace_dir=tmp_path / "trace-unused",
        )
        with pytest.raises(ConfigError, match="Cannot resume session"):
            create_runtime(
                cfg_bad_resume,
                env={"OPENAI_API_KEY": "sk-test"},
                home=home,
                provider_registry=reg,
                shell_backend_factory=lambda: _FakeShellBackend(),
            )

    # 2. Direct RuntimeConfig with openai-compatible and base_url=None fails fast.
    cfg_missing_url = RuntimeConfig(
        profile="assisted",
        provider="openai-compatible",
        model="deepseek",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        vendor=None,
        timeout_s=30.0,
        max_turns=5,
        context_window=None,
        tool_output_max_chars=40_000,
        bash_max_timeout_s=600,
        allow_outside_workdir=False,
        workdir=workdir,
        session_dir=tmp_path / "sess-compat",
        trace_dir=tmp_path / "trace-compat",
    )
    with pytest.raises(ConfigError, match="requires 'base_url'"):
        create_runtime(
            cfg_missing_url,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=reg,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )

    # 3. TypeError / ValueError from strategy & provider registries map cleanly to ConfigError.
    bad_strat_reg = ContextStrategyRegistry()
    bad_strat_reg.register("batch_threshold", lambda: BatchThresholdStrategy(output_dir=None))
    cfg_ok = RuntimeConfig(
        profile="assisted",
        provider="openai",
        model="gpt-test",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        vendor=None,
        timeout_s=30.0,
        max_turns=5,
        context_window=None,
        tool_output_max_chars=40_000,
        bash_max_timeout_s=600,
        allow_outside_workdir=False,
        workdir=workdir,
        session_dir=tmp_path / "sess-typeerr",
        trace_dir=tmp_path / "trace-typeerr",
    )
    # Direct construction consumes the dataclass default: empty additive list.
    assert cfg_ok.redact_env_keys == ()
    with pytest.raises(ConfigError, match="Unsupported context_strategy"):
        create_runtime(
            cfg_ok,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=reg,
            strategy_registry=bad_strat_reg,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )

    bad_prov_reg = ProviderRegistry()
    bad_prov_reg.register(
        "openai",
        lambda *, api_key, model, timeout_s: OpenAIChatProvider(api_key=api_key, model=model),
    )
    with pytest.raises(ConfigError, match="Failed to initialize provider"):
        create_runtime(
            cfg_ok,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=bad_prov_reg,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )

    # 4. Relative session_dir / trace_dir normalized to resolved absolute paths on AgentRuntime.
    base_dir = tmp_path / "relbase"
    base_dir.mkdir()
    monkeypatch.chdir(base_dir)
    rel_work = base_dir / "work"
    rel_work.mkdir()
    cfg_rel = RuntimeConfig(
        profile="assisted",
        provider="openai",
        model="gpt-test",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        vendor=None,
        timeout_s=30.0,
        max_turns=5,
        context_window=None,
        tool_output_max_chars=40_000,
        bash_max_timeout_s=600,
        allow_outside_workdir=False,
        workdir=rel_work,
        session_dir=Path("rel-sess"),
        trace_dir=Path("rel-trace"),
    )
    with create_runtime(
        cfg_rel,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=reg,
        shell_backend_factory=lambda: _FakeShellBackend(),
    ) as rt_rel:
        assert rt_rel.session_dir.is_absolute()
        assert rt_rel.output_dir.is_absolute()
        assert rt_rel.trace_dir.is_absolute()
        assert rt_rel.session_dir == (base_dir / "rel-sess").resolve(strict=False)
        assert rt_rel.trace_dir == (base_dir / "rel-trace").resolve(strict=False)


def _anthropic_sse_response(
    *,
    input_tokens: int,
    cache_read_input_tokens: int,
    cache_creation_input_tokens: int,
    output_tokens: int,
    text_chunks: list[str],
    stop_reason: str = "end_turn",
) -> httpx.Response:
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_seam",
                "model": "claude-test",
                "role": "assistant",
                "content": [],
                "usage": {
                    "input_tokens": input_tokens,
                    "cache_read_input_tokens": cache_read_input_tokens,
                    "cache_creation_input_tokens": cache_creation_input_tokens,
                },
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ]
    for piece in text_chunks:
        events.append(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": piece},
            }
        )
    events.extend(
        [
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason},
                "usage": {"output_tokens": output_tokens},
            },
            {"type": "message_stop"},
        ]
    )
    payload = "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=payload.encode("utf-8"),
    )


def test_seam_create_runtime_anthropic_stream_batch_compaction_and_trace(tmp_path: Path) -> None:
    """Seam Test #2: AnthropicProvider(stream=True) + BatchThreshold + CallTrace via runtime."""
    home, workdir = _make_home_work(tmp_path)
    sess_dir = tmp_path / "sess-ant"
    trace_dir = tmp_path / "trace-ant"

    cfg = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        session_dir=sess_dir,
        trace_dir=trace_dir,
        overrides={
            "provider": "anthropic",
            "model": "claude-test",
            "profile": "assisted",
            "context_window": 2000,
            "stream": True,
        },
    )
    assert cfg.api_key_env == "ANTHROPIC_API_KEY"
    assert cfg.base_url is None
    assert cfg.context_strategy == "batch_threshold"
    assert cfg.stream is True

    captured_bodies: list[dict[str, Any]] = []
    turn1_long_text = "Detailed plan segment. " * 200  # ~4600 chars (~1150 est tokens > keep=1000)

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/messages")
        assert req.headers.get("x-api-key") == "sk-ant-seam"
        assert req.headers.get("anthropic-version") == "2023-06-01"
        body = json.loads(req.content.decode("utf-8"))
        assert body.get("stream") is True
        msgs = body.get("messages", [])
        # Enforce strict Anthropic alternation and no empty text blocks (would 400 on real API).
        for idx, msg in enumerate(msgs):
            if idx > 0 and msgs[idx - 1].get("role") == msg.get("role"):
                return httpx.Response(
                    400,
                    json={
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "roles must alternate",
                        },
                    },
                )
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        assert blk.get("text") != ""
            elif isinstance(content, str):
                assert content != ""

        captured_bodies.append(body)
        req_num = len(captured_bodies)
        if req_num == 1:
            tools = body.get("tools", [])
            assert len(tools) == 4
            assert all("input_schema" in t for t in tools)
            # prompt_tokens = 100 + 1100 + 500 = 1700 >= int(2000 * 0.80) = 1600.
            return _anthropic_sse_response(
                input_tokens=100,
                cache_read_input_tokens=1100,
                cache_creation_input_tokens=500,
                output_tokens=200,
                text_chunks=[turn1_long_text],
            )
        if req_num == 2:
            # Step B summary compaction call (on_delta=None still streams; tools must be absent/[]).
            assert not body.get("tools")
            return _anthropic_sse_response(
                input_tokens=80,
                cache_read_input_tokens=20,
                cache_creation_input_tokens=0,
                output_tokens=30,
                text_chunks=["<summary>\nTurn 1 discussed project plan.\n</summary>"],
            )
        if req_num == 3:
            # Disk transcript has [user(<summary>), user("turn 2 follow-up")]; provider must merge.
            assert len(msgs) == 1
            assert msgs[0]["role"] == "user"
            blocks = msgs[0]["content"]
            assert isinstance(blocks, list)
            assert len(blocks) == 2
            assert "Turn 1 discussed project plan." in blocks[0]["text"]
            assert blocks[1]["text"].startswith("turn 2 follow-up")
            return _anthropic_sse_response(
                input_tokens=120,
                cache_read_input_tokens=60,
                cache_creation_input_tokens=20,
                output_tokens=40,
                text_chunks=["Final ", "answer."],
            )
        raise AssertionError(f"Unexpected request #{req_num}")

    transport = httpx.MockTransport(handler)
    reg = ProviderRegistry()
    reg.register("anthropic", lambda **kwargs: AnthropicProvider(transport=transport, **kwargs))

    events: list[AgentEvent] = []
    with create_runtime(
        cfg,
        env={"ANTHROPIC_API_KEY": "sk-ant-seam"},
        home=home,
        on_event=events.append,
        provider_registry=reg,
        shell_backend_factory=lambda: _FakeShellBackend(),
    ) as rt:
        assert isinstance(rt.agent._strategy, BatchThresholdStrategy)

        res1 = rt.agent.run("turn 1 question")
        assert res1.status == "completed"
        assert res1.usage.prompt_tokens == 1700
        assert res1.usage.cached_tokens == 1100
        assert res1.usage.completion_tokens == 200
        assert res1.usage.total_tokens == 1900
        assert rt.agent.last_prompt_tokens == 1700

        res2 = rt.agent.run("turn 2 follow-up")
        assert res2.status == "completed"
        assert res2.final_text == "Final answer."
        assert res2.usage.prompt_tokens == 300
        assert res2.usage.cached_tokens == 80
        assert res2.usage.completion_tokens == 70
        assert res2.usage.total_tokens == 370
        assert rt.agent.last_prompt_tokens == 200

    assert len(captured_bodies) == 3

    # on_event received live streaming deltas, while CallTrace events.jsonl stays free of llm_delta.
    delta_texts = [
        e.data["text"] for e in events if e.type == "llm_delta" and e.data.get("kind") == "text"
    ]
    assert delta_texts == [turn1_long_text, "Final ", "answer."]

    persisted_events = [
        json.loads(line)
        for line in (trace_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(ev["type"] != "llm_delta" for ev in persisted_events)

    # CallTrace reconstructs main-loop wire bodies losslessly (summary skips on_wire_request).
    assert reconstruct_request(trace_dir, 0) == captured_bodies[0]
    assert reconstruct_request(trace_dir, 1) == captured_bodies[2]

    summary = json.loads((trace_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["provider"] == "anthropic"
    assert summary["compactions"] == 1
    assert summary["tokens"] == {
        "prompt_tokens": 2000,
        "completion_tokens": 270,
        "total_tokens": 2270,
        "cached_tokens": 1180,
    }

    # Verify provider_registry=None constructs AnthropicProvider via default_provider_registry()
    # offline without making any network request and releases its httpx.Client on exit.
    cfg_default_ant = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        session_dir=tmp_path / "sess-ant-default",
        trace_dir=tmp_path / "trace-ant-default",
        overrides={
            "provider": "anthropic",
            "model": "claude-test",
            "stream": True,
        },
    )
    with create_runtime(
        cfg_default_ant,
        env={"ANTHROPIC_API_KEY": "sk-ant-seam"},
        home=home,
        shell_backend_factory=lambda: _FakeShellBackend(),
    ) as rt_default:
        assert isinstance(rt_default.agent._provider, AnthropicProvider)
        assert rt_default.agent._provider.stream is True
        assert isinstance(rt_default.agent._strategy, BatchThresholdStrategy)
        assert not rt_default.agent._provider._client.is_closed
    assert rt_default.agent._provider._client.is_closed


# --- thinking effort (issue #54) ---


def test_thinking_effort_public_type_export() -> None:
    assert "ThinkingEffort" in lingagent.__all__
    assert hasattr(lingagent, "ThinkingEffort")


class _BareProvider:
    """Third-party provider without the thinking-effort surface."""

    name = "bare"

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
        raise AssertionError("no requests expected in this test")


def test_thinking_effort_config_chain_priority_and_validation(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)

    cfg_default = resolve_runtime_config(
        workdir=workdir, env={}, home=home, cwd=workdir, overrides={"model": "gpt-test"}
    )
    assert cfg_default.thinking_effort == "off"

    toml_path = workdir / "lingagent.toml"
    toml_path.write_text('model = "gpt-test"\nthinking_effort = "high"\n', encoding="utf-8")
    cfg_toml = resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)
    assert cfg_toml.thinking_effort == "high"

    cfg_env = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_THINKING_EFFORT": "low"},
        home=home,
        cwd=workdir,
    )
    assert cfg_env.thinking_effort == "low"

    cfg_override = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_THINKING_EFFORT": "low"},
        home=home,
        cwd=workdir,
        overrides={"thinking_effort": "medium"},
    )
    assert cfg_override.thinking_effort == "medium"

    # Blank env values are ignored; the TOML layer stays in effect.
    cfg_blank = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_THINKING_EFFORT": "   "},
        home=home,
        cwd=workdir,
    )
    assert cfg_blank.thinking_effort == "high"

    with pytest.raises(ConfigError, match="Unsupported thinking_effort 'bogus'"):
        resolve_runtime_config(
            workdir=workdir,
            env={},
            home=home,
            cwd=workdir,
            overrides={"thinking_effort": "bogus"},
        )

    toml_path.write_text('model = "gpt-test"\nthinking_effort = "bogus"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Unsupported thinking_effort"):
        resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)

    toml_path.write_text('model = "gpt-test"\nthinking_effort = 3\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="'thinking_effort' must be a non-empty string"):
        resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)


def test_create_runtime_passes_thinking_effort_only_when_non_default(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    captured: list[dict[str, Any]] = []
    registry = ProviderRegistry()

    def factory(**kwargs: Any) -> OpenAIChatProvider:
        captured.append(dict(kwargs))
        return OpenAIChatProvider(**kwargs)

    registry.register("openai", factory)
    for effort, should_pass in (("off", False), ("high", True)):
        cfg = resolve_runtime_config(
            workdir=workdir,
            env={},
            home=home,
            cwd=workdir,
            overrides={"model": "gpt-test", "thinking_effort": effort},
        )
        runtime = create_runtime(
            cfg,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            shell_backend_factory=lambda: _FakeShellBackend(),
            provider_registry=registry,
        )
        try:
            assert ("thinking_effort" in captured[-1]) is should_pass
            assert runtime.thinking_effort == effort
            if should_pass:
                assert captured[-1]["thinking_effort"] == "high"
        finally:
            runtime.close()


def test_runtime_thinking_effort_delegation_and_provider_guard(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    cfg = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"model": "gpt-test", "thinking_effort": "high"},
    )
    runtime = create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        shell_backend_factory=lambda: _FakeShellBackend(),
    )
    try:
        assert runtime.thinking_effort == "high"
        runtime.set_thinking_effort("low")
        assert runtime.thinking_effort == "low"
        with pytest.raises(ValueError, match="thinking_effort"):
            runtime.set_thinking_effort("bogus")
        assert runtime.thinking_effort == "low"
        # Provider-less runtime fails loudly on both read and switch.
        provider = runtime._provider
        runtime._provider = None
        with pytest.raises(RuntimeError):
            runtime.set_thinking_effort("low")
        with pytest.raises(RuntimeError):
            _ = runtime.thinking_effort
        runtime._provider = provider
    finally:
        runtime.close()


def test_runtime_thinking_effort_unsupported_third_party_provider(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)
    registry = ProviderRegistry()
    registry.register("bare", lambda **kwargs: _BareProvider())
    cfg = resolve_runtime_config(
        workdir=workdir,
        env={},
        home=home,
        cwd=workdir,
        overrides={"model": "m", "provider": "bare"},
    )
    runtime = create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        shell_backend_factory=lambda: _FakeShellBackend(),
        provider_registry=registry,
    )
    try:
        # Default off assembles without the kwarg; reads report off.
        assert runtime.thinking_effort == "off"
        with pytest.raises(RuntimeError, match="does not support thinking effort"):
            runtime.set_thinking_effort("low")
    finally:
        runtime.close()


# --- permission mode (issue #60) ---


def test_permission_mode_config_chain_priority_and_validation(tmp_path: Path) -> None:
    home, workdir = _make_home_work(tmp_path)

    cfg_default = resolve_runtime_config(
        workdir=workdir, env={}, home=home, cwd=workdir, overrides={"model": "gpt-test"}
    )
    assert cfg_default.permission_mode == "auto"

    toml_path = workdir / "lingagent.toml"
    toml_path.write_text('model = "gpt-test"\npermission_mode = "turbo"\n', encoding="utf-8")
    cfg_toml = resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)
    assert cfg_toml.permission_mode == "turbo"

    cfg_env = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_PERMISSION_MODE": "request-review"},
        home=home,
        cwd=workdir,
    )
    assert cfg_env.permission_mode == "request-review"

    cfg_override = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_PERMISSION_MODE": "request-review"},
        home=home,
        cwd=workdir,
        overrides={"permission_mode": "auto"},
    )
    assert cfg_override.permission_mode == "auto"

    # Blank env values are ignored; the TOML layer stays in effect.
    cfg_blank = resolve_runtime_config(
        workdir=workdir,
        env={"LINGAGENT_PERMISSION_MODE": "   "},
        home=home,
        cwd=workdir,
    )
    assert cfg_blank.permission_mode == "turbo"

    with pytest.raises(ConfigError, match="Unsupported permission_mode 'bogus'"):
        resolve_runtime_config(
            workdir=workdir,
            env={},
            home=home,
            cwd=workdir,
            overrides={"permission_mode": "bogus"},
        )

    toml_path.write_text('model = "gpt-test"\npermission_mode = "bogus"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Unsupported permission_mode"):
        resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)

    toml_path.write_text('model = "gpt-test"\npermission_mode = 3\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="'permission_mode' must be a non-empty string"):
        resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)
