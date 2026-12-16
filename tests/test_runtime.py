"""Offline tests for the zero-I/O runtime configuration and assembly factory."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import httpx
import pytest

import lingagent
from lingagent.context import BatchThresholdStrategy
from lingagent.core.protocols import ContextStrategy, Provider
from lingagent.core.types import (
    AgentEvent,
    CompactionResult,
    HookDecision,
    ShellRunResult,
    ToolResult,
)
from lingagent.providers import OpenAIChatProvider, ProviderRegistry
from lingagent.runtime import (
    AgentRuntime,
    ConfigError,
    RuntimeConfig,
    create_runtime,
    load_toml_config,
    resolve_runtime_config,
)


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
        "ConfigError",
        "RuntimeConfig",
        "create_runtime",
        "load_toml_config",
        "resolve_runtime_config",
    ):
        assert sym in lingagent.__all__
        assert hasattr(lingagent, sym)

    toml_ok = tmp_path / "good.toml"
    toml_ok.write_text(
        'model = "gpt-test"\nstream = false\ncontext_strategy = "pass_through"\n',
        encoding="utf-8",
    )
    parsed = load_toml_config(toml_ok)
    assert parsed == {
        "model": "gpt-test",
        "stream": False,
        "context_strategy": "pass_through",
    }

    bad_tomls = [
        ('model = "m"\napi_key = "sk-secret"\n', "plaintext 'api_key' is forbidden"),
        ('model = "m"\nmax_tokens = 1024\n', "unknown configuration key"),
        ('model = "m"\nstream = "false"\n', "'stream' must be a boolean"),
        ('model = "m"\ncontext_strategy = "  "\n', "'context_strategy' must be a non-empty string"),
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

    class _CustomStrategyRegistry:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Path]] = []

        def create(self, name: str, /, **kwargs: Any) -> ContextStrategy:
            self.calls.append((name, kwargs["output_dir"]))
            if name == "custom_strat":
                return _CustomStrategy()
            raise ValueError(f"Unknown strategy: {name}")

    class _RecordingHook:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def before_tool(self, name: str, args: dict[str, Any], ctx: Any) -> HookDecision:
            self.seen.append(f"before:{name}")
            return HookDecision(allow=False, reason="blocked by runtime hook")

        def after_tool(self, name: str, args: dict[str, Any], result: ToolResult, ctx: Any) -> None:
            self.seen.append(f"after:{name}")

    strat_reg = _CustomStrategyRegistry()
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
        assert strat_reg.calls == [("custom_strat", sess_dir / "log" / "outputs")]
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

    # Unknown context_strategy fails BEFORE creating provider or session artifacts.
    bad_strat_sess = tmp_path / "sess-bad-strat"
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
        trace_dir=tmp_path / "trace-bad-strat",
        context_strategy="nonexistent",
    )
    with pytest.raises(ConfigError, match="Unsupported context_strategy"):
        create_runtime(
            cfg_bad_strat,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=reg,
            shell_backend_factory=lambda: _FakeShellBackend(),
        )
    assert created == []
    assert not bad_strat_sess.exists()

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

    # 3. TypeError from mismatched custom provider / strategy factory maps to ConfigError.
    class _BadStratReg:
        def create(self, name: str) -> ContextStrategy:
            return BatchThresholdStrategy(output_dir=None)

    bad_strat_reg = _BadStratReg()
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
    with pytest.raises(ConfigError, match="Unsupported context_strategy"):
        create_runtime(
            cfg_ok,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=reg,
            strategy_registry=bad_strat_reg,  # type: ignore[arg-type]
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
