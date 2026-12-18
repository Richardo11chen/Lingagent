"""Offline unit tests for lingagent.prompts and lingagent.cli.main."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import fields
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any

import httpx
import pytest

import lingagent
from lingagent.cli.main import (
    ConfigError,
    _build_arg_parser,
    _eof_key_hint,
    _EventRenderer,
    _print_run_result,
    _run_with_sigint_cancel,
    load_config,
    main,
)
from lingagent.context import BatchThresholdStrategy, FileTranscriptStore, PassThroughStrategy
from lingagent.core.io import PathAccessError, atomic_write_bytes
from lingagent.core.types import AgentEvent, AgentRunResult, AuthError, ShellRunResult, Usage
from lingagent.prompts import load_prompt
from lingagent.providers import OpenAIChatProvider, ProviderRegistry
from lingagent.runtime import (
    RuntimeConfig,
    create_runtime,
    resolve_runtime_config,
    resolve_session_target,
    summarize_fork_boundary,
)
from lingagent.trace import reconstruct_request


class FakeShellBackend:
    """Offline ShellBackend stub for CLI assembly and tool dispatch tests."""

    os_name = "posix"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "command": command,
                "cwd": cwd,
                "output_file": output_file,
                "timeout_s": timeout_s,
                "cancel": cancel,
                "redact_env_keys": redact_env_keys,
            }
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("ok\n", encoding="utf-8")
        return ShellRunResult(exit_code=0, output_file=output_file, output_preview="ok\n")


def _ok_response(message: dict[str, Any], usage: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "model": "gpt-test",
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _json_to_sse_response(data: dict[str, Any]) -> httpx.Response:
    chunks: list[str] = []
    choices = data.get("choices") or []
    model = data.get("model")
    if choices:
        choice = choices[0]
        msg = choice.get("message") or {}
        delta: dict[str, Any] = {"role": msg.get("role", "assistant")}
        if msg.get("content") is not None:
            delta["content"] = msg["content"]
        if msg.get("tool_calls"):
            delta["tool_calls"] = [
                {
                    "index": idx,
                    "id": tc.get("id", ""),
                    "type": tc.get("type", "function"),
                    "function": tc.get("function", {}),
                }
                for idx, tc in enumerate(msg["tool_calls"])
            ]
        event_obj = {
            "model": model,
            "choices": [{"delta": delta, "finish_reason": choice.get("finish_reason")}],
        }
        chunks.append(f"data: {json.dumps(event_obj)}\n\n")
    if "usage" in data:
        usage_obj = {"model": model, "choices": [], "usage": data["usage"]}
        chunks.append(f"data: {json.dumps(usage_obj)}\n\n")
    chunks.append("data: [DONE]\n\n")
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content="".join(chunks).encode("utf-8"),
    )


def _mock_registry(
    handler: Callable[[httpx.Request], httpx.Response],
    created_providers: list[OpenAIChatProvider] | None = None,
) -> ProviderRegistry:
    def wrapped_handler(req: httpx.Request) -> httpx.Response:
        resp = handler(req)
        if resp.status_code == 200 and "text/event-stream" not in resp.headers.get(
            "content-type", ""
        ):
            try:
                req_body = json.loads(req.content)
            except ValueError:
                req_body = {}
            if isinstance(req_body, dict) and req_body.get("stream") is True:
                return _json_to_sse_response(resp.json())
        return resp

    transport = httpx.MockTransport(wrapped_handler)
    registry = ProviderRegistry()

    def build_openai(**kwargs: Any) -> OpenAIChatProvider:
        p = OpenAIChatProvider(transport=transport, **kwargs)
        if created_providers is not None:
            created_providers.append(p)
        return p

    def build_compat(**kwargs: Any) -> OpenAIChatProvider:
        p = OpenAIChatProvider(**{"name": "openai-compatible", "transport": transport, **kwargs})
        if created_providers is not None:
            created_providers.append(p)
        return p

    registry.register("openai", build_openai)
    registry.register("openai-compatible", build_compat)
    return registry


def _make_home_and_work(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    workdir = tmp_path / "work"
    workdir.mkdir()
    return home, workdir


# --- prompts & facade boundary ---


def test_load_prompt_assisted_and_validation() -> None:
    text = load_prompt("assisted.md")
    assert "read_file" in text
    assert "edit_file" in text
    assert "write_file" in text
    # Must stay OS-agnostic so BashTool.description owns shell specifics.
    assert "Git Bash" not in text
    assert "/bin/bash" not in text

    for bad_name in ("", "../secret.md", "sub/a.md", "sub\\a.md", ".", ".."):
        with pytest.raises(ValueError):
            load_prompt(bad_name)

    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent.md")


def test_cli_not_leaked_to_top_level_all() -> None:
    for sym in ("main", "CLIConfig", "load_config", "load_prompt"):
        assert sym not in lingagent.__all__
    assert "ConfigError" in lingagent.__all__


# --- config precedence & strict TOML validation ---


def test_config_precedence_and_dual_user_toml(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    user_dir = home / ".lingagent"
    user_dir.mkdir()
    # Both config.toml and lingagent.toml present: config.toml wins exclusively (no merge).
    (user_dir / "lingagent.toml").write_text(
        'model = "from-user-fallback"\nmax_turns = 10\n', encoding="utf-8"
    )
    (user_dir / "config.toml").write_text(
        (
            'provider = "openai"\n'
            'model = "from-user-primary"\n'
            'api_key_env = "USER_KEY"\n'
            "max_turns = 20\n"
            "allow_outside_workdir = true\n"
        ),
        encoding="utf-8",
    )
    (workdir / "lingagent.toml").write_text(
        'model = "from-project"\nmax_turns = 30\nallow_outside_workdir = false\n',
        encoding="utf-8",
    )

    env = {
        "LINGAGENT_MODEL": "from-env",
        "LINGAGENT_VENDOR": "  ",  # empty/whitespace env must NOT overwrite lower layers
    }
    cfg = load_config(
        ["--workdir", str(workdir), "--allow-outside-workdir", "--max-turns", "40"],
        env=env,
        home=home,
        cwd=workdir,
    )
    assert cfg.model == "from-env"
    assert cfg.max_turns == 40
    assert cfg.api_key_env == "USER_KEY"  # from user config.toml; lingagent.toml ignored
    assert cfg.vendor is None
    assert cfg.allow_outside_workdir is True  # CLI overrode project false

    # --no-allow-outside-workdir overrides TOML true; empty LINGAGENT_MODEL keeps TOML.
    (workdir / "lingagent.toml").unlink()
    cfg2 = load_config(
        ["--workdir", str(workdir), "--no-allow-outside-workdir"],
        env={"LINGAGENT_MODEL": ""},
        home=home,
        cwd=workdir,
    )
    assert cfg2.model == "from-user-primary"
    assert cfg2.allow_outside_workdir is False

    # Fallback to ~/.lingagent/lingagent.toml when config.toml is absent.
    (user_dir / "config.toml").unlink()
    cfg3 = load_config(["--workdir", str(workdir)], env={}, home=home, cwd=workdir)
    assert cfg3.model == "from-user-fallback"
    assert cfg3.max_turns == 10

    # Relative --workdir / --session-dir resolve against explicit cwd (not os.getcwd())
    # and whitespace around string values is stripped cleanly.
    custom_cwd = tmp_path / "custom_cwd"
    sub_work = custom_cwd / "sub"
    sub_work.mkdir(parents=True)
    cfg4 = load_config(
        ["--workdir", "sub", "--session-dir", "./sess"],
        env={"LINGAGENT_MODEL": " gpt-trimmed ", "LINGAGENT_API_KEY_ENV": " CUSTOM_KEY "},
        home=home,
        cwd=custom_cwd,
    )
    assert cfg4.workdir == sub_work.resolve(strict=False)
    assert cfg4.session_dir == (custom_cwd / "sess").resolve(strict=False)
    assert cfg4.model == "gpt-trimmed"
    assert cfg4.api_key_env == "CUSTOM_KEY"


def test_load_config_forwards_all_runtime_fields(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    (workdir / "lingagent.toml").write_text(
        'model = "gpt-test"\nredact_env_keys = ["MY_SECRET", "GH_TOKEN"]\n',
        encoding="utf-8",
    )
    cfg = load_config(["--workdir", str(workdir)], env={}, home=home, cwd=workdir)
    # Regression: the hand-written field copy used to silently reset
    # redact_env_keys to (), disabling configured redaction on the CLI path.
    assert cfg.redact_env_keys == ("MY_SECRET", "GH_TOKEN")

    # Structural guard: every RuntimeConfig field must survive the CLI layer,
    # so future additions cannot be silently dropped again.
    rt_cfg = resolve_runtime_config(workdir=workdir, env={}, home=home, cwd=workdir)
    for f in fields(RuntimeConfig):
        assert getattr(cfg, f.name) == getattr(rt_cfg, f.name), f.name


def test_cli_mode_flag_and_routing_matrix(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    env = {"OPENAI_API_KEY": "sk-test"}
    base = ["--workdir", str(workdir), "--model", "gpt-test"]

    # --cli/--tui are CLI-only flags: parsed into CLIConfig, absent from RuntimeConfig.
    cfg = load_config(["--cli", *base], env=env, home=home, cwd=workdir)
    assert cfg.cli_mode is True
    assert cfg.tui_mode is False
    assert "cli_mode" not in {f.name for f in fields(RuntimeConfig)}
    assert "tui_mode" not in {f.name for f in fields(RuntimeConfig)}
    cfg_default = load_config(base, env=env, home=home, cwd=workdir)
    assert cfg_default.cli_mode is False
    assert cfg_default.tui_mode is False
    cfg_tui = load_config(["--tui", *base], env=env, home=home, cwd=workdir)
    assert cfg_tui.tui_mode is True
    # --cli and --tui are mutually exclusive (argparse exits 2).
    with pytest.raises(SystemExit) as exc_info:
        load_config(["--cli", "--tui", *base], env=env, home=home, cwd=workdir)
    assert exc_info.value.code == 2

    calls: list[dict[str, Any]] = []

    def fake_runner(config: RuntimeConfig, **kwargs: Any) -> int:
        calls.append({"config": config, **kwargs})
        return 0

    registry = _mock_registry(
        lambda req: _ok_response({"role": "assistant", "content": "reply ok"})
    )

    # Default (no -p, no flags) routes to the plain REPL; the TUI runner is untouched.
    code = main(
        base,
        env=env,
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        input_fn=lambda _: "/exit",
        provider_registry=registry,
        shell_backend_factory=FakeShellBackend,
        is_tty=lambda: True,
        tui_runner=fake_runner,
    )
    assert code == 0
    assert calls == []

    # --tui opts into the TUI runner with explicit scalars.
    code = main(
        ["--tui", *base, "--show-thinking"],
        env=env,
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        is_tty=lambda: True,
        tui_runner=fake_runner,
    )
    assert code == 0
    assert len(calls) == 1
    assert calls[0]["show_thinking"] is True
    assert calls[0]["env"] == env
    assert calls[0]["home"] == home
    assert isinstance(calls[0]["config"], RuntimeConfig)

    # --cli still routes to the plain REPL (compat flag); the TUI runner is never called.
    code = main(
        ["--cli", *base],
        env=env,
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        input_fn=lambda _: "/exit",
        provider_registry=registry,
        shell_backend_factory=FakeShellBackend,
        is_tty=lambda: True,
        tui_runner=fake_runner,
    )
    assert code == 0
    assert len(calls) == 1

    # -p wins over --tui: single-shot mode, still no TUI.
    code = main(
        ["--tui", *base, "-p", "hi"],
        env=env,
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        provider_registry=registry,
        shell_backend_factory=FakeShellBackend,
        is_tty=lambda: True,
        tui_runner=fake_runner,
    )
    assert code == 0
    assert len(calls) == 1


def test_tui_guards_fire_before_runtime_assembly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    env = {"OPENAI_API_KEY": "sk-test"}
    base = ["--workdir", str(workdir), "--model", "gpt-test"]
    runner_calls: list[int] = []

    def spy_runner(*args: Any, **kwargs: Any) -> int:
        runner_calls.append(1)
        return 0

    # Non-TTY: exact message, exit 2, zero session/trace residue under home.
    err = io.StringIO()
    code = main(
        ["--tui", *base],
        env=env,
        home=home,
        out=io.StringIO(),
        err=err,
        is_tty=lambda: False,
        tui_runner=spy_runner,
    )
    assert code == 2
    assert err.getvalue() == (
        "Error: TUI requires an interactive terminal (TTY). "
        "Run without --tui for the plain REPL or -p/--prompt for single-shot mode.\n"
    )
    assert not (home / ".lingagent").exists()
    assert runner_calls == []

    # Missing textual: the dependency guard fires first even when also non-TTY.
    real_import_module = importlib.import_module

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "textual" or name.startswith("textual."):
            raise ImportError(f"blocked: {name}")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", blocked_import)
    err2 = io.StringIO()
    code = main(
        ["--tui", *base],
        env=env,
        home=home,
        out=io.StringIO(),
        err=err2,
        is_tty=lambda: False,
        tui_runner=spy_runner,
    )
    assert code == 2
    assert err2.getvalue() == (
        "Error: TUI requires optional dependencies. Install with: "
        'pip install "lingagent[tui]" (or pass --cli for plain terminal mode).\n'
    )
    assert not (home / ".lingagent").exists()
    assert runner_calls == []


def test_runtime_session_helpers_exports_and_behavior(tmp_path: Path) -> None:
    import lingagent.runtime as rt_mod

    # Sunk helpers export from runtime only; the top-level facade stays SDK-only.
    assert "resolve_session_target" in rt_mod.__all__
    assert "summarize_fork_boundary" in rt_mod.__all__
    assert "_new_session_dir" not in rt_mod.__all__
    assert "resolve_session_target" not in lingagent.__all__
    assert "summarize_fork_boundary" not in lingagent.__all__

    home = tmp_path / "home"
    workdir = tmp_path / "work"
    workdir.mkdir()
    target = resolve_session_target("", home=home, workdir=workdir, trace_dir=None)
    assert target.parent == home / ".lingagent" / "sessions"
    with pytest.raises(ValueError, match="must not overlap"):
        resolve_session_target(str(workdir), home=home, workdir=workdir, trace_dir=None)
    trace = tmp_path / "trace"
    with pytest.raises(ValueError, match="must not overlap"):
        resolve_session_target(str(trace), home=home, workdir=workdir, trace_dir=trace)

    assert summarize_fork_boundary([], 0) == "<empty session>"
    preview = summarize_fork_boundary([{"role": "user", "content": "x" * 100}], 1)
    assert preview.startswith("after #0 (user): ")
    assert preview.endswith("...")
    # Remaining branches: invalid entry, tool_calls preview, empty content.
    assert summarize_fork_boundary(["not-a-dict"], 1) == "after #0 (invalid entry)"  # type: ignore[arg-type]
    tc_preview = summarize_fork_boundary(
        [{"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]}], 1
    )
    assert tc_preview == "after #0 (assistant): [tool_calls x2]"
    assert summarize_fork_boundary([{"role": "assistant", "content": "  "}], 1) == (
        "after #0 (assistant): (empty)"
    )


def test_tui_runner_imports_lazily(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lingagent.tui as tui_pkg

    home, workdir = _make_home_and_work(tmp_path)
    called: list[Any] = []

    def fake_run_tui(config: RuntimeConfig, **kwargs: Any) -> int:
        called.append(config)
        return 0

    # No tui_runner injection: main must take the real lazy-import branch.
    monkeypatch.setattr(tui_pkg, "run_tui", fake_run_tui)
    code = main(
        ["--tui", "--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        is_tty=lambda: True,
    )
    assert code == 0
    assert len(called) == 1
    assert isinstance(called[0], RuntimeConfig)


def test_help_text_and_empty_prompt_rejected(tmp_path: Path) -> None:
    help_text = _build_arg_parser().format_help()
    assert "reading and writing" in help_text

    home, workdir = _make_home_and_work(tmp_path)
    called = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _ok_response({"role": "assistant", "content": "nope"})

    for empty_prompt in ("", "   "):
        err = io.StringIO()
        code = main(
            ["--workdir", str(workdir), "--model", "gpt-test", "-p", empty_prompt],
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            out=io.StringIO(),
            err=err,
            provider_registry=_mock_registry(handler),
            shell_backend_factory=FakeShellBackend,
        )
        assert code == 2
        assert "--prompt" in err.getvalue()
    assert not called


def test_toml_whitelist_rejects_api_key_and_unknown_keys(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)

    bad_cases: list[tuple[str, str]] = [
        ('model = "m"\napi_key = "sk-secret"\n', "plaintext 'api_key' is forbidden"),
        ('model = "m"\nmax_turn = 5\n', "unknown configuration key"),
        ('model = "m"\nmax_cost_usd = 1.0\n', "unknown configuration key"),
        ('model = "m"\n[pricing]\ninput_per_mtok = 1.0\n', "unknown configuration key"),
        ('model = "m"\nmax_turns = true\n', "max_turns must be an int"),
        ('model = "m"\ntool_output_max_chars = 100\n', "tool_output_max_chars must be >= 1000"),
        ('model = "m"\nallow_outside_workdir = "yes"\n', "must be a boolean"),
        ("not = [valid toml", "failed to parse TOML"),
    ]
    for content, match_text in bad_cases:
        (workdir / "lingagent.toml").write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError, match=match_text):
            load_config(["--workdir", str(workdir)], env={}, home=home, cwd=workdir)


def test_cli_fail_fast_exit_code_2_errors(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    out, err = io.StringIO(), io.StringIO()

    # 1. Missing model
    code = main(["--cli", "--workdir", str(workdir)], env={}, home=home, out=out, err=err)
    assert code == 2
    assert "No model configured" in err.getvalue()

    # 2. Missing API key env
    err = io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test"],
        env={},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "OPENAI_API_KEY" in err.getvalue()

    # 3. openai-compatible without base_url
    err = io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--provider",
            "openai-compatible",
            "--model",
            "deepseek",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "base_url" in err.getvalue()

    # 4. Unsupported profile
    err = io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--profile", "unknown-profile", "--model", "m"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "Unsupported profile" in err.getvalue()

    # 5. workdir == home overlaps default ~/.lingagent/sessions & traces -> requires both overrides
    err = io.StringIO()
    code = main(
        ["--cli", "--workdir", str(home), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "--session-dir" in err.getvalue()

    ext_session = tmp_path / "ext-session"
    err = io.StringIO()
    code = main(
        ["--cli", "--workdir", str(home), "--session-dir", str(ext_session), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "--trace-dir" in err.getvalue()

    # Passing both --session-dir and --trace-dir outside workdir succeeds cleanly.
    ext_trace = tmp_path / "ext-trace"
    reg = _mock_registry(lambda req: _ok_response({"role": "assistant", "content": "hi"}))
    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--workdir",
            str(home),
            "--session-dir",
            str(ext_session),
            "--trace-dir",
            str(ext_trace),
            "--model",
            "gpt-test",
            "-p",
            "ping",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=reg,
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert out.getvalue().strip() == "hi"

    # 6. Invalid CLI numeric flags return exit code 2.
    for bad_flag in (["--timeout", "nan"], ["--max-turns", "0"]):
        err = io.StringIO()
        code_bad = main(
            ["--cli", "--workdir", str(workdir), "--model", "gpt-test", *bad_flag],
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            out=io.StringIO(),
            err=err,
        )
        assert code_bad == 2
        assert "Error: CLI:" in err.getvalue()


# --- assembly & single-shot (-p) execution ---


def test_bash_timeout_clamped_and_api_key_redaction_wired(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    cfg = load_config(
        [
            "--workdir",
            str(workdir),
            "--model",
            "gpt-test",
            "--api-key-env",
            "CUSTOM_KEY",
            "--bash-max-timeout",
            "30",
        ],
        env={"CUSTOM_KEY": "sk-custom"},
        home=home,
        cwd=workdir,
    )
    backend = FakeShellBackend()

    with create_runtime(
        cfg,
        env={"CUSTOM_KEY": "sk-custom"},
        home=home,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=lambda: backend,
    ) as rt:
        agent = rt.agent
        res = agent._tools.dispatch("bash", {"command": "echo hi"}, agent._tool_ctx)
        assert not res.is_error
        assert backend.calls[0]["timeout_s"] == 30
        assert backend.calls[0]["redact_env_keys"] == {"CUSTOM_KEY"}

        res_over = agent._tools.dispatch(
            "bash", {"command": "echo hi", "timeout_s": 999}, agent._tool_ctx
        )
        assert res_over.is_error
        assert "between 1 and 30 seconds" in res_over.content
        assert len(backend.calls) == 1


def test_single_shot_e2e_mock_transport_and_exit_codes(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    (workdir / "hello.txt").write_text("world\n", encoding="utf-8")

    turns = 0
    seen_bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turns
        turns += 1
        seen_bodies.append(json.loads(req.content))
        if turns == 1:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "hello.txt"}'},
                        }
                    ],
                },
                usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            )
        return _ok_response(
            {"role": "assistant", "content": "Read hello.txt: world"},
            usage={"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
        )

    created: list[OpenAIChatProvider] = []
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--workdir", str(workdir), "--model", "gpt-test", "-p", "read hello.txt"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(handler, created),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert out.getvalue().strip() == "Read hello.txt: world"
    assert '[tool] read_file: {"path": "hello.txt"} ...' in err.getvalue()
    assert "[tool] read_file -> ok" in err.getvalue()
    assert len(created) == 1 and created[0]._client.is_closed
    assert "world" in seen_bodies[1]["messages"][-1]["content"]

    # AuthError -> exit code 1
    out2, err2 = io.StringIO(), io.StringIO()
    code2 = main(
        ["--workdir", str(workdir), "--model", "gpt-test", "-p", "hi"],
        env={"OPENAI_API_KEY": "sk-bad"},
        home=home,
        out=out2,
        err=err2,
        provider_registry=_mock_registry(
            lambda req: httpx.Response(401, json={"error": {"message": "bad key"}})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code2 == 1
    assert "[error] AuthError: bad key" in err2.getvalue()

    # Single-shot -p cancelled -> exit code 130
    class CancellingBackend(FakeShellBackend):
        def run(self, command: str, **kwargs: Any) -> ShellRunResult:
            signal.raise_signal(signal.SIGINT)
            cancel = kwargs["cancel"]
            return ShellRunResult(
                exit_code=None,
                output_file=kwargs["output_file"],
                output_preview="",
                cancelled=bool(cancel is not None and cancel.is_set()),
            )

    err3 = io.StringIO()
    # --mode turbo: this section tests SIGINT cancellation, not permission
    # gating; default auto would deny the headless bash call before execution.
    code3 = main(
        ["--workdir", str(workdir), "--model", "gpt-test", "--mode", "turbo", "-p", "run bash"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err3,
        provider_registry=_mock_registry(
            lambda req: _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_cancel",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "sleep 5"}'},
                        }
                    ],
                }
            )
        ),
        shell_backend_factory=CancellingBackend,
    )
    assert code3 == 130
    assert "[cancelled]" in err3.getvalue()


# --- signal handling & REPL ---


def test_running_sigint_sets_cancel_and_restores_handler(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    cfg = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )

    class InterruptingBackend(FakeShellBackend):
        def run(self, command: str, **kwargs: Any) -> ShellRunResult:
            cancel = kwargs["cancel"]
            assert cancel is not None and not cancel.is_set()
            signal.raise_signal(signal.SIGINT)
            assert cancel.is_set()
            return ShellRunResult(
                exit_code=None,
                output_file=kwargs["output_file"],
                output_preview="",
                cancelled=cancel.is_set(),
            )

    def handler(req: httpx.Request) -> httpx.Response:
        return _ok_response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "sleep 9"}'},
                    }
                ],
            }
        )

    err = io.StringIO()
    prev_handler = signal.getsignal(signal.SIGINT)
    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        on_event=_EventRenderer(io.StringIO(), err),
        provider_registry=_mock_registry(handler),
        shell_backend_factory=InterruptingBackend,
    ) as rt:
        agent = rt.agent
        res = _run_with_sigint_cancel(agent, "run slow", err)
    assert res.status == "cancelled"
    assert "[cancelling current run...]" in err.getvalue()
    assert signal.getsignal(signal.SIGINT) is prev_handler
    assert agent.store.load()[-1]["content"] == "[Cancelled before completion]"

    # Non-main thread skips signal.signal() cleanly without ValueError.
    worker_results: list[str] = []

    def worker() -> None:
        with create_runtime(
            cfg,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            provider_registry=_mock_registry(
                lambda req: _ok_response({"role": "assistant", "content": "thread ok"})
            ),
            shell_backend_factory=FakeShellBackend,
        ) as rt_w:
            worker_results.append(_run_with_sigint_cancel(rt_w.agent, "hi", io.StringIO()).status)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=5)
    assert worker_results == ["completed"]


def test_repl_commands_compact_and_ctrl_c_d_exit(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)

    # 1. /help, /status, /compact (None & ProviderError), unknown /cmd, prompt turn, /status, /exit
    inputs = iter(
        ["/help", "/status", "/compact keep facts", "/unknown", "hello", "/status", "/exit"]
    )
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "--context-window", "128000"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=lambda _: next(inputs),
        provider_registry=_mock_registry(
            lambda req: _ok_response(
                {"role": "assistant", "content": "reply ok"},
                usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            )
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    stdout_text = out.getvalue()
    assert "/compact [focus]" in stdout_text
    assert "profile=assisted | provider=openai | model=gpt-test" in stdout_text
    assert "Compaction not available or not needed" in stdout_text
    assert "reply ok" in stdout_text
    assert "last_prompt_tokens=12/128000" in stdout_text
    assert "tokens(prompt=12, completion=4, cached=0, total=16)" in stdout_text
    assert "Unknown command: /unknown" in err.getvalue()

    # /compact raising ProviderError must not crash the REPL.
    from lingagent.cli.main import _handle_slash_command

    class FailingCompactAgent:
        last_prompt_tokens = 0
        total_usage: Any = None

        def compact(self, focus: str | None = None) -> Any:
            raise AuthError("bad compact key")

    cfg = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    err_c = io.StringIO()
    res_c = _handle_slash_command(
        "/compact",
        agent=FailingCompactAgent(),  # type: ignore[arg-type]
        config=cfg,
        out=io.StringIO(),
        err=err_c,
    )
    assert res_c is False
    assert "[compact error] AuthError: bad compact key" in err_c.getvalue()

    # 2. Idle Ctrl+C needs 2 presses <=2s; >2s or command resets timer; Ctrl+D exits once.
    events: list[str | BaseException] = [
        KeyboardInterrupt(),  # t=10.0 -> warn
        KeyboardInterrupt(),  # t=13.0 (>2s) -> warn again
        "/status",  # resets interrupt timer
        KeyboardInterrupt(),  # t=14.0 -> warn (did NOT exit from t=13.0!)
        KeyboardInterrupt(),  # t=15.0 (<=2s) -> exit
    ]
    times = iter([10.0, 13.0, 14.0, 15.0])

    def scripted_input(_prompt: str) -> str:
        item = events.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    out3, err3 = io.StringIO(), io.StringIO()
    code3 = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out3,
        err=err3,
        input_fn=scripted_input,
        clock=lambda: next(times),
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code3 == 0
    assert err3.getvalue().count("Press Ctrl+C again within 2s") == 3

    # 3. Single Ctrl+D (EOFError) exits immediately.
    def eof_input(_prompt: str) -> str:
        raise EOFError

    code4 = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        input_fn=eof_input,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code4 == 0


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("win32", "Ctrl+Z then Enter"), ("linux", "Ctrl+D"), ("darwin", "Ctrl+D")],
)
def test_eof_key_hint_platform_branches(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected: str
) -> None:
    """Issue #56: pure-function platform branch test (no runtime assembly).

    Faking sys.platform during a full main() run is unsafe cross-platform:
    assembly calls shutil.which (e.g. GitShadowStore git probe), which takes
    the Windows branch on a fake-win32 Linux host and crashes. Keep platform
    faking confined to this pure helper.
    """
    monkeypatch.setattr(sys, "platform", platform)
    assert _eof_key_hint() == expected


def test_repl_exit_hints_use_eof_key_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #56: all six exit-hint sites must route through _eof_key_hint().

    Replace the helper with a sentinel instead of faking sys.platform, so the
    full main() assembly runs on the real platform (CI-linux safe).
    """
    hint = "EOF-KEY-SENTINEL"
    # lingagent.cli re-exports the main() function, shadowing the module attr;
    # resolve the module explicitly instead of via a dotted string target.
    cli_main_mod = importlib.import_module("lingagent.cli.main")
    monkeypatch.setattr(cli_main_mod, "_eof_key_hint", lambda: hint)
    home, workdir = _make_home_and_work(tmp_path)

    # Banner + /help exit line + idle Ctrl+C hint (warn once, then EOF exits).
    script: list[str | BaseException] = ["/help", KeyboardInterrupt(), EOFError()]

    def scripted_input(_prompt: str) -> str:
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=scripted_input,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert f"Type /help for commands, {hint} to exit." in out.getvalue()
    assert f"Exit lingagent (or {hint}, or Ctrl+C twice within 2s)" in out.getvalue()
    assert f"Press Ctrl+C again within 2s (or {hint}) to exit." in err.getvalue()

    # /btw entry hint, idle Ctrl+C hint inside btw, and btw /help exit line.
    sess_dir = tmp_path / "hint-sess"
    trace_dir = tmp_path / "hint-trace"
    script2: list[str | BaseException] = [
        "/btw",
        "/help",
        KeyboardInterrupt(),
        EOFError(),
        "/exit",
    ]

    def scripted_input2(_prompt: str) -> str:
        item = script2.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    out2, err2 = io.StringIO(), io.StringIO()
    code2 = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out2,
        err=err2,
        input_fn=scripted_input2,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code2 == 0
    assert f"Type /back or press {hint} to return." in err2.getvalue()
    assert f"Type /back or press {hint} to return to main session." in err2.getvalue()
    assert f"Return to main session (also /done, /exit, or {hint})" in out2.getvalue()


# --- Stage 3: profiles, resume/trace isolation, facade exports, and REPL clone/fork ---


def test_stage3_facade_exports_and_freehand_profile_defaults(tmp_path: Path) -> None:
    for sym in (
        "BatchThresholdStrategy",
        "CallTrace",
        "CompositeTraceSink",
        "FileTranscriptStore",
        "PassThroughStrategy",
        "RunSummary",
        "RunSummaryCollector",
        "clone_session",
        "estimate_message_tokens",
        "estimate_messages_tokens",
        "find_safe_turn_boundaries",
        "fork_session",
        "paths_overlap",
        "read_transcript_items",
        "reconstruct_request",
        "repair_orphan_tool_calls",
    ):
        assert sym in lingagent.__all__
        assert hasattr(lingagent, sym)
    assert "Pricing" not in lingagent.__all__

    freehand_prompt = load_prompt("freehand.md")
    for tool_name in ("read_file", "edit_file", "write_file", "bash"):
        assert tool_name in freehand_prompt
    assert "Git Bash" not in freehand_prompt
    assert "/bin/bash" not in freehand_prompt
    assert "transcript.json" not in freehand_prompt

    home, workdir = _make_home_and_work(tmp_path)
    cfg_assisted = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test"],
        env={},
        home=home,
        cwd=workdir,
    )
    assert cfg_assisted.profile == "assisted"
    assert cfg_assisted.bash_max_timeout_s == 600

    # TOML profile="freehand" must default bash_max_timeout_s to None (not 600).
    (workdir / "lingagent.toml").write_text(
        'profile = "freehand"\nmodel = "gpt-test"\n', encoding="utf-8"
    )
    cfg_freehand_toml = load_config(["--workdir", str(workdir)], env={}, home=home, cwd=workdir)
    assert cfg_freehand_toml.profile == "freehand"
    assert cfg_freehand_toml.bash_max_timeout_s is None

    # Explicit CLI override still wins for freehand.
    cfg_freehand_cli = load_config(
        ["--workdir", str(workdir), "--profile", "freehand", "--bash-max-timeout", "45"],
        env={},
        home=home,
        cwd=workdir,
    )
    assert cfg_freehand_cli.bash_max_timeout_s == 45


def test_resume_and_trace_dir_validation_and_corrupt_recovery(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)

    # 1. --resume and --session-dir are mutually exclusive.
    err = io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(tmp_path / "s1"),
            "--resume",
            str(tmp_path / "s2"),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err,
    )
    assert code == 2
    assert "mutually exclusive" in err.getvalue()

    # 2. --resume requires an existing transcript.json.
    empty_sess = tmp_path / "empty-sess"
    empty_sess.mkdir()
    for bad_target in (tmp_path / "missing-sess", empty_sess):
        err = io.StringIO()
        code = main(
            [
                "--cli",
                "--workdir",
                str(workdir),
                "--resume",
                str(bad_target),
                "--model",
                "gpt-test",
            ],
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            out=io.StringIO(),
            err=err,
        )
        assert code == 2
        assert "Cannot resume session" in err.getvalue()

    # 3. Overlapping trace_dir must fail BEFORE creating session_dir or trace_dir artifacts.
    overlap_cases = [
        (tmp_path / "sess_a", workdir / "traces"),
        (tmp_path / "sess_b", tmp_path / "sess_b" / "traces"),
        (tmp_path / "sess_c" / "log" / "outputs" / "sub", tmp_path / "sess_c" / "log" / "outputs"),
        (tmp_path / "container" / "sess_d", tmp_path / "container"),
    ]
    for sess_dir, tr_dir in overlap_cases:
        err = io.StringIO()
        code = main(
            [
                "--workdir",
                str(workdir),
                "--session-dir",
                str(sess_dir),
                "--trace-dir",
                str(tr_dir),
                "--model",
                "gpt-test",
                "-p",
                "hi",
            ],
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            out=io.StringIO(),
            err=err,
            provider_registry=_mock_registry(
                lambda req: _ok_response({"role": "assistant", "content": "nope"})
            ),
            shell_backend_factory=FakeShellBackend,
        )
        assert code == 2
        assert "physically isolated" in err.getvalue()
        assert not (sess_dir / "transcript.json").exists()
        assert not tr_dir.exists()

    # 4. Valid --resume creates an isolated <session_id>-resume-* trace_dir by default.
    orig_sess = tmp_path / "orig-sess"
    code_init = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(orig_sess),
            "--model",
            "gpt-test",
            "-p",
            "first turn",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        provider_registry=_mock_registry(
            lambda req: _ok_response(
                {"role": "assistant", "content": "first reply"},
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_init == 0
    orig_trace = home / ".lingagent" / "traces" / "orig-sess"
    orig_summary_before = (orig_trace / "run_summary.json").read_bytes()

    seen_resumed_msgs: list[list[dict[str, Any]]] = []

    def resume_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_resumed_msgs.append(body["messages"])
        return _ok_response(
            {"role": "assistant", "content": "second reply"},
            usage={"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
        )

    code_resumed = main(
        [
            "--workdir",
            str(workdir),
            "--resume",
            str(orig_sess),
            "--model",
            "gpt-test",
            "-p",
            "second turn",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=io.StringIO(),
        provider_registry=_mock_registry(resume_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_resumed == 0
    assert (orig_trace / "run_summary.json").read_bytes() == orig_summary_before
    resume_traces = list((home / ".lingagent" / "traces").glob("orig-sess-resume-*"))
    assert len(resume_traces) == 1
    resumed_summary = json.loads(
        (resume_traces[0] / "run_summary.json").read_text(encoding="utf-8")
    )
    assert resumed_summary["turns"] == 1
    assert resumed_summary["tokens"]["prompt_tokens"] == 20
    assert [m["content"] for m in seen_resumed_msgs[0][1:3]] == ["first turn", "first reply"]
    assert seen_resumed_msgs[0][3]["content"].startswith("second turn")

    # 4b. --resume with explicit reuse of a valid --trace-dir appends CallTrace seq
    #     while recording only the resumed run in run_summary.json.
    reuse_sess = tmp_path / "reuse-sess"
    reuse_trace = tmp_path / "reuse-trace"
    reuse_wires: list[dict[str, Any]] = []

    def reuse_turn1_handler(req: httpx.Request) -> httpx.Response:
        reuse_wires.append(json.loads(req.content))
        return _ok_response(
            {"role": "assistant", "content": "turn 1 ok"},
            usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        )

    def reuse_turn2_handler(req: httpx.Request) -> httpx.Response:
        reuse_wires.append(json.loads(req.content))
        return _ok_response(
            {"role": "assistant", "content": "turn 2 ok"},
            usage={"prompt_tokens": 25, "completion_tokens": 7, "total_tokens": 32},
        )

    assert (
        main(
            [
                "--workdir",
                str(workdir),
                "--session-dir",
                str(reuse_sess),
                "--trace-dir",
                str(reuse_trace),
                "--model",
                "gpt-test",
                "-p",
                "turn 1",
            ],
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            out=io.StringIO(),
            err=io.StringIO(),
            provider_registry=_mock_registry(reuse_turn1_handler),
            shell_backend_factory=FakeShellBackend,
        )
        == 0
    )
    assert (
        main(
            [
                "--workdir",
                str(workdir),
                "--resume",
                str(reuse_sess),
                "--trace-dir",
                str(reuse_trace),
                "--model",
                "gpt-test",
                "-p",
                "turn 2",
            ],
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            out=io.StringIO(),
            err=io.StringIO(),
            provider_registry=_mock_registry(reuse_turn2_handler),
            shell_backend_factory=FakeShellBackend,
        )
        == 0
    )
    assert reconstruct_request(reuse_trace, 0) == reuse_wires[0]
    assert reconstruct_request(reuse_trace, 1) == reuse_wires[1]
    reuse_summary = json.loads((reuse_trace / "run_summary.json").read_text(encoding="utf-8"))
    assert reuse_summary["turns"] == 1
    assert reuse_summary["tokens"]["prompt_tokens"] == 25
    assert reuse_summary["tokens"]["completion_tokens"] == 7

    # 5. Corrupt transcript.json on disk + valid last_good must NOT block --resume startup;
    #    FileTranscriptStore + AgentLoop rolls back to last_good and recovers.
    corrupt_sess = tmp_path / "corrupt-sess"
    store = FileTranscriptStore(corrupt_sess)
    store.append(
        [{"role": "user", "content": "good q"}, {"role": "assistant", "content": "good a"}]
    )
    store.commit_good()
    atomic_write_bytes(corrupt_sess / "transcript.json", b"{corrupt json")

    recovered_msgs: list[list[dict[str, Any]]] = []

    def recover_handler(req: httpx.Request) -> httpx.Response:
        recovered_msgs.append(json.loads(req.content)["messages"])
        return _ok_response({"role": "assistant", "content": "recovered ok"})

    out_rec = io.StringIO()
    code_rec = main(
        [
            "--workdir",
            str(workdir),
            "--resume",
            str(corrupt_sess),
            "--model",
            "gpt-test",
            "-p",
            "after corruption",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_rec,
        err=io.StringIO(),
        provider_registry=_mock_registry(recover_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_rec == 0
    assert out_rec.getvalue().strip() == "recovered ok"
    assert [m["content"] for m in recovered_msgs[-1][1:3]] == ["good q", "good a"]
    assert "[Transcript rolled back to last valid state" in recovered_msgs[-1][3]["content"]
    assert "after corruption" in recovered_msgs[-1][3]["content"]


def test_assisted_vs_freehand_wiring_and_seam_integration(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    (workdir / "app.txt").write_text("alpha\n", encoding="utf-8")

    # Check orthogonal runtime properties & PathPolicy for assisted vs freehand.
    sess_a = tmp_path / "rt-assisted"
    trace_a = tmp_path / "tr-assisted"
    cfg_a = load_config(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_a),
            "--trace-dir",
            str(trace_a),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    with create_runtime(
        cfg_a,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    ) as rt_a:
        assert isinstance(rt_a.agent._strategy, BatchThresholdStrategy)
        assert rt_a.profile.expose_transcript_path is False
        assert "transcript.json" not in rt_a.agent._system_prompt
        with pytest.raises(PathAccessError):
            rt_a.policy.check_read(sess_a / "transcript.json")
        with pytest.raises(PathAccessError):
            rt_a.policy.check_read(trace_a / "requests.jsonl")

    # End-to-end assisted run: verify wire reconstruction & 13-field run_summary.json.
    assisted_wires: list[dict[str, Any]] = []
    assisted_turn = 0

    def assisted_handler(req: httpx.Request) -> httpx.Response:
        nonlocal assisted_turn
        assisted_turn += 1
        assisted_wires.append(json.loads(req.content))
        if assisted_turn == 1:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_r",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "app.txt"}'},
                        }
                    ],
                },
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 40},
                },
            )
        return _ok_response(
            {"role": "assistant", "content": "assisted done"},
            usage={
                "prompt_tokens": 150,
                "completion_tokens": 30,
                "total_tokens": 180,
                "prompt_tokens_details": {"cached_tokens": 60},
            },
        )

    sess_run_a = tmp_path / "run-assisted"
    trace_run_a = tmp_path / "trace-run-a"
    out_a = io.StringIO()
    code_a = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_run_a),
            "--trace-dir",
            str(trace_run_a),
            "--model",
            "gpt-test",
            "-p",
            "inspect app.txt",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_a,
        err=io.StringIO(),
        provider_registry=_mock_registry(assisted_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_a == 0
    assert out_a.getvalue().strip() == "assisted done"
    assert reconstruct_request(trace_run_a, 0) == assisted_wires[0]
    assert reconstruct_request(trace_run_a, 1) == assisted_wires[1]
    summary_a = json.loads((trace_run_a / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_a["profile"] == "assisted"
    assert summary_a["provider"] == "openai"
    assert summary_a["model"] == "gpt-test"
    assert summary_a["status"] == "completed"
    assert summary_a["turns"] == 2
    assert summary_a["tool_calls"] == 1
    assert summary_a["tool_errors"] == 0
    assert summary_a["transcript_edits"] == 0
    assert summary_a["compactions"] == 0
    assert summary_a["tokens"] == {
        "prompt_tokens": 250,
        "completion_tokens": 50,
        "total_tokens": 300,
        "cached_tokens": 100,
    }
    assert summary_a["cache_hit_ratio"] == pytest.approx(100 / 250)
    assert "cost_usd" not in summary_a
    assert summary_a["elapsed_s"] >= 0.0

    # End-to-end freehand run: transcript path exposed, PassThroughStrategy wired,
    # and model can read/edit transcript.json while .state and trace_dir remain blocked.
    sess_f = tmp_path / "run-freehand"
    trace_f = tmp_path / "trace-run-f"
    cfg_f = load_config(
        [
            "--workdir",
            str(workdir),
            "--profile",
            "freehand",
            "--session-dir",
            str(sess_f),
            "--trace-dir",
            str(trace_f),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    with create_runtime(
        cfg_f,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    ) as rt_f:
        assert isinstance(rt_f.agent._strategy, PassThroughStrategy)
        assert rt_f.profile.expose_transcript_path is True
        expected_tx_posix = (sess_f / "transcript.json").resolve(strict=False).as_posix()
        assert expected_tx_posix in rt_f.agent._system_prompt
        assert rt_f.policy.check_read(sess_f / "transcript.json") == (
            sess_f / "transcript.json"
        ).resolve(strict=False)
        assert rt_f.policy.check_write(sess_f / "transcript.json") == (
            sess_f / "transcript.json"
        ).resolve(strict=False)
        with pytest.raises(PathAccessError):
            rt_f.policy.check_read(sess_f / ".state" / "transcript.last_good.json")
        with pytest.raises(PathAccessError):
            rt_f.policy.check_read(trace_f / "requests.jsonl")

    # Freehand hot-edit via tools inside a real single-shot main() run.
    sess_f2 = tmp_path / "run-freehand-2"
    trace_f2 = tmp_path / "trace-run-f2"
    tx_posix = (sess_f2 / "transcript.json").resolve(strict=False).as_posix()
    freehand_wires: list[dict[str, Any]] = []
    f_turn = 0

    def freehand_handler(req: httpx.Request) -> httpx.Response:
        nonlocal f_turn
        f_turn += 1
        freehand_wires.append(json.loads(req.content))
        if f_turn == 1:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_read_tx",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": tx_posix}),
                            },
                        },
                        {
                            "id": "call_edit_tx",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {
                                        "path": tx_posix,
                                        "old_text": '"hot edit test"',
                                        "new_text": '"hot edited ok"',
                                    }
                                ),
                            },
                        },
                    ],
                },
                usage={"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            )
        return _ok_response(
            {"role": "assistant", "content": "freehand done"},
            usage={"prompt_tokens": 60, "completion_tokens": 8, "total_tokens": 68},
        )

    out_f = io.StringIO()
    # --mode turbo: this run tests hot-edit wiring; default auto would deny
    # the headless edit_file call before execution (issue #60 semantics).
    code_f = main(
        [
            "--workdir",
            str(workdir),
            "--profile",
            "freehand",
            "--session-dir",
            str(sess_f2),
            "--trace-dir",
            str(trace_f2),
            "--model",
            "gpt-test",
            "--mode",
            "turbo",
            "-p",
            "hot edit test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_f,
        err=io.StringIO(),
        provider_registry=_mock_registry(freehand_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_f == 0
    assert out_f.getvalue().strip() == "freehand done"
    assert reconstruct_request(trace_f2, 0) == freehand_wires[0]
    assert reconstruct_request(trace_f2, 1) == freehand_wires[1]
    summary_f = json.loads((trace_f2 / "run_summary.json").read_text(encoding="utf-8"))
    assert summary_f["profile"] == "freehand"
    assert summary_f["transcript_edits"] == 1
    assert summary_f["compactions"] == 0
    assert summary_f["turns"] == 2
    assert freehand_wires[1]["messages"][1]["content"] == "hot edited ok"


def test_composite_trace_warning_wired_to_err(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    sess_dir = tmp_path / "sess-warn"
    trace_dir = tmp_path / "trace-warn"
    cfg = load_config(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    err = io.StringIO()

    def _warn(msg: str) -> None:
        err.write(f"[trace] {msg}\n")

    with create_runtime(
        cfg,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        on_trace_warning=_warn,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "survived"})
        ),
        shell_backend_factory=FakeShellBackend,
    ) as rt:
        # Replace requests.jsonl with a directory so CallTrace.on_wire_request raises OSError.
        (trace_dir / "requests.jsonl").mkdir()
        res = rt.agent.run("trigger trace warning")
    assert res.status == "completed"
    assert "[trace] CallTrace.on_wire_request failed:" in err.getvalue()
    assert (trace_dir / "run_summary.json").is_file()


def test_repl_clone_and_fork_commands(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    sess_dir = tmp_path / "repl-sess"
    trace_dir = tmp_path / "repl-trace"

    sessions_root = home / ".lingagent" / "sessions"
    sessions_root.mkdir(parents=True, exist_ok=True)
    existing_target = sessions_root / "already-there"
    existing_target.mkdir()
    (existing_target / "transcript.json").write_text('{"items": []}\n', encoding="utf-8")

    in_work_clone = workdir / "in_work"
    in_work_fork = workdir / "in_work_fork"
    in_trace_clone = trace_dir / "in_trace"

    commands: list[str] = [
        "/help",
        "turn one",
        "/status",
        "/fork",
        "after edit",
        "/clone",
        r"/clone clones\win_style",
        "/fork 2 forked_sub",
        f"/clone {in_work_clone}",
        f"/fork 2 {in_work_fork}",
        f"/clone {in_trace_clone}",
        "/fork nope",
        "/fork 999",
        f"/clone {existing_target.name}",
        f"/fork 2 {existing_target.name}",
        "still in original",
        "/exit",
    ]
    step = 0

    def scripted_input(_prompt: str) -> str:
        nonlocal step
        cmd = commands[step]
        step += 1
        # Inject an external hot-edit right before listing /fork boundaries to ensure
        # /fork does not swallow sync_external_edits().
        if cmd == "/fork":
            tx_path = sess_dir / "transcript.json"
            data = json.loads(tx_path.read_text(encoding="utf-8"))
            data["items"][0]["content"] = "turn one edited"
            atomic_write_bytes(tx_path, (json.dumps(data) + "\n").encode("utf-8"))
        return cmd

    reply_idx = 0

    def repl_handler(req: httpx.Request) -> httpx.Response:
        nonlocal reply_idx
        reply_idx += 1
        return _ok_response(
            {"role": "assistant", "content": f"reply {reply_idx}"},
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=scripted_input,
        provider_registry=_mock_registry(repl_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0

    stdout_text = out.getvalue()
    stderr_text = err.getvalue()
    assert "/clone [target_dir]" in stdout_text
    assert "/fork [idx] [target_dir]" in stdout_text
    assert f"session_dir={sess_dir.as_posix()}" in stdout_text
    assert f"trace_dir={trace_dir.as_posix()}" in stdout_text
    assert "Safe fork boundaries:" in stdout_text
    assert "Cloned session to:" in stdout_text
    assert "Forked session at cut_index=2 to:" in stdout_text
    assert "lingagent --resume" in stdout_text

    # /fork listing did not swallow external edit: subsequent turn recorded external_edit.
    edits = [
        json.loads(line)
        for line in (trace_dir / "edits.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(e["kind"] == "external_edit" for e in edits)

    # Relative /clone & /fork targets resolve under ~/.lingagent/sessions (never inside workdir),
    # and backslashes must not be stripped by POSIX shlex parsing.
    win_clone = (
        sessions_root / "clones" / "win_style"
        if os.name == "nt"
        else sessions_root / r"clones\win_style"
    )
    assert (win_clone / "transcript.json").is_file()
    named_entries = {
        "already-there",
        "forked_sub",
        "clones" if os.name == "nt" else r"clones\win_style",
    }
    auto_clone_dirs = [p for p in sessions_root.iterdir() if p.name not in named_entries]
    assert len(auto_clone_dirs) == 1
    auto_clone_dir = auto_clone_dirs[0]
    assert (auto_clone_dir / "transcript.json").is_file()
    assert f"Cloned session to: {auto_clone_dir.as_posix()}" in stdout_text
    forked_dir = sessions_root / "forked_sub"
    forked_tx = json.loads((forked_dir / "transcript.json").read_text(encoding="utf-8"))
    assert len(forked_tx["items"]) == 2
    forked_meta = json.loads((forked_dir / ".state" / "meta.json").read_text(encoding="utf-8"))
    assert forked_meta["parent_session_id"] == sess_dir.name
    assert forked_meta["fork_cut_index"] == 2
    assert list(workdir.iterdir()) == []

    # Overlapping absolute targets in workdir or trace_dir are rejected without creating files.
    assert not in_work_clone.exists()
    assert not in_work_fork.exists()
    assert not in_trace_clone.exists()
    assert stderr_text.count("must not overlap workdir") == 2
    assert "must not overlap trace_dir" in stderr_text

    # Actually resume from the /fork output directory in the same workdir.
    resumed_msgs: list[list[dict[str, Any]]] = []

    def forked_resume_handler(req: httpx.Request) -> httpx.Response:
        resumed_msgs.append(json.loads(req.content)["messages"])
        return _ok_response({"role": "assistant", "content": "resumed forked ok"})

    out_fork_resume = io.StringIO()
    code_fork_resume = main(
        [
            "--workdir",
            str(workdir),
            "--resume",
            str(forked_dir),
            "--model",
            "gpt-test",
            "-p",
            "continue forked",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_fork_resume,
        err=io.StringIO(),
        provider_registry=_mock_registry(forked_resume_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_fork_resume == 0
    assert out_fork_resume.getvalue().strip() == "resumed forked ok"
    assert [m["content"] for m in resumed_msgs[0][1:3]] == ["turn one edited", "reply 1"]
    assert resumed_msgs[0][3]["content"].startswith("continue forked")

    # Active session remained sess_dir after /clone and /fork.
    orig_tx = json.loads((sess_dir / "transcript.json").read_text(encoding="utf-8"))
    assert orig_tx["items"][-2]["content"] == "still in original"
    assert orig_tx["items"][-1]["content"] == "reply 3"

    # Error cases emitted clean diagnostics without killing REPL.
    assert "[fork error] Invalid cut_index: 'nope'" in stderr_text
    assert stderr_text.count("[fork error] ValueError:") >= 2
    assert "[clone error] FileExistsError:" in stderr_text
    assert "[fork error] FileExistsError:" in stderr_text


def test_enabled_tools_wiring_and_invalid_store_or_trace_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    runtime_mod = importlib.import_module("lingagent.runtime")

    home, workdir = _make_home_and_work(tmp_path)

    # P2-1: create_runtime only instantiates tools declared in profile.enabled_tools
    # and skips shell_backend_factory when "bash" is omitted.
    monkeypatch.setitem(
        runtime_mod._PROFILE_PRESETS,
        "readonly_only",
        runtime_mod._ProfilePreset(
            prompt_name="assisted.md",
            enabled_tools=("read_file",),
            context_strategy="batch_threshold",
            expose_transcript_path=False,
            default_bash_max_timeout_s=None,
            enable_status_line=False,
        ),
    )
    monkeypatch.setattr(runtime_mod, "_SUPPORTED_PROFILES", frozenset(runtime_mod._PROFILE_PRESETS))

    def fail_shell_factory() -> FakeShellBackend:
        raise AssertionError("shell_backend_factory must not be called when bash is disabled")

    cfg_ro = load_config(
        [
            "--workdir",
            str(workdir),
            "--profile",
            "readonly_only",
            "--session-dir",
            str(tmp_path / "sess-ro"),
            "--trace-dir",
            str(tmp_path / "trace-ro"),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    with create_runtime(
        cfg_ro,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=fail_shell_factory,  # type: ignore[arg-type]
    ) as rt_ro:
        tool_names = [
            spec["function"]["name"]
            for spec in rt_ro.agent._tools.specs(rt_ro.profile.enabled_tools)
        ]
        assert tool_names == ["read_file"]
        bash_res = rt_ro.agent._tools.dispatch(
            "bash", {"command": "echo hi"}, rt_ro.agent._tool_ctx
        )
        assert bash_res.is_error
        assert "Unknown tool 'bash'" in bash_res.content

    # Unsupported tool name in preset raises ConfigError cleanly.
    monkeypatch.setitem(
        runtime_mod._PROFILE_PRESETS,
        "bad_tool_profile",
        runtime_mod._ProfilePreset(
            prompt_name="assisted.md",
            enabled_tools=("nonexistent_tool",),
            context_strategy="batch_threshold",
            expose_transcript_path=False,
            default_bash_max_timeout_s=None,
            enable_status_line=False,
        ),
    )
    monkeypatch.setattr(runtime_mod, "_SUPPORTED_PROFILES", frozenset(runtime_mod._PROFILE_PRESETS))
    err_bad_tool = io.StringIO()
    code_bad_tool = main(
        [
            "--workdir",
            str(workdir),
            "--profile",
            "bad_tool_profile",
            "--session-dir",
            str(tmp_path / "sess-bad-tool"),
            "--trace-dir",
            str(tmp_path / "trace-bad-tool"),
            "--model",
            "gpt-test",
            "-p",
            "hi",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err_bad_tool,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_bad_tool == 2
    assert "Unsupported tool in profile" in err_bad_tool.getvalue()

    # P2-2a: Regular file passed as --session-dir returns exit code 2 with Error:.
    file_session = tmp_path / "session-is-a-file"
    file_session.write_text("not a dir", encoding="utf-8")
    err_file_sess = io.StringIO()
    code_file_sess = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(file_session),
            "--trace-dir",
            str(tmp_path / "trace-unused"),
            "--model",
            "gpt-test",
            "-p",
            "hi",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err_file_sess,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_file_sess == 2
    assert "Error: session_dir must be a directory" in err_file_sess.getvalue()

    # P2-2b: Regular file passed as --trace-dir returns exit code 2 without creating session files.
    file_trace = tmp_path / "trace-is-a-file"
    file_trace.write_text("not a dir", encoding="utf-8")
    clean_sess = tmp_path / "sess-should-stay-absent"
    err_file_trace = io.StringIO()
    code_file_trace = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(clean_sess),
            "--trace-dir",
            str(file_trace),
            "--model",
            "gpt-test",
            "-p",
            "hi",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err_file_trace,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_file_trace == 2
    assert "Error: trace_dir must be a directory" in err_file_trace.getvalue()
    assert not (clean_sess / "transcript.json").exists()

    # P2-2c: Reused --trace-dir with corrupt middle line in requests.jsonl returns exit code 2.
    bad_trace_dir = tmp_path / "corrupt-trace-dir"
    bad_trace_dir.mkdir()
    (bad_trace_dir / "requests.jsonl").write_text(
        "{corrupt line 1\n" + '{"seq": 0, "message_hashes": [], "top_fields": []}\n',
        encoding="utf-8",
    )
    err_corrupt_trace = io.StringIO()
    code_corrupt_trace = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(tmp_path / "sess-corrupt-trace"),
            "--trace-dir",
            str(bad_trace_dir),
            "--model",
            "gpt-test",
            "-p",
            "hi",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err_corrupt_trace,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_corrupt_trace == 2
    assert "Error: Failed to initialize trace directory" in err_corrupt_trace.getvalue()


def test_repl_fork_listing_rejects_invalid_message_entry(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    sess_dir = tmp_path / "invalid-msg-sess"
    trace_dir = tmp_path / "invalid-msg-trace"
    atomic_write_bytes(
        sess_dir / "transcript.json",
        b'{"items": [{"role": "bogus", "content": "bad"}]}\n',
    )

    commands = iter(["/fork", "/exit"])
    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--resume",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=lambda _prompt: next(commands),
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert "Safe fork boundaries:" not in out.getvalue()
    assert "[fork error] InvalidTranscriptError:" in err.getvalue()


# --- Stage 4 Wave 1: streaming flags, renderer dedup/newline guards, and seam test ---


def test_cli_stream_context_strategy_and_show_thinking_flags(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)

    # 1. --no-stream omits "stream" from wire body; --context-strategy overrides default.
    seen_reqs: list[dict[str, Any]] = []
    out1, err1 = io.StringIO(), io.StringIO()
    code1 = main(
        [
            "--workdir",
            str(workdir),
            "--model",
            "gpt-test",
            "--no-stream",
            "--context-strategy",
            "pass_through",
            "-p",
            "sync check",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out1,
        err=err1,
        provider_registry=_mock_registry(
            lambda req: (
                seen_reqs.append(json.loads(req.content))
                or _ok_response({"role": "assistant", "content": "sync done"})
            )
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code1 == 0
    assert out1.getvalue() == "sync done\n"
    assert "stream" not in seen_reqs[0]

    cfg_strat = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test", "--context-strategy", "pass_through"],
        env={},
        home=home,
        cwd=workdir,
    )
    assert cfg_strat.context_strategy == "pass_through"
    with create_runtime(
        cfg_strat,
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    ) as rt_s:
        assert isinstance(rt_s.agent._strategy, PassThroughStrategy)

    # 2. Thinking rendering: default emits [thinking...] once; --show-thinking streams live.
    thinking_chunks = [
        {"choices": [{"delta": {"role": "assistant", "reasoning_content": "step A"}}]},
        {"choices": [{"delta": {"reasoning_content": " step B"}}]},
        {"choices": [{"delta": {"content": "Final answer"}, "finish_reason": "stop"}]},
    ]
    sse_thinking = (
        "".join(f"data: {json.dumps(c)}\n\n" for c in thinking_chunks) + "data: [DONE]\n\n"
    ).encode()

    out_ind, err_ind = io.StringIO(), io.StringIO()
    code_ind = main(
        ["--workdir", str(workdir), "--model", "gpt-test", "-p", "think"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_ind,
        err=err_ind,
        provider_registry=_mock_registry(
            lambda req: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=sse_thinking
            )
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_ind == 0
    assert out_ind.getvalue() == "Final answer\n"
    assert err_ind.getvalue() == "[thinking...]\n"

    out_show, err_show = io.StringIO(), io.StringIO()
    code_show = main(
        ["--workdir", str(workdir), "--model", "gpt-test", "--show-thinking", "-p", "think"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_show,
        err=err_show,
        provider_registry=_mock_registry(
            lambda req: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=sse_thinking
            )
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_show == 0
    assert out_show.getvalue() == "Final answer\n"
    assert err_show.getvalue() == "step A step B\n"


def test_event_renderer_multiturn_dedup_and_newline_guards() -> None:
    # Case 1: Turn 1 streams prelude + tool call; Turn 2 streams final answer without duplicating.
    out1, err1 = io.StringIO(), io.StringIO()
    r1 = _EventRenderer(out1, err1)
    r1(AgentEvent(type="run_start", data={}))
    r1(AgentEvent(type="turn_start", data={"turn": 1}, turn=1))
    r1(AgentEvent(type="llm_delta", data={"kind": "text", "text": "Checking..."}, turn=1))
    r1(AgentEvent(type="tool_start", data={"name": "read_file"}, turn=1))
    r1(AgentEvent(type="tool_end", data={"name": "read_file", "is_error": False}, turn=1))
    r1(AgentEvent(type="turn_start", data={"turn": 2}, turn=2))
    assert r1.streamed_text_this_turn is False
    r1(AgentEvent(type="llm_delta", data={"kind": "text", "text": "Final reply"}, turn=2))
    r1(AgentEvent(type="run_end", data={"status": "completed"}, turn=2))
    _print_run_result(
        AgentRunResult(status="completed", final_text="Final reply", turns=2, usage=Usage()),
        out1,
        err1,
        renderer=r1,
    )
    assert out1.getvalue() == "Checking...\nFinal reply\n"
    assert err1.getvalue() == "[tool] read_file ...\n[tool] read_file -> ok\n"

    # Case 2: Turn 1 streams prelude + tool call; Turn 2 emits NO text delta -> not swallowed.
    out2, err2 = io.StringIO(), io.StringIO()
    r2 = _EventRenderer(out2, err2)
    r2(AgentEvent(type="run_start", data={}))
    r2(AgentEvent(type="turn_start", data={"turn": 1}, turn=1))
    r2(AgentEvent(type="llm_delta", data={"kind": "text", "text": "Let me look"}, turn=1))
    r2(AgentEvent(type="tool_start", data={"name": "bash"}, turn=1))
    r2(AgentEvent(type="tool_end", data={"name": "bash", "is_error": False}, turn=1))
    r2(AgentEvent(type="turn_start", data={"turn": 2}, turn=2))
    r2(AgentEvent(type="run_end", data={"status": "completed"}, turn=2))
    _print_run_result(
        AgentRunResult(status="completed", final_text="Recovered final", turns=2, usage=Usage()),
        out2,
        err2,
        renderer=r2,
    )
    assert out2.getvalue() == "Let me look\nRecovered final\n"

    # Case 3: Interleaved text -> thinking -> text flushes stdout newline symmetrically.
    out3, err3 = io.StringIO(), io.StringIO()
    r3 = _EventRenderer(out3, err3, show_thinking=True)
    r3(AgentEvent(type="run_start", data={}))
    r3(AgentEvent(type="turn_start", data={"turn": 1}, turn=1))
    r3(AgentEvent(type="llm_delta", data={"kind": "text", "text": "Part 1"}, turn=1))
    r3(AgentEvent(type="llm_delta", data={"kind": "thinking", "text": "hmm"}, turn=1))
    r3(AgentEvent(type="llm_delta", data={"kind": "text", "text": "Part 2"}, turn=1))
    r3(AgentEvent(type="run_end", data={"status": "completed"}, turn=1))
    assert out3.getvalue() == "Part 1\nPart 2\n"
    assert err3.getvalue() == "hmm\n"


def test_event_renderer_tool_start_echoes_bash_command() -> None:
    out, err = io.StringIO(), io.StringIO()
    r = _EventRenderer(out, err)
    args = json.dumps({"command": "git status", "timeout_s": 30})
    r(AgentEvent(type="tool_start", data={"name": "bash", "args": args}, turn=1))
    assert err.getvalue() == "[tool] bash: git status ...\n"


def test_event_renderer_tool_start_flattens_multiline_command() -> None:
    out, err = io.StringIO(), io.StringIO()
    r = _EventRenderer(out, err)
    args = json.dumps({"command": "echo a\necho b\t;  echo c"})
    r(AgentEvent(type="tool_start", data={"name": "bash", "args": args}, turn=1))
    assert err.getvalue() == "[tool] bash: echo a echo b ; echo c ...\n"


def test_event_renderer_tool_start_truncates_long_command_to_one_line() -> None:
    out, err = io.StringIO(), io.StringIO()
    r = _EventRenderer(out, err)
    command = "x" * 300
    args = json.dumps({"command": command})
    r(AgentEvent(type="tool_start", data={"name": "bash", "args": args}, turn=1))
    line = err.getvalue()
    assert line == "[tool] bash: " + "x" * 117 + "...\n"
    assert line.count("\n") == 1
    # No doubled ellipsis from the in-progress suffix.
    assert "......" not in line


def test_event_renderer_tool_start_degrades_on_invalid_or_missing_args() -> None:
    cases: list[dict[str, Any]] = [
        {"name": "bash"},  # args absent
        {"name": "bash", "args": None},
        {"name": "bash", "args": ""},
        {"name": "bash", "args": "   "},
        {"name": "bash", "args": "{not valid json"},
        {"name": "bash", "args": json.dumps([1, 2])},  # non-object JSON
        {"name": "bash", "args": json.dumps({"timeout_s": 30})},  # command missing
        {"name": "bash", "args": json.dumps({"command": 42})},  # command not str
        {"name": "bash", "args": json.dumps({"command": "  "})},  # command blank
        {"name": "bash", "args": 123},  # unsupported payload type
    ]
    for data in cases:
        out, err = io.StringIO(), io.StringIO()
        r = _EventRenderer(out, err)
        r(AgentEvent(type="tool_start", data=data, turn=1))
        assert err.getvalue() == "[tool] bash ...\n", data


def test_event_renderer_tool_start_summarizes_other_tools() -> None:
    out, err = io.StringIO(), io.StringIO()
    r = _EventRenderer(out, err)
    args = json.dumps({"path": "src/app.py"})
    r(AgentEvent(type="tool_start", data={"name": "read_file", "args": args}, turn=1))
    assert err.getvalue() == '[tool] read_file: {"path": "src/app.py"} ...\n'

    # Long generic args flatten and truncate at the 60-char TUI-parity limit.
    out2, err2 = io.StringIO(), io.StringIO()
    r2 = _EventRenderer(out2, err2)
    args2 = json.dumps({"path": "p" * 100})
    r2(AgentEvent(type="tool_start", data={"name": "read_file", "args": args2}, turn=1))
    line = err2.getvalue()
    assert line.startswith("[tool] read_file: ")
    detail = line[len("[tool] read_file: ") :].rstrip("\n")
    assert detail.endswith("...")
    assert len(detail) == 60
    assert "\n" not in detail

    # dict payloads (defensive path) are serialized, not dropped.
    out3, err3 = io.StringIO(), io.StringIO()
    r3 = _EventRenderer(out3, err3)
    r3(
        AgentEvent(
            type="tool_start",
            data={"name": "bash", "args": {"command": "pwd"}},
            turn=1,
        )
    )
    assert err3.getvalue() == "[tool] bash: pwd ...\n"


def test_event_renderer_tool_start_detail_preserves_newline_guards() -> None:
    # Streamed body text without trailing newline must be flushed before the
    # tool status line (existing symmetric-newline invariant, LESSONS.md).
    out, err = io.StringIO(), io.StringIO()
    r = _EventRenderer(out, err)
    r(AgentEvent(type="run_start", data={}))
    r(AgentEvent(type="turn_start", data={"turn": 1}, turn=1))
    r(AgentEvent(type="llm_delta", data={"kind": "text", "text": "Checking"}, turn=1))
    r(
        AgentEvent(
            type="tool_start",
            data={"name": "bash", "args": json.dumps({"command": "ls"})},
            turn=1,
        )
    )
    assert out.getvalue() == "Checking\n"
    assert err.getvalue() == "[tool] bash: ls ...\n"


def test_stage4_wave1_openai_streaming_seam_and_midstream_cancel(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    (workdir / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    sess_dir = tmp_path / "seam-sess"
    trace_dir = tmp_path / "seam-trace"

    wire_bodies: list[dict[str, Any]] = []
    turn_idx = 0

    def seam_handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn_idx
        turn_idx += 1
        wire_bodies.append(json.loads(req.content))
        if turn_idx == 1:
            chunks = [
                {"choices": [{"delta": {"role": "assistant", "content": "Reading "}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "file",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_r",
                                        "function": {"name": "read_file", "arguments": '{"path": '},
                                    }
                                ],
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": '"app.py"}'}}]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                },
            ]
        else:
            chunks = [
                {"choices": [{"delta": {"role": "assistant", "content": "Value is "}}]},
                {"choices": [{"delta": {"content": "42."}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 8, "total_tokens": 68},
                },
            ]
        sse_text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_text.encode("utf-8"),
        )

    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-stream",
            "-p",
            "read app.py",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(seam_handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert out.getvalue() == "Reading file\nValue is 42.\n"
    assert "[tool] read_file -> ok" in err.getvalue()
    assert reconstruct_request(trace_dir, 0) == wire_bodies[0]
    assert reconstruct_request(trace_dir, 1) == wire_bodies[1]
    trace_events = [
        json.loads(line)
        for line in (trace_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert not any(ev["type"] == "llm_delta" for ev in trace_events)
    assert any(ev["type"] == "llm_response" for ev in trace_events)

    # Mid-stream SIGINT cancel through real OpenAIChatProvider(stream=True) returns exit code 130.
    class CancelOnSecondChunk(httpx.SyncByteStream):
        def __init__(self) -> None:
            p1 = {"choices": [{"delta": {"role": "assistant", "content": "partial"}}]}
            p2 = {"choices": [{"delta": {"content": " unreachable"}}]}
            self._parts = [
                f"data: {json.dumps(p1)}\n\n".encode(),
                f"data: {json.dumps(p2)}\n\n".encode(),
                b"data: [DONE]\n\n",
            ]

        def __iter__(self) -> Iterator[bytes]:
            yield self._parts[0]
            signal.raise_signal(signal.SIGINT)
            yield self._parts[1]
            yield self._parts[2]

    out_c, err_c = io.StringIO(), io.StringIO()
    code_c = main(
        [
            "--workdir",
            str(workdir),
            "--session-dir",
            str(tmp_path / "seam-cancel-sess"),
            "--trace-dir",
            str(tmp_path / "seam-cancel-trace"),
            "--model",
            "gpt-stream",
            "-p",
            "cancel mid stream",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out_c,
        err=err_c,
        provider_registry=_mock_registry(
            lambda req: httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=CancelOnSecondChunk()
            )
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code_c == 130
    assert out_c.getvalue() == "partial\n"
    assert "[cancelled]" in err_c.getvalue()


# --- Stage 4 Wave 2: REPL /btw multi-turn sub-REPL ---


def test_repl_btw_multiturn_commands_signals_and_zero_main_pollution(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    sess_dir = tmp_path / "btw-cli-sess"
    trace_dir = tmp_path / "btw-cli-trace"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        last_user = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
        if last_user.startswith("Main one"):
            return _ok_response(
                {"role": "assistant", "content": "Main one done"},
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )
        if last_user.startswith("Main two"):
            assert not any("Side" in str(m.get("content", "")) for m in body["messages"])
            return _ok_response(
                {"role": "assistant", "content": "Main two done"},
                usage={"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            )
        if last_user == "Side 1?":
            return _ok_response(
                {"role": "assistant", "content": "Side answer 1"},
                usage={"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37},
            )
        if last_user == "Side 2?":
            return _ok_response(
                {"role": "assistant", "content": "Side answer 2"},
                usage={"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48},
            )
        return _ok_response(
            {"role": "assistant", "content": f"Side reply: {last_user}"},
            usage={"prompt_tokens": 50, "completion_tokens": 6, "total_tokens": 56},
        )

    # First flow: /btw (no arg) -> Side 1? -> /help -> /status -> /unknown ->
    # idle Ctrl+C twice within 1s (must stay in btw>) -> EOFError (exits btw> only) ->
    # Main two -> /exit.
    seen_prompts: list[str] = []
    script: list[str | BaseException] = [
        "/help",
        "Main one",
        "/btw",
        "Side 1?",
        "/help",
        "/status",
        "/unknown",
        KeyboardInterrupt(),
        KeyboardInterrupt(),
        "Side 2?",
        EOFError(),
        "Main two",
        "/exit",
    ]

    def scripted_input(prompt: str) -> str:
        seen_prompts.append(prompt)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    out, err = io.StringIO(), io.StringIO()
    times = iter([10.0, 10.1])
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=scripted_input,
        clock=lambda: next(times),
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert seen_prompts.count("lingagent> ") == 5
    assert seen_prompts.count("btw> ") == 8

    out_text = out.getvalue()
    err_text = err.getvalue()
    assert "/btw [question]" in out_text
    assert "Main one done" in out_text
    assert "Side answer 1" in out_text
    assert "Side answer 2" in out_text
    assert "Main two done" in out_text
    assert "Btw commands:" in out_text
    assert "btw questions=1 | snapshot_messages=2 | tokens(prompt=30, completion=7" in out_text
    eof_hint = "Ctrl+Z then Enter" if sys.platform == "win32" else "Ctrl+D"
    assert err_text.count(f"Type /back or press {eof_hint} to return to main session.") == 2
    assert "Press Ctrl+C again within 2s" not in err_text
    assert "Unknown btw command: /unknown" in err_text
    assert "[btw closed] questions=2 |" in err_text

    transcript = json.loads((sess_dir / "transcript.json").read_text(encoding="utf-8"))["items"]
    assert [m["content"] for m in transcript] == [
        "Main one",
        "Main one done",
        "Main two",
        "Main two done",
    ]
    summary = json.loads((trace_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["turns"] == 2
    assert summary["tokens"]["total_tokens"] == 40

    # Second flow: /btw <initial question> runs immediately, keeps btw> open for follow-up,
    # and /back returns cleanly to main REPL; corrupt transcript blocks /btw.
    sess2 = tmp_path / "btw-cli-sess2"
    trace2 = tmp_path / "btw-cli-trace2"
    script2: list[str] = [
        "/btw Initial side question?",
        "Follow-up side?",
        "/back",
        "/exit",
    ]
    seen_prompts2: list[str] = []

    def scripted_input2(prompt: str) -> str:
        seen_prompts2.append(prompt)
        return script2.pop(0)

    out2, err2 = io.StringIO(), io.StringIO()
    code2 = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess2),
            "--trace-dir",
            str(trace2),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out2,
        err=err2,
        input_fn=scripted_input2,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code2 == 0
    assert seen_prompts2 == ["lingagent> ", "btw> ", "btw> ", "lingagent> "]
    assert "Side reply: Initial side question?" in out2.getvalue()
    assert "Side reply: Follow-up side?" in out2.getvalue()
    assert "[btw closed] questions=2 |" in err2.getvalue()

    # Corrupt disk transcript refuses /btw without entering btw>.
    atomic_write_bytes(sess2 / "transcript.json", b"{corrupt")
    prompts3: list[str] = []
    cmds3 = ["/btw", "/exit"]

    def input3(prompt: str) -> str:
        prompts3.append(prompt)
        return cmds3.pop(0)

    err3 = io.StringIO()
    code3 = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--resume",
            str(sess2),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=io.StringIO(),
        err=err3,
        input_fn=input3,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code3 == 0
    assert prompts3 == ["lingagent> ", "lingagent> "]
    assert "[btw error] InvalidTranscriptError:" in err3.getvalue()


def test_repl_btw_running_sigint_stays_in_btw_subrepl(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    sess_dir = tmp_path / "btw-sigint-sess"
    trace_dir = tmp_path / "btw-sigint-trace"

    class CancelBtwStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            p1 = {"choices": [{"delta": {"role": "assistant", "content": "partial btw"}}]}
            p2 = {"choices": [{"delta": {"content": " unreachable"}}]}
            yield f"data: {json.dumps(p1)}\n\n".encode()
            signal.raise_signal(signal.SIGINT)
            yield f"data: {json.dumps(p2)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        last_user = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
        if last_user.startswith("Main setup"):
            return _ok_response(
                {"role": "assistant", "content": "Main ok"},
                usage={"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            )
        if last_user == "Interrupt this":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=CancelBtwStream(),
            )
        return _ok_response(
            {"role": "assistant", "content": "Side continued"},
            usage={"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
        )

    prompts: list[str] = []
    script = ["Main setup", "/btw", "Interrupt this", "Continue side?", "/back", "/exit"]

    def scripted_input(prompt: str) -> str:
        prompts.append(prompt)
        return script.pop(0)

    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-stream",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=scripted_input,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert prompts == [
        "lingagent> ",
        "lingagent> ",
        "btw> ",
        "btw> ",
        "btw> ",
        "lingagent> ",
    ]
    assert "partial btw\n" in out.getvalue()
    assert "Side continued\n" in out.getvalue()
    assert "[cancelling current run...]" in err.getvalue()
    assert "[cancelled]" in err.getvalue()
    assert "[btw closed] questions=2 |" in err.getvalue()


# --- Stage 4 Wave 2: REPL /rewind ---


def test_repl_rewind_auto_checkpoint_modes_one_shot_and_corrupt_skip(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")

    home = tmp_path / "home"
    home.mkdir()
    workdir = tmp_path / "repo"
    workdir.mkdir()
    subprocess.run(["git", "init"], cwd=workdir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test User"], cwd=workdir, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=workdir,
        check=True,
        capture_output=True,
    )
    app_file = workdir / "app.py"
    app_file.write_text("STATE = 'v0'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=workdir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v0"], cwd=workdir, check=True, capture_output=True)

    sess_dir = tmp_path / "rewind-sess"
    trace_dir = tmp_path / "rewind-trace"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        msgs = body["messages"]
        last_role = msgs[-1]["role"]
        last_content = str(msgs[-1].get("content", ""))
        if last_role == "user" and last_content.startswith("step1"):
            return _ok_response({"role": "assistant", "content": "step1 done"})
        if last_role == "user" and last_content.startswith("step2 edit"):
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_r",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "app.py"}'},
                        },
                        {
                            "id": "call_w",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps(
                                    {"path": "app.py", "content": "STATE = 'v2'\n"}
                                ),
                            },
                        },
                    ],
                }
            )
        if last_role == "tool":
            return _ok_response({"role": "assistant", "content": "step2 wrote v2"})
        return _ok_response({"role": "assistant", "content": "ok"})

    # 1. Auto-checkpoints before step1/step2/step3, /rewind list, one-shot rewind
    #    truncating future records, no-arg default-to-latest, --chat, and bad flags.
    cmds = [
        "/help",
        "/rewind list",
        "/rewind",
        "step1",
        "step2 edit",
        "step3",
        "/rewind list",
        "/rewind cp-0001",
        "/rewind cp-0003",
        "/rewind",
        "/rewind 1 --chat",
        "/rewind 1 --chat --code",
        "/exit",
    ]

    def input1(_prompt: str) -> str:
        return cmds.pop(0)

    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--session-dir",
            str(sess_dir),
            "--trace-dir",
            str(trace_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=input1,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    out_text = out.getvalue()
    err_text = err.getvalue()
    assert "/rewind [id|list] [--chat|--code]" in out_text
    assert "No checkpoints recorded yet." in out_text
    assert "cp-0001" in out_text and "cp-0002" in out_text and "[code+chat]" in out_text
    # One-shot rewind to cp-0001 truncates the future cp-0002/cp-0003 records.
    assert "Rewound to cp-0001 (chat=yes, code=yes;" in out_text
    assert "Unknown checkpoint" in err_text  # cp-0003 was truncated
    # No-arg defaults to the latest surviving checkpoint (cp-0001); --chat works.
    assert "Rewound to cp-0001 (chat=yes, code=no;" in out_text
    assert "Specify at most one of --chat or --code" in err_text
    # Rewind is one-shot: no undo hint is ever printed (issue #55).
    assert "Undo with" not in out_text
    assert app_file.read_text(encoding="utf-8") == "STATE = 'v0'\n"

    # 2. Corrupt disk transcript before next user prompt logs [checkpoint warning]
    #    without blocking agent.run() self-healing rollback.
    atomic_write_bytes(sess_dir / "transcript.json", b"{corrupt json")
    cmds2 = ["recover turn", "/exit"]

    def input2(_prompt: str) -> str:
        return cmds2.pop(0)

    out2, err2 = io.StringIO(), io.StringIO()
    code2 = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--resume",
            str(sess_dir),
            "--model",
            "gpt-test",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out2,
        err=err2,
        input_fn=input2,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code2 == 0
    assert "[checkpoint warning] Skipped auto-checkpoint:" in err2.getvalue()
    assert "ok" in out2.getvalue()


# --- thinking effort (issue #54) ---


def test_effort_flag_forwarding_and_invalid_value_exit_code(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    cfg = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test", "--effort", "high"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    assert cfg.thinking_effort == "high"

    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "--effort", "bogus"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=lambda _: "/exit",
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 2
    assert "Unsupported thinking_effort 'bogus'" in err.getvalue()


def test_effort_flag_reaches_request_body(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _ok_response({"role": "assistant", "content": "done"})

    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "--effort", "high", "-p", "hi"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    assert seen[0]["reasoning_effort"] == "high"


def test_effort_repl_query_set_status_and_invalid_level(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    inputs = iter(
        [
            "/help",
            "/effort",
            "/effort high",
            "/effort",
            "/status",
            "/effort bogus",
            "/effort",
            "/exit",
        ]
    )
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=lambda _: next(inputs),
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    text = out.getvalue()
    assert "/effort [level]" in text
    assert "effort=off | mode=auto)" in text  # banner (mode added by issue #60)
    assert "effort=off (levels: off, low, medium, high" in text
    assert "Thinking effort set to: high" in text
    assert "| effort=high" in text  # /status reflects the live switch
    assert text.count("effort=high (levels:") == 2  # query before & after invalid switch
    assert "[effort error] Unknown level 'bogus'" in err.getvalue()


def test_effort_set_without_runtime_reports_error(tmp_path: Path) -> None:
    from lingagent.cli.main import _handle_slash_command

    home, workdir = _make_home_and_work(tmp_path)
    cfg = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    err = io.StringIO()
    res = _handle_slash_command(
        "/effort low",
        agent=None,  # type: ignore[arg-type]
        config=cfg,
        out=io.StringIO(),
        err=err,
        runtime=None,
    )
    assert res is False
    assert "[effort error] runtime is not available." in err.getvalue()


# --- permission gating (issue #60) ---


def _bash_tool_call_handler(
    seen: list[dict[str, Any]], command: str = "echo hi"
) -> Callable[[httpx.Request], httpx.Response]:
    """Two-turn mock: turn 1 calls bash, turn 2 finishes; records request bodies."""
    turns = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turns
        turns += 1
        seen.append(json.loads(req.content))
        if turns == 1:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": command}),
                            },
                        }
                    ],
                }
            )
        return _ok_response({"role": "assistant", "content": "done"})

    return handler


def test_mode_flag_forwarding_and_invalid_value_exit_code(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    cfg = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test", "--mode", "turbo"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    assert cfg.permission_mode == "turbo"

    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "--mode", "bogus"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=lambda _: "/exit",
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 2
    assert "Unsupported permission_mode 'bogus'" in err.getvalue()


def test_mode_repl_query_set_status_and_invalid_level(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    inputs = iter(
        [
            "/help",
            "/mode",
            "/mode TURBO",
            "/mode",
            "/status",
            "/mode bogus",
            "/mode",
            "/exit",
        ]
    )
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        input_fn=lambda _: next(inputs),
        provider_registry=_mock_registry(
            lambda req: _ok_response({"role": "assistant", "content": "ok"})
        ),
        shell_backend_factory=FakeShellBackend,
    )
    assert code == 0
    text = out.getvalue()
    assert "/mode [mode]" in text
    assert "mode=auto)" in text  # banner
    assert "mode=auto (modes: request-review, auto, turbo" in text
    assert "Permission mode set to: turbo" in text  # case-insensitive set
    assert "| mode=turbo" in text  # /status reflects the live switch
    assert text.count("mode=turbo (modes:") == 2  # query before & after invalid switch
    assert "[mode error] Unknown mode 'bogus'" in err.getvalue()


def test_mode_set_without_hook_reports_error(tmp_path: Path) -> None:
    from lingagent.cli.main import _handle_slash_command

    home, workdir = _make_home_and_work(tmp_path)
    cfg = load_config(
        ["--workdir", str(workdir), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        cwd=workdir,
    )
    err = io.StringIO()
    res = _handle_slash_command(
        "/mode turbo",
        agent=None,  # type: ignore[arg-type]
        config=cfg,
        out=io.StringIO(),
        err=err,
        approval_hook=None,
    )
    assert res is False
    assert "[mode error] approval hook is not available." in err.getvalue()


def test_approval_enter_approves_execution(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []
    backend = FakeShellBackend()
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "-p", "run"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(_bash_tool_call_handler(seen)),
        shell_backend_factory=lambda: backend,
        is_tty=lambda: True,
        key_reader=lambda: "\r",
    )
    assert code == 0
    assert len(backend.calls) == 1
    assert "[approval] bash: echo hi (Enter=approve Esc=deny a=always)" in err.getvalue()


def test_approval_esc_denies_and_model_sees_reason(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []
    backend = FakeShellBackend()
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "-p", "run"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(_bash_tool_call_handler(seen)),
        shell_backend_factory=lambda: backend,
        is_tty=lambda: True,
        key_reader=lambda: "\x1b",
    )
    assert code == 0
    assert backend.calls == []
    tool_msg = seen[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert "denied by hook" in tool_msg["content"]
    assert "approval prompt" in tool_msg["content"]


def test_approval_always_skips_second_prompt(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []
    turns = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turns
        turns += 1
        seen.append(json.loads(req.content))
        if turns <= 2:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{turns}",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": f"echo {turns}"}),
                            },
                        }
                    ],
                }
            )
        return _ok_response({"role": "assistant", "content": "done"})

    keys = iter(["a"])

    def reader() -> str:
        try:
            return next(keys)
        except StopIteration:
            raise AssertionError("approval prompt shown again after 'always'") from None

    backend = FakeShellBackend()
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "-p", "run"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=lambda: backend,
        is_tty=lambda: True,
        key_reader=reader,
    )
    assert code == 0
    assert len(backend.calls) == 2
    assert err.getvalue().count("[approval]") == 1


def test_approval_ctrl_c_cancels_run_exit_130(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []
    backend = FakeShellBackend()
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "-p", "run"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(_bash_tool_call_handler(seen)),
        shell_backend_factory=lambda: backend,
        is_tty=lambda: True,
        key_reader=lambda: "\x03",
    )
    assert code == 130
    assert "[cancelled]" in err.getvalue()
    assert backend.calls == []


def test_headless_denies_without_tty_and_hints_turbo(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []
    backend = FakeShellBackend()
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "-p", "run"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(_bash_tool_call_handler(seen)),
        shell_backend_factory=lambda: backend,
        is_tty=lambda: False,
    )
    assert code == 0
    assert backend.calls == []
    assert "[approval]" not in err.getvalue()
    tool_msg = seen[1]["messages"][-1]
    assert "denied by hook" in tool_msg["content"]
    assert "--mode turbo" in tool_msg["content"]


def test_headless_auto_allows_read_file(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    (workdir / "hello.txt").write_text("world\n", encoding="utf-8")
    seen: list[dict[str, Any]] = []
    turns = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turns
        turns += 1
        seen.append(json.loads(req.content))
        if turns == 1:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "hello.txt"}',
                            },
                        }
                    ],
                }
            )
        return _ok_response({"role": "assistant", "content": "done"})

    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--cli", "--workdir", str(workdir), "--model", "gpt-test", "-p", "read"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
        is_tty=lambda: False,
    )
    assert code == 0
    assert "world" in seen[1]["messages"][-1]["content"]
    assert "[approval]" not in err.getvalue()


def test_turbo_mode_executes_without_approval(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    seen: list[dict[str, Any]] = []
    backend = FakeShellBackend()
    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--model",
            "gpt-test",
            "--mode",
            "turbo",
            "-p",
            "run",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(_bash_tool_call_handler(seen)),
        shell_backend_factory=lambda: backend,
        is_tty=lambda: False,
    )
    assert code == 0
    assert len(backend.calls) == 1
    assert "[approval]" not in err.getvalue()


def test_request_review_asks_even_for_read_file(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)
    (workdir / "hello.txt").write_text("world\n", encoding="utf-8")
    seen: list[dict[str, Any]] = []
    turns = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turns
        turns += 1
        seen.append(json.loads(req.content))
        if turns == 1:
            return _ok_response(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "hello.txt"}',
                            },
                        }
                    ],
                }
            )
        return _ok_response({"role": "assistant", "content": "done"})

    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--cli",
            "--workdir",
            str(workdir),
            "--model",
            "gpt-test",
            "--mode",
            "request-review",
            "-p",
            "read",
        ],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
        provider_registry=_mock_registry(handler),
        shell_backend_factory=FakeShellBackend,
        is_tty=lambda: True,
        key_reader=lambda: "\r",
    )
    assert code == 0
    assert "[approval] read_file:" in err.getvalue()
    assert "world" in seen[1]["messages"][-1]["content"]
