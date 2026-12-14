"""Offline unit tests for lingagent.prompts and lingagent.cli.main."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import io
import json
from pathlib import Path
import signal
import threading
from typing import Any

import httpx
import pytest

import lingagent
from lingagent.cli.main import (
    ConfigError,
    _assemble_agent,
    _build_arg_parser,
    _run_with_sigint_cancel,
    load_config,
    main,
)
from lingagent.core.types import AuthError, ShellRunResult
from lingagent.prompts import load_prompt
from lingagent.providers import OpenAIChatProvider, Pricing, ProviderRegistry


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


def _mock_registry(
    handler: Callable[[httpx.Request], httpx.Response],
    created_providers: list[OpenAIChatProvider] | None = None,
) -> ProviderRegistry:
    transport = httpx.MockTransport(handler)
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
    for sym in ("main", "CLIConfig", "ConfigError", "load_config", "load_prompt"):
        assert sym not in lingagent.__all__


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
            "[pricing]\n"
            "input_per_mtok = 1.0\n"
            "output_per_mtok = 2.0\n"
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
    assert cfg.pricing == Pricing(input_per_mtok=1.0, output_per_mtok=2.0)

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


def test_toml_whitelist_rejects_api_key_unknown_and_bad_pricing(tmp_path: Path) -> None:
    home, workdir = _make_home_and_work(tmp_path)

    bad_cases: list[tuple[str, str]] = [
        ('model = "m"\napi_key = "sk-secret"\n', "plaintext 'api_key' is forbidden"),
        ('model = "m"\nmax_turn = 5\n', "unknown configuration key"),
        ('model = "m"\nmax_turns = true\n', "max_turns must be an int"),
        ('model = "m"\ntool_output_max_chars = 100\n', "tool_output_max_chars must be >= 1000"),
        ('model = "m"\nallow_outside_workdir = "yes"\n', "must be a boolean"),
        ('model = "m"\n[pricing]\ninput_per_mtok = 1.0\n', "requires both"),
        (
            'model = "m"\n[pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\nextra = 3\n',
            "unknown key",
        ),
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
    code = main(["--workdir", str(workdir)], env={}, home=home, out=out, err=err)
    assert code == 2
    assert "No model configured" in err.getvalue()

    # 2. Missing API key env
    err = io.StringIO()
    code = main(
        ["--workdir", str(workdir), "--model", "gpt-test"],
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
        ["--workdir", str(workdir), "--provider", "openai-compatible", "--model", "deepseek"],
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
        ["--workdir", str(workdir), "--profile", "freehand", "--model", "m"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "Unsupported profile" in err.getvalue()

    # 5. workdir == home overlaps default ~/.lingagent/sessions -> clear error unless --session-dir
    err = io.StringIO()
    code = main(
        ["--workdir", str(home), "--model", "gpt-test"],
        env={"OPENAI_API_KEY": "sk-test"},
        home=home,
        out=out,
        err=err,
    )
    assert code == 2
    assert "--session-dir" in err.getvalue()

    # Passing --session-dir outside workdir succeeds cleanly.
    ext_session = tmp_path / "ext-session"
    reg = _mock_registry(lambda req: _ok_response({"role": "assistant", "content": "hi"}))
    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--workdir",
            str(home),
            "--session-dir",
            str(ext_session),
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
    for bad_flag in (["--timeout", "nan"], ["--max-cost", "-1"]):
        err = io.StringIO()
        code_bad = main(
            ["--workdir", str(workdir), "--model", "gpt-test", *bad_flag],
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

    with contextlib.ExitStack() as stack:
        agent = _assemble_agent(
            cfg,
            env={"CUSTOM_KEY": "sk-custom"},
            home=home,
            err=io.StringIO(),
            stack=stack,
            provider_registry=_mock_registry(
                lambda req: _ok_response({"role": "assistant", "content": "ok"})
            ),
            shell_backend_factory=lambda: backend,
        )
        res = agent._tools.dispatch("bash", {"command": "echo hi"}, agent._tool_ctx)
        assert not res.is_error
        assert backend.calls[0]["timeout_s"] == 30
        assert backend.calls[0]["redact_env_keys"] == {"CUSTOM_KEY"}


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
    assert "[tool] read_file ..." in err.getvalue()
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
    code3 = main(
        ["--workdir", str(workdir), "--model", "gpt-test", "-p", "run bash"],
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
    with contextlib.ExitStack() as stack:
        agent = _assemble_agent(
            cfg,
            env={"OPENAI_API_KEY": "sk-test"},
            home=home,
            err=err,
            stack=stack,
            provider_registry=_mock_registry(handler),
            shell_backend_factory=InterruptingBackend,
        )
        res = _run_with_sigint_cancel(agent, "run slow", err)
    assert res.status == "cancelled"
    assert "[cancelling current run...]" in err.getvalue()
    assert signal.getsignal(signal.SIGINT) is prev_handler
    assert agent.store.load()[-1]["content"] == "[Cancelled before completion]"

    # Non-main thread skips signal.signal() cleanly without ValueError.
    worker_results: list[str] = []

    def worker() -> None:
        with contextlib.ExitStack() as stack:
            ag = _assemble_agent(
                cfg,
                env={"OPENAI_API_KEY": "sk-test"},
                home=home,
                err=io.StringIO(),
                stack=stack,
                provider_registry=_mock_registry(
                    lambda req: _ok_response({"role": "assistant", "content": "thread ok"})
                ),
                shell_backend_factory=FakeShellBackend,
            )
            worker_results.append(_run_with_sigint_cancel(ag, "hi", io.StringIO()).status)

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
        ["--workdir", str(workdir), "--model", "gpt-test", "--context-window", "128000"],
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
        total_cost_usd = None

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
        ["--workdir", str(workdir), "--model", "gpt-test"],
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
        ["--workdir", str(workdir), "--model", "gpt-test"],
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
