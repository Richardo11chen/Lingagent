"""Tests for lingagent.tools.shell: real subprocess behavior + pure helper units."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading

import pytest

from lingagent.core.protocols import ShellBackend
from lingagent.core.types import ShellRunResult
import lingagent.tools.shell as shell_mod
from lingagent.tools.shell import (
    GitBashShellBackend,
    PosixShellBackend,
    ShellBackendError,
    _build_env,
    create_shell_backend,
)


@pytest.fixture
def backend() -> ShellBackend:
    try:
        return create_shell_backend()
    except ShellBackendError as exc:
        pytest.skip(f"shell unavailable: {exc}")


def _run(
    backend: ShellBackend,
    command: str,
    tmp_path: Path,
    *,
    timeout_s: int = 10,
    cancel: threading.Event | None = None,
    redact_env_keys: set[str] | None = None,
) -> ShellRunResult:
    return backend.run(
        command,
        cwd=tmp_path,
        output_file=tmp_path / "out.log",
        timeout_s=timeout_s,
        cancel=cancel,
        redact_env_keys=redact_env_keys,
    )


def test_echo_exit_code_and_output_file(backend: ShellBackend, tmp_path: Path) -> None:
    result = _run(backend, "echo hello", tmp_path)
    assert result.exit_code == 0
    assert "hello" in result.output_preview
    assert result.total_bytes > 0
    assert (tmp_path / "out.log").read_text(encoding="utf-8") == result.output_preview
    assert not result.timed_out and not result.cancelled


def test_nonzero_exit_and_stderr_merged(backend: ShellBackend, tmp_path: Path) -> None:
    result = _run(backend, "echo oops >&2; exit 3", tmp_path)
    assert result.exit_code == 3
    assert "oops" in result.output_preview


def test_cwd_is_respected(backend: ShellBackend, tmp_path: Path) -> None:
    result = _run(backend, "pwd", tmp_path)
    assert tmp_path.name in result.output_preview


def test_timeout_kills_process_tree(backend: ShellBackend, tmp_path: Path) -> None:
    # "; echo never" defeats bash's exec optimization so a real 2-level tree exists.
    result = _run(backend, "sleep 5; echo never", tmp_path, timeout_s=1)
    assert result.timed_out
    assert result.exit_code != 0
    assert result.elapsed_s < 4


def test_cancel_kills_process_tree(backend: ShellBackend, tmp_path: Path) -> None:
    cancel = threading.Event()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    try:
        result = _run(backend, "sleep 5; echo never", tmp_path, timeout_s=30, cancel=cancel)
    finally:
        timer.cancel()
    assert result.cancelled
    assert not result.timed_out
    assert result.elapsed_s < 4


def test_pre_cancelled_never_launches(backend: ShellBackend, tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    result = _run(backend, "sleep 5; echo never", tmp_path, cancel=cancel)
    assert result.cancelled
    assert result.exit_code is None
    assert result.elapsed_s < 1


def test_api_keys_redacted_from_subprocess_env(
    backend: ShellBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LINGAGENT_TEST_API_KEY", "secret123")
    monkeypatch.setenv("LINGAGENT_TEST_TOKEN", "tok456")
    result = _run(
        backend,
        'printf "%s|%s" "$LINGAGENT_TEST_API_KEY" "$LINGAGENT_TEST_TOKEN"',
        tmp_path,
        redact_env_keys={"LINGAGENT_TEST_TOKEN"},
    )
    assert result.output_preview == "|"


def test_large_output_preview_reads_edges_only(backend: ShellBackend, tmp_path: Path) -> None:
    result = _run(backend, 'head -c 5242880 /dev/zero | tr "\\0" "x"', tmp_path, timeout_s=30)
    assert result.exit_code == 0
    assert result.total_bytes == 5 * 1024 * 1024
    assert len(result.output_preview) <= 4 * 1024 * 1024 + 100
    assert result.output_preview.startswith("x")
    assert result.output_preview.endswith("x")
    assert "middle bytes omitted" in result.output_preview


def test_build_env_redaction_and_windows_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_API_KEY", "k")
    monkeypatch.setenv("MY_SECRET", "s")
    env = _build_env({"MY_SECRET"}, windows=True, usr_bin=Path("C:/Git/usr/bin"))
    assert "SOME_API_KEY" not in env
    assert "MY_SECRET" not in env
    assert env["MSYS_NO_PATHCONV"] == "1"
    assert env["PYTHONUTF8"] == "1"
    assert env["LC_ALL"] == "C.UTF-8"
    assert env["PATH"].endswith(str(Path("C:/Git/usr/bin")))

    posix_env = _build_env(None, windows=False)
    assert "MSYS_NO_PATHCONV" not in posix_env
    assert "SOME_API_KEY" not in posix_env


def test_headless_env_forced_on_both_platforms(monkeypatch: pytest.MonkeyPatch) -> None:
    # User-configured interactive values must be overridden, not respected.
    monkeypatch.setenv("PAGER", "less")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "1")
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("SSH_ASKPASS_REQUIRE", "force")
    for windows in (True, False):
        env = _build_env(None, windows=windows)
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert env["GCM_INTERACTIVE"] == "never"
        assert env["SSH_ASKPASS_REQUIRE"] == "never"
        assert env["PAGER"] == "cat"
        assert env["GIT_PAGER"] == "cat"
        assert env["NO_COLOR"] == "1"
        assert env["TERM"] == "dumb"


def test_wsl_bash_override_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "System32" / "bash.exe"
    fake.parent.mkdir()
    fake.write_bytes(b"fake")
    monkeypatch.setenv("LINGAGENT_BASH", str(fake))
    with pytest.raises(ShellBackendError, match="WSL"):
        GitBashShellBackend()


def test_missing_bash_override_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LINGAGENT_BASH", str(tmp_path / "nope" / "bash.exe"))
    with pytest.raises(ShellBackendError, match="unusable"):
        GitBashShellBackend()


@pytest.mark.skipif(os.name != "nt", reason="Git Bash discovery is Windows-specific")
def test_git_bash_discovered_on_windows() -> None:
    backend = create_shell_backend()
    assert isinstance(backend, GitBashShellBackend)
    assert backend.os_name == "windows"

class FakeProc:
    def __init__(self, wait_exc: BaseException | None = None) -> None:
        self.pid = 4242
        self.returncode = -9
        self.killed = False
        self.wait_exc = wait_exc
        self.wait_calls = 0

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.wait_exc is not None and self.wait_calls == 1:
            raise self.wait_exc
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def test_keyboard_interrupt_during_polling_kills_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = FakeProc(wait_exc=KeyboardInterrupt())
    monkeypatch.setattr(shell_mod.subprocess, "Popen", lambda *a, **k: proc)
    killed: list[object] = []
    monkeypatch.setattr(shell_mod, "_kill_tree", lambda p: killed.append(p))
    with pytest.raises(KeyboardInterrupt):
        shell_mod._run_shell(
            ["true"],
            cwd=tmp_path,
            output_file=tmp_path / "o.log",
            timeout_s=5,
            cancel=None,
            env={},
        )
    assert killed == [proc]


@pytest.mark.skipif(os.name != "nt", reason="taskkill fallback is Windows-specific")
def test_taskkill_timeout_falls_back_to_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc()

    def raise_timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("taskkill", 5)

    monkeypatch.setattr(shell_mod.subprocess, "run", raise_timeout)
    shell_mod._kill_tree(proc)  # type: ignore[arg-type]
    assert proc.killed


@pytest.mark.skipif(os.name == "nt", reason="killpg fallback is POSIX-specific")
def test_killpg_permission_error_falls_back_to_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc()

    def deny(*args: object) -> None:
        raise PermissionError()

    monkeypatch.setattr(shell_mod.os, "killpg", deny)
    shell_mod._kill_tree(proc)  # type: ignore[arg-type]
    assert proc.killed


def test_redaction_case_insensitive_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_PROVIDER_KEY", "x")
    env = _build_env({"my_provider_key"}, windows=True)
    assert "MY_PROVIDER_KEY" not in env
    # POSIX env keys are case-sensitive: only exact names are redacted there.
    posix_env = _build_env({"my_provider_key"}, windows=False)
    assert "MY_PROVIDER_KEY" in posix_env
    assert "PATH" in _build_env({"path"}, windows=False)


def test_usr_bin_derivation_and_bash_path_validation(tmp_path: Path) -> None:
    root = tmp_path / "Git"
    for rel in ("bin", "usr/bin"):
        bash = root / rel / "bash.exe"
        bash.parent.mkdir(parents=True, exist_ok=True)
        bash.write_bytes(b"fake")
        backend = GitBashShellBackend(bash_path=bash)
        assert backend._usr_bin == root / "usr" / "bin"

    with pytest.raises(ShellBackendError, match="not a usable"):
        GitBashShellBackend(bash_path=tmp_path / "missing.exe")

    wsl = tmp_path / "System32" / "bash.exe"
    wsl.parent.mkdir()
    wsl.write_bytes(b"fake")
    with pytest.raises(ShellBackendError, match="not a usable"):
        GitBashShellBackend(bash_path=wsl)


def test_preview_folds_cr_progress_and_keeps_disk_raw(
    backend: ShellBackend, tmp_path: Path
) -> None:
    result = _run(backend, r"printf '10%%\r50%%\r100%%\n'", tmp_path)
    assert result.exit_code == 0
    assert result.output_preview == "100%\n"
    # The on-disk log must stay byte-exact for lossless tracing.
    assert (tmp_path / "out.log").read_bytes() == b"10%\r50%\r100%\n"


def test_preview_strips_ansi_and_control_chars(backend: ShellBackend, tmp_path: Path) -> None:
    result = _run(backend, r"printf '\033[31mred\033[0m a\x00b\x07c\n'", tmp_path)
    assert result.exit_code == 0
    assert result.output_preview == "red abc\n"
    assert b"\x1b[31m" in (tmp_path / "out.log").read_bytes()


def test_posix_backend_fails_fast_on_missing_bash(tmp_path: Path) -> None:
    with pytest.raises(ShellBackendError, match="not found or not executable"):
        PosixShellBackend(bash_path=tmp_path / "nope" / "bash")
    directory = tmp_path / "adir"
    directory.mkdir()
    with pytest.raises(ShellBackendError, match="not found or not executable"):
        PosixShellBackend(bash_path=directory)


@pytest.mark.skipif(os.name == "nt", reason="default /bin/bash check is POSIX-specific")
def test_posix_backend_default_init_succeeds() -> None:
    backend = PosixShellBackend()
    assert backend.os_name == "posix"


def test_clean_preview_crlf_keeps_content() -> None:
    assert shell_mod._clean_preview("a\r\nb\r\n") == "a\nb\n"


def test_clean_preview_osc_both_terminators() -> None:
    assert shell_mod._clean_preview("\x1b]0;title\x07ok") == "ok"
    assert shell_mod._clean_preview("\x1b]0;title\x1b\\ok") == "ok"


def test_clean_preview_ansi_with_cr_progress() -> None:
    assert shell_mod._clean_preview("\x1b[32m10%\x1b[0m\r\x1b[32m100%\x1b[0m\n") == "100%\n"


def test_clean_preview_pure_cr_empty_line() -> None:
    assert shell_mod._clean_preview("\r\r\n") == "\n"


def test_clean_preview_truecolor_colon_sgr() -> None:
    assert shell_mod._clean_preview("\x1b[38:2::255:0:0mred\x1b[0m") == "red"


def test_clean_preview_charset_switch() -> None:
    assert shell_mod._clean_preview("\x1b(Bplain") == "plain"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits are Unix-specific")
def test_posix_backend_rejects_non_executable_file(tmp_path: Path) -> None:
    fake = tmp_path / "bash"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o644)
    with pytest.raises(ShellBackendError, match="not found or not executable"):
        PosixShellBackend(bash_path=fake)


@pytest.mark.skipif(os.name == "nt", reason="custom bash execution test is POSIX-specific")
def test_posix_backend_runs_with_custom_bash_path(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not on PATH")
    backend = PosixShellBackend(bash_path=Path(bash))
    result = backend.run(
        "echo custom-ok", cwd=tmp_path, output_file=tmp_path / "o.log", timeout_s=10
    )
    assert result.exit_code == 0
    assert "custom-ok" in result.output_preview


def test_output_limit_kills_runaway_command(
    backend: ShellBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shell_mod, "_MAX_OUTPUT_BYTES", 1024 * 1024)
    result = _run(backend, "yes", tmp_path, timeout_s=30)
    assert result.output_limit_exceeded
    assert not result.timed_out
    assert not result.cancelled
    assert result.exit_code != 0
    assert result.elapsed_s < 10
    assert result.total_bytes > 1024 * 1024
