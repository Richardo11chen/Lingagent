"""Tests for lingagent.tools.shell: real subprocess behavior + pure helper units."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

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
    # The built-in list stays conservative: credentials the agent needs for
    # commands like `gh` must pass through unless explicitly configured.
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GH_TOKEN", "t")
    assert "GITHUB_TOKEN" in _build_env(None, windows=False)
    assert "GH_TOKEN" in _build_env(None, windows=True)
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


def test_missing_bash_override_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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


# --- graceful termination (issue #12 batch 2, POSIX signal semantics) ---


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics")
def test_timeout_sends_sigterm_then_sweep(tmp_path: Path) -> None:
    backend = PosixShellBackend(grace_s=0.3)
    marker = tmp_path / "term.log"
    # `sleep & wait` makes the TERM trap fire promptly (wait is interruptible).
    command = f"trap 'echo TERMED >> {marker}' TERM; sleep 30 & wait"
    result = _run(backend, command, tmp_path, timeout_s=1)
    assert result.timed_out
    # The trap ran: the graceful phase really delivered SIGTERM before the sweep.
    assert marker.exists()
    assert "TERMED" in marker.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics")
def test_zero_grace_skips_sigterm(tmp_path: Path) -> None:
    backend = PosixShellBackend(grace_s=0)
    marker = tmp_path / "term.log"
    command = f"trap 'echo TERMED >> {marker}' TERM; sleep 30 & wait"
    result = _run(backend, command, tmp_path, timeout_s=1)
    assert result.timed_out
    # grace_s=0 restores the legacy direct-kill behavior: no TERM, no trap.
    assert not marker.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics")
def test_output_limit_kills_without_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shell_mod, "_MAX_OUTPUT_BYTES", 1024 * 1024)
    backend = PosixShellBackend(grace_s=0.3)
    marker = tmp_path / "term.log"
    command = f"trap 'echo TERMED >> {marker}' TERM; yes"
    result = _run(backend, command, tmp_path, timeout_s=30)
    assert result.output_limit_exceeded
    # Runaway output is killed immediately: a grace period would let it keep
    # writing, and SIGTERM would have run the trap. Neither may happen.
    assert not marker.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics")
def test_sweep_reaps_term_ignoring_grandchild_after_leader_exit(tmp_path: Path) -> None:
    backend = PosixShellBackend(grace_s=0.3)
    pidfile = tmp_path / "grandchild.pid"
    # Leader dies on SIGTERM (default disposition); the grandchild ignores TERM
    # and busy-loops on pure builtins: no TERM-killable child may let it exit
    # naturally, so only the SIGKILL sweep can stop it.
    command = f"bash -c 'trap \"\" TERM; echo $$ > {pidfile}; while :; do :; done' & sleep 30"
    result = _run(backend, command, tmp_path, timeout_s=1)
    assert result.timed_out
    assert pidfile.exists()
    pid = int(pidfile.read_text(encoding="utf-8").strip())
    # The post-grace SIGKILL sweep must reap the orphan even though the group
    # leader already exited; init reaps it, so kill(pid, 0) ends up raising.
    try:
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"grandchild {pid} survived the SIGKILL sweep")
    finally:
        # Never leave a busy-looping orphan behind, even on assertion failure.
        try:
            os.kill(pid, getattr(signal, "SIGKILL", 9))
        except ProcessLookupError:
            pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics")
def test_kill_tree_on_exited_group_is_noop(tmp_path: Path) -> None:
    proc = subprocess.Popen(["/bin/bash", "-c", "exit 0"], start_new_session=True, cwd=tmp_path)
    proc.wait()
    # Empty group: SIGTERM and SIGKILL both raise ESRCH; neither may propagate.
    shell_mod._kill_tree(proc, grace_s=0.2)


def test_posix_grace_s_validation(tmp_path: Path) -> None:
    # A fake executable satisfies the bash check on both platforms, so the
    # grace_s validation itself is exercised everywhere.
    fake_bash = tmp_path / "bash"
    fake_bash.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bash.chmod(0o755)
    for bad in (-1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            PosixShellBackend(bash_path=fake_bash, grace_s=bad)
    ok = PosixShellBackend(bash_path=fake_bash, grace_s=0.5)
    assert ok._grace_s == 0.5
    # The contract pins the default grace window at 2 seconds.
    assert PosixShellBackend(bash_path=fake_bash)._grace_s == 2.0


def test_kill_tree_grace_signal_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    # Branch-level unit complementing the real-process tests: record the signal
    # order of the POSIX path regardless of the host OS. Windows' signal module
    # lacks SIGKILL; its POSIX value is always 9, patched in for the duration.
    monkeypatch.setattr(shell_mod.os, "name", "posix")
    sigkill = getattr(signal, "SIGKILL", 9)
    monkeypatch.setattr(shell_mod.signal, "SIGKILL", sigkill, raising=False)
    sent: list[int] = []
    monkeypatch.setattr(shell_mod.os, "killpg", lambda pid, sig: sent.append(sig), raising=False)

    # Graceful: SIGTERM, then the unconditional SIGKILL sweep.
    shell_mod._kill_tree(FakeProc(), grace_s=0.2)  # type: ignore[arg-type]
    assert sent == [signal.SIGTERM, sigkill]

    # Zero grace restores the legacy direct kill.
    sent.clear()
    shell_mod._kill_tree(FakeProc(), grace_s=0.0)  # type: ignore[arg-type]
    assert sent == [sigkill]

    # Leader still alive at grace expiry (wait times out): the sweep still fires.
    sent.clear()
    proc = FakeProc(wait_exc=subprocess.TimeoutExpired("c", 0.2))
    shell_mod._kill_tree(proc, grace_s=0.2)  # type: ignore[arg-type]
    assert sent == [signal.SIGTERM, sigkill]

    # Group already gone at SIGTERM (ESRCH): the sweep is still attempted.
    sent.clear()

    def term_gone(pid: int, sig: int) -> None:
        if sig == signal.SIGTERM:
            raise ProcessLookupError()
        sent.append(sig)

    monkeypatch.setattr(shell_mod.os, "killpg", term_gone)
    shell_mod._kill_tree(FakeProc(), grace_s=0.2)  # type: ignore[arg-type]
    assert sent == [sigkill]

    # Both signals hit ESRCH: the proc.kill() fallback fires, nothing propagates.
    fallback_proc = FakeProc()

    def all_gone(pid: int, sig: int) -> None:
        raise ProcessLookupError()

    monkeypatch.setattr(shell_mod.os, "killpg", all_gone)
    shell_mod._kill_tree(fallback_proc, grace_s=0.2)  # type: ignore[arg-type]
    assert fallback_proc.killed


def test_grace_wait_interrupted_still_kills_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A KeyboardInterrupt during the grace wait must not swallow the sweep nor
    # the exception: SIGKILL still fires and KI propagates (cancel contract).
    monkeypatch.setattr(shell_mod.os, "name", "posix")
    sigkill = getattr(signal, "SIGKILL", 9)
    monkeypatch.setattr(shell_mod.signal, "SIGKILL", sigkill, raising=False)
    sent: list[int] = []
    monkeypatch.setattr(shell_mod.os, "killpg", lambda pid, sig: sent.append(sig), raising=False)

    class InterruptedProc(FakeProc):
        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired("c", 0.2)
            if self.wait_calls == 2:
                raise KeyboardInterrupt()
            return self.returncode

    monkeypatch.setattr(shell_mod.subprocess, "Popen", lambda *a, **k: InterruptedProc())
    with pytest.raises(KeyboardInterrupt):
        shell_mod._run_shell(
            ["true"],
            cwd=tmp_path,
            output_file=tmp_path / "o.log",
            timeout_s=0,
            cancel=None,
            env={},
            kill_grace_s=0.5,
        )
    assert sent == [signal.SIGTERM, sigkill]


def test_run_shell_grace_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Runaway output must skip the grace period; timeout must use it.
    proc = FakeProc(wait_exc=subprocess.TimeoutExpired("c", 0.2))
    monkeypatch.setattr(shell_mod.subprocess, "Popen", lambda *a, **k: proc)
    graces: list[float] = []
    monkeypatch.setattr(shell_mod, "_kill_tree", lambda p, *, grace_s=0.0: graces.append(grace_s))

    monkeypatch.setattr(shell_mod, "_MAX_OUTPUT_BYTES", -1)
    result = shell_mod._run_shell(
        ["true"],
        cwd=tmp_path,
        output_file=tmp_path / "o.log",
        timeout_s=5,
        cancel=None,
        env={},
        kill_grace_s=0.5,
    )
    assert result.output_limit_exceeded
    assert graces == [0.0]

    graces.clear()
    monkeypatch.setattr(shell_mod, "_MAX_OUTPUT_BYTES", 100 * 1024 * 1024)
    proc2 = FakeProc(wait_exc=subprocess.TimeoutExpired("c", 0.2))
    monkeypatch.setattr(shell_mod.subprocess, "Popen", lambda *a, **k: proc2)
    result = shell_mod._run_shell(
        ["true"],
        cwd=tmp_path,
        output_file=tmp_path / "o2.log",
        timeout_s=0,
        cancel=None,
        env={},
        kill_grace_s=0.5,
    )
    assert result.timed_out
    assert graces == [0.5]

    # Cancel takes the same graceful route as timeout.
    graces.clear()
    cancel = threading.Event()

    class CancelProc(FakeProc):
        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                cancel.set()
                raise subprocess.TimeoutExpired("c", 0.2)
            return self.returncode

    monkeypatch.setattr(shell_mod.subprocess, "Popen", lambda *a, **k: CancelProc())
    result = shell_mod._run_shell(
        ["true"],
        cwd=tmp_path,
        output_file=tmp_path / "o3.log",
        timeout_s=5,
        cancel=cancel,
        env={},
        kill_grace_s=0.5,
    )
    assert result.cancelled
    assert graces == [0.5]
