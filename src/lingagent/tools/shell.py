"""Cross-platform shell backends: forced Git Bash on Windows, /bin/bash on POSIX."""

from __future__ import annotations

import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

from lingagent.core.protocols import ShellBackend
from lingagent.core.types import LingAgentError, ShellRunResult, require_finite_float

_POLL_INTERVAL_S = 0.2
_PREVIEW_EDGE_BYTES = 2 * 1024 * 1024
# Graceful-termination window (POSIX): SIGTERM first so cleanup traps can run,
# then an unconditional SIGKILL sweep. Overridable per backend for fast tests.
_KILL_GRACE_S = 2.0
# Runaway-output guard: a command like `yes` could fill the disk long before its
# timeout; the polling loop kills the tree once the output file passes this cap.
_MAX_OUTPUT_BYTES = 100 * 1024 * 1024

# Headless guardrails: git/credential managers may bypass stdin=DEVNULL and open
# /dev/tty or pop a desktop auth dialog, ssh may invoke an askpass helper, and
# pagers wait for keypresses. Forcing these turns a 120s hang into an immediate,
# self-healable error.
_HEADLESS_ENV = {
    "GIT_TERMINAL_PROMPT": "0",
    "GCM_INTERACTIVE": "never",
    "SSH_ASKPASS_REQUIRE": "never",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "NO_COLOR": "1",
    "TERM": "dumb",
}

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]"  # CSI; ECMA-48 parameter bytes 0x30-0x3F incl. ':'
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC, terminated by BEL or ST
    r"|\x1b[()][A-Z0-9]"  # charset switching, e.g. ESC ( B
    r"|\x1b[@-Z\\^_]"  # other Fe escapes; explicitly excludes [ (CSI) and ] (OSC)
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ShellBackendError(LingAgentError):
    """Raised when no usable shell can be located (fail fast at assembly time)."""


def _is_wsl_bash(path: Path) -> bool:
    return "system32" in (part.lower() for part in path.resolve().parts)


def _find_git_bash() -> Path:
    """Locate real Git Bash: LINGAGENT_BASH -> git --exec-path -> common defaults."""
    override = os.environ.get("LINGAGENT_BASH")
    if override:
        candidate = Path(override)
        if candidate.is_file() and not _is_wsl_bash(candidate):
            return candidate
        raise ShellBackendError(
            f"LINGAGENT_BASH points to an unusable bash: {override}. "
            "It must be Git Bash (not WSL's System32\\bash.exe)."
        )
    try:
        proc = subprocess.run(
            ["git", "--exec-path"], capture_output=True, text=True, timeout=10, check=False
        )
        if proc.returncode == 0 and proc.stdout.strip():
            core_dir = Path(proc.stdout.strip())
            for ancestor in (core_dir, *core_dir.parents):
                candidate = ancestor / "bin" / "bash.exe"
                if candidate.is_file() and not _is_wsl_bash(candidate):
                    return candidate
    except (OSError, subprocess.TimeoutExpired):
        pass
    roots = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
    ]
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        roots.append(Path(local_appdata) / "Programs")
    for root in roots:
        candidate = root / "Git" / "bin" / "bash.exe"
        if candidate.is_file() and not _is_wsl_bash(candidate):
            return candidate
    raise ShellBackendError(
        "Git Bash not found. Install Git for Windows (https://git-scm.com/download/win) "
        "or set LINGAGENT_BASH to the full path of bash.exe. "
        "WSL's System32\\bash.exe is not supported."
    )


def _build_env(
    redact_env_keys: set[str] | None, *, windows: bool, usr_bin: Path | None = None
) -> dict[str, str]:
    """Copy the environment, strip API keys, force headless settings, add MSYS on Windows."""
    env = os.environ.copy()
    redact_exact = redact_env_keys or set()
    # Windows uppercases all environment keys; match redactions case-insensitively there.
    redact_upper = {key.upper() for key in redact_exact} if windows else set()
    for key in list(env):
        upper = key.upper()
        if upper.endswith("_API_KEY") or upper == "API_KEY":
            del env[key]
        elif key in redact_exact or (windows and upper in redact_upper):
            del env[key]
    env.update(_HEADLESS_ENV)
    if windows:
        env["MSYS_NO_PATHCONV"] = "1"
        env["PYTHONUTF8"] = "1"
        env["LC_ALL"] = "C.UTF-8"
        if usr_bin is not None:
            env["PATH"] = env.get("PATH", "") + os.pathsep + str(usr_bin)
    return env


def _kill_tree(proc: subprocess.Popen[bytes], *, grace_s: float = 0.0) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                check=False,
                timeout=5,
            )
        except (subprocess.TimeoutExpired, OSError):
            proc.kill()
    else:
        if grace_s > 0:
            # Graceful phase for timeout/cancel: SIGTERM lets cleanup traps run.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                pass
        # Unconditional SIGKILL sweep: reaps members that ignored SIGTERM even
        # if the group leader already exited (kill(2): the group outlives its
        # leader while members remain). An empty group raises ESRCH, ignored.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass


def _wait_reaped(proc: subprocess.Popen[bytes]) -> None:
    """Wait for a killed process with a hard cap; escalate to kill() if it hangs."""
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _clean_preview(text: str) -> str:
    """Strip ANSI escapes, fold \\r progress overwrites, drop stray control chars.

    Only the model-facing preview is cleaned; the on-disk log stays byte-exact.
    """
    text = _ANSI_ESCAPE_RE.sub("", text)
    if "\r" in text:
        lines = []
        for line in text.split("\n"):
            if "\r" in line:
                # Progress bars rewrite one line via \r; keep the final state only.
                segments = [seg for seg in line.split("\r") if seg]
                line = segments[-1] if segments else ""
            lines.append(line)
        text = "\n".join(lines)
    return _CONTROL_CHARS_RE.sub("", text)


def _read_preview(output_file: Path, total_bytes: int) -> str:
    """Read at most 2 MB from each edge of the output file; never load it all."""
    with output_file.open("rb") as fh:
        if total_bytes <= 2 * _PREVIEW_EDGE_BYTES:
            data = fh.read()
        else:
            head = fh.read(_PREVIEW_EDGE_BYTES)
            fh.seek(-_PREVIEW_EDGE_BYTES, os.SEEK_END)
            tail = fh.read()
            data = head + b"\n[... middle bytes omitted ...]\n" + tail
    return _clean_preview(data.decode("utf-8", errors="replace"))


def _run_shell(
    argv: list[str],
    *,
    cwd: Path,
    output_file: Path,
    timeout_s: int,
    cancel: threading.Event | None,
    env: dict[str, str],
    kill_grace_s: float = 0.0,
) -> ShellRunResult:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if cancel is not None and cancel.is_set():
        output_file.touch()
        return ShellRunResult(
            exit_code=None, output_file=output_file, output_preview="", cancelled=True
        )
    start = time.monotonic()
    timed_out = False
    cancelled = False
    output_limit_exceeded = False
    with output_file.open("wb") as out:
        if os.name == "nt":
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=env,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=env,
                start_new_session=True,
            )
        deadline = start + timeout_s
        try:
            while True:
                try:
                    proc.wait(timeout=_POLL_INTERVAL_S)
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel.is_set():
                        cancelled = True
                    elif os.fstat(out.fileno()).st_size > _MAX_OUTPUT_BYTES:
                        # fstat on the open handle: live size on NTFS, no path
                        # lookup per tick, and immune to the file being moved.
                        output_limit_exceeded = True
                    elif time.monotonic() >= deadline:
                        timed_out = True
                    else:
                        continue
                    # Runaway output would keep filling the disk during a grace
                    # period, so it gets an immediate kill; only timeout/cancel
                    # are graceful.
                    grace = 0.0 if output_limit_exceeded else kill_grace_s
                    _kill_tree(proc, grace_s=grace)
                    _wait_reaped(proc)
                    break
        except BaseException:
            # KeyboardInterrupt during polling must not leak the child process
            # tree; an interrupted cleanup takes no grace period, kill directly.
            _kill_tree(proc)
            _wait_reaped(proc)
            raise
    total_bytes = output_file.stat().st_size
    return ShellRunResult(
        exit_code=proc.returncode,
        output_file=output_file,
        output_preview=_read_preview(output_file, total_bytes),
        timed_out=timed_out,
        cancelled=cancelled,
        output_limit_exceeded=output_limit_exceeded,
        elapsed_s=time.monotonic() - start,
        total_bytes=total_bytes,
    )


class GitBashShellBackend:
    """Windows backend: real Git Bash via `bash -c`, whole-process-tree cleanup."""

    os_name = "windows"

    def __init__(self, bash_path: Path | None = None) -> None:
        if bash_path is not None:
            if not bash_path.is_file() or _is_wsl_bash(bash_path):
                raise ShellBackendError(f"bash_path is not a usable Git Bash: {bash_path}")
            self._bash = bash_path
        else:
            self._bash = _find_git_bash()
        parent = self._bash.parent
        # bash.exe may live in <root>/bin or <root>/usr/bin; derive usr/bin accordingly.
        if parent.name.lower() == "bin" and parent.parent.name.lower() == "usr":
            self._usr_bin = parent
        else:
            self._usr_bin = parent.parent / "usr" / "bin"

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
        env = _build_env(redact_env_keys, windows=True, usr_bin=self._usr_bin)
        # bash -c, not -lc: avoid /etc/profile cd-ing to $HOME and 300-800ms startup cost.
        return _run_shell(
            [str(self._bash), "-c", command],
            cwd=cwd,
            output_file=output_file,
            timeout_s=timeout_s,
            cancel=cancel,
            env=env,
        )


class PosixShellBackend:
    """Linux/macOS backend: bash -lc with session-group cleanup; fail fast if absent."""

    os_name = "posix"

    def __init__(self, bash_path: Path | None = None, *, grace_s: float = _KILL_GRACE_S) -> None:
        self._bash = bash_path if bash_path is not None else Path("/bin/bash")
        if not self._bash.is_file() or not os.access(self._bash, os.X_OK):
            raise ShellBackendError(
                f"bash not found or not executable: {self._bash}. "
                "Install bash (e.g. apk add bash on Alpine) or pass bash_path explicitly."
            )
        grace = require_finite_float(grace_s, "grace_s")
        if grace < 0:
            raise ValueError(f"grace_s must be >= 0, got {grace_s!r}")
        self._grace_s = grace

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
        env = _build_env(redact_env_keys, windows=False)
        return _run_shell(
            [str(self._bash), "-lc", command],
            cwd=cwd,
            output_file=output_file,
            timeout_s=timeout_s,
            cancel=cancel,
            env=env,
            kill_grace_s=self._grace_s,
        )


def create_shell_backend() -> ShellBackend:
    """Pick the backend for the current OS; fail fast if no usable shell exists."""
    if os.name == "nt":
        return GitBashShellBackend()
    return PosixShellBackend()
