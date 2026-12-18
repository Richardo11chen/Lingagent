"""Single-key approval prompt for the CLI permission gating (issue #60).

Reads one keypress at approval time: Enter approves, Esc denies, 'a' allows
the tool for the rest of the session, Ctrl+C cancels the run. Windows uses
msvcrt.getwch(), POSIX uses termios cbreak mode (both stdlib, no new deps);
the terminal state is always restored in finally. The key mapping is a pure
function and the reader is injectable so tests never fake sys.platform.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import sys
from typing import Any, TextIO

from lingagent.core.types import CancelledError
from lingagent.tools.approval import Approval, ConfirmFn

KeyReader = Callable[[], str]

_APPROVAL_SUMMARY_LIMIT = 120


def read_key_windows() -> str:
    """Read one logical keypress via msvcrt (Windows only).

    ENABLE_PROCESSED_INPUT is temporarily cleared so Ctrl+C arrives as a \\x03
    byte instead of a console control event (the run-level SIGINT handler
    would swallow the event and leave getwch blocked). Two-byte special-key
    prefixes (\\x00 / \\xe0) swallow their scan code and map to the ignored
    empty string. The console mode is restored in finally.
    """
    if sys.platform != "win32":
        raise RuntimeError("read_key_windows is only available on Windows")
    import ctypes
    import msvcrt

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)  # STD_INPUT_HANDLE
    mode = ctypes.c_uint32()
    has_mode = bool(kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    if has_mode:
        kernel32.SetConsoleMode(handle, mode.value & ~0x0001)  # ~ENABLE_PROCESSED_INPUT
    try:
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            msvcrt.getwch()  # consume the special-key scan code
            return ""
        return ch
    finally:
        if has_mode:
            kernel32.SetConsoleMode(handle, mode.value)


def read_key_posix() -> str:
    """Read one logical keypress in cbreak mode (POSIX only).

    A bare Esc maps to deny; when escape-sequence bytes are pending right
    after \\x1b (arrow keys etc.) they are drained and the key is ignored so
    sequences are never misread as Esc. The terminal state is restored in
    finally.
    """
    if sys.platform == "win32":
        raise RuntimeError("read_key_posix is not available on Windows")
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b" and select.select([sys.stdin], [], [], 0.05)[0]:
            while select.select([sys.stdin], [], [], 0.0)[0]:
                sys.stdin.read(1)
            return ""
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def default_key_reader() -> str:
    """Platform-dispatched single-key reader (msvcrt on Windows, termios on POSIX)."""
    if sys.platform == "win32":
        return read_key_windows()
    return read_key_posix()


def _key_to_approval(ch: str) -> Approval | None:
    """Map one keypress to an approval; None means 'ignored, keep reading'.

    Ctrl+C (\\x03) raises CancelledError so the whole run cancels instead of
    being swallowed into a deny decision.
    """
    if ch in ("\r", "\n"):
        return "approve"
    if ch == "\x1b":
        return "deny"
    if ch in ("a", "A"):
        return "always"
    if ch == "\x03":
        raise CancelledError("Cancelled at the approval prompt")
    return None


def _summarize_args(name: str, args: dict[str, Any]) -> str:
    """One-line approval summary: bash command, write/edit path, else JSON."""
    raw: object = None
    if name == "bash":
        raw = args.get("command")
    elif name in ("write_file", "edit_file"):
        raw = args.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raw = json.dumps(args, ensure_ascii=False)
    compact = " ".join(raw.split())
    if len(compact) > _APPROVAL_SUMMARY_LIMIT:
        compact = compact[: _APPROVAL_SUMMARY_LIMIT - 3] + "..."
    return compact


def make_confirm_fn(*, err: TextIO, key_reader: KeyReader | None = None) -> ConfirmFn:
    """Build the confirm callback injected into ApprovalHook.

    The prompt renders to stderr (never polluting the streaming stdout) and
    the decision is echoed after the keypress. Unknown keys are ignored and
    reading continues; CancelledError from Ctrl+C propagates to cancel the run.
    """
    reader = default_key_reader if key_reader is None else key_reader

    def confirm(name: str, args: dict[str, Any]) -> Approval:
        summary = _summarize_args(name, args)
        err.write(f"[approval] {name}: {summary} (Enter=approve Esc=deny a=always) ")
        err.flush()
        while True:
            answer = _key_to_approval(reader())
            if answer is not None:
                err.write(f"{answer}\n")
                err.flush()
                return answer

    return confirm
