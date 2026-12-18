"""CLI composition root: argument parsing, streaming event rendering, and REPL."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
import importlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Literal, TextIO

from lingagent.cli.approval import KeyReader, make_confirm_fn
from lingagent.context import (
    clone_session,
    find_safe_turn_boundaries,
    fork_session,
    read_transcript_items,
)
from lingagent.core.agent import AgentLoop
from lingagent.core.protocols import ShellBackend
from lingagent.core.types import (
    MIN_TOOL_OUTPUT_MAX_CHARS,
    AgentEvent,
    AgentRunResult,
    LingAgentError,
    ProviderError,
    Usage,
    require_finite_float,
    require_int,
)
from lingagent.providers import ProviderRegistry, default_provider_registry
from lingagent.runtime import (
    AgentRuntime,
    ConfigError,
    RuntimeConfig,
    create_runtime,
    resolve_runtime_config,
    resolve_session_target,
    summarize_fork_boundary,
)
from lingagent.tools import ApprovalHook, create_shell_backend

__all__ = ["CLIConfig", "ConfigError", "load_config", "main"]

_IDLE_EXIT_CONFIRM_WINDOW_S = 2.0
# One-line tool_start detail limits: bash commands get more room (the command
# is the primary information); other tools mirror the TUI's 60-char summary.
_TOOL_CMD_SUMMARY_LIMIT = 120
_TOOL_ARGS_SUMMARY_LIMIT = 60
_EFFORT_LEVELS: tuple[str, ...] = ("off", "low", "medium", "high")
_MODE_LEVELS: tuple[str, ...] = ("request-review", "auto", "turbo")


def _current_effort(runtime: AgentRuntime | None, config: CLIConfig) -> str:
    """Live thinking effort from the shared provider, falling back to config.

    The fallback covers runtimes assembled without a provider (e.g. tests);
    a live runtime is the single source of truth after /effort switches.
    """
    if runtime is not None:
        try:
            return runtime.thinking_effort
        except RuntimeError:
            pass
    return config.thinking_effort


def _current_mode(approval_hook: ApprovalHook | None, config: CLIConfig) -> str:
    """Live permission mode from the CLI-owned hook, falling back to config.

    The fallback covers direct slash-command calls without a hook (e.g. tests);
    the hook is the single source of truth after /mode switches.
    """
    if approval_hook is not None:
        return approval_hook.mode
    return config.permission_mode


def _eof_key_hint() -> str:
    """Platform-appropriate EOF key hint for the built-in input() REPL.

    Windows native consoles (cmd / PowerShell / Windows Terminal) signal EOF
    with Ctrl+Z followed by Enter; Ctrl+D does not produce EOF there. POSIX
    terminals and Git Bash/mintty use Ctrl+D. Read sys.platform at call time
    so tests can monkeypatch it.
    """
    return "Ctrl+Z then Enter" if sys.platform == "win32" else "Ctrl+D"


@dataclass(frozen=True)
class CLIConfig(RuntimeConfig):
    """Runtime configuration extended with CLI-only execution flags."""

    prompt: str | None = None
    show_thinking: bool = False
    cli_mode: bool = False
    tui_mode: bool = False


def _require_cli_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"CLI: '{name}' must be a non-empty string")
    stripped = value.strip()
    if not stripped:
        raise ConfigError(f"CLI: '{name}' must be a non-empty string")
    return stripped


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lingagent",
        description="Minimal, cross-platform Python Agent Harness CLI.",
    )
    parser.add_argument("-p", "--prompt", default=None, help="Run a single prompt and exit.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--cli",
        action="store_true",
        help="Use the plain-text terminal REPL (the default; kept for compatibility).",
    )
    mode_group.add_argument(
        "--tui",
        action="store_true",
        help="Launch the experimental Textual TUI (source checkout only, not in the wheel).",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Execution profile: assisted or freehand (default: assisted).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider name (e.g. openai, openai-compatible, anthropic).",
    )
    parser.add_argument("--model", default=None, help="Model identifier.")
    parser.add_argument("--base-url", default=None, help="Provider API base URL.")
    parser.add_argument(
        "--api-key-env",
        default=None,
        help=(
            "Environment variable holding the API key "
            "(default: provider-specific, e.g. OPENAI_API_KEY / ANTHROPIC_API_KEY)."
        ),
    )
    parser.add_argument("--vendor", default=None, help="Vendor tag for raw_extra isolation.")
    parser.add_argument(
        "--effort",
        dest="thinking_effort",
        default=None,
        help="Thinking effort level: off, low, medium, high (default: off).",
    )
    parser.add_argument(
        "--mode",
        dest="permission_mode",
        default=None,
        help="Permission mode: request-review, auto, turbo (default: auto).",
    )
    parser.add_argument(
        "--timeout", dest="timeout_s", type=float, default=None, help="HTTP timeout in seconds."
    )
    parser.add_argument("--max-turns", type=int, default=None, help="Max turns per run.")
    parser.add_argument(
        "--context-window", type=int, default=None, help="Model context window in tokens."
    )
    parser.add_argument(
        "--context-strategy",
        default=None,
        help="Context compaction strategy name (overrides profile default).",
    )
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable SSE response streaming (default: enabled).",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        default=False,
        help="Stream model thinking output live to stderr instead of a turn indicator.",
    )
    parser.add_argument(
        "--tool-output-max-chars",
        type=int,
        default=None,
        help=f"Max tool output chars before spilling (>= {MIN_TOOL_OUTPUT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--bash-max-timeout",
        dest="bash_max_timeout_s",
        type=int,
        default=None,
        help="Max timeout in seconds allowed for bash commands.",
    )
    parser.add_argument(
        "--allow-outside-workdir",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow reading and writing files outside workdir.",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="Workspace directory (default: current working directory).",
    )
    parser.add_argument(
        "--session-dir",
        default=None,
        help="Runtime session directory (must not overlap workdir).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume an existing session directory containing transcript.json "
            "(mutually exclusive with --session-dir)."
        ),
    )
    parser.add_argument(
        "--trace-dir",
        default=None,
        help=(
            "Physically isolated trace directory (default: ~/.lingagent/traces/<session_id>, "
            "or <session_id>-resume-<stamp> on --resume; reusing a trace dir appends CallTrace "
            "logs and writes this run's run_summary.json)."
        ),
    )
    return parser


def _extract_cli_overrides(ns: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for key in (
        "profile",
        "provider",
        "model",
        "base_url",
        "api_key_env",
        "vendor",
        "context_strategy",
    ):
        val = getattr(ns, key)
        if val is not None:
            overrides[key] = _require_cli_nonempty_str(val, f"--{key.replace('_', '-')}")
    if ns.thinking_effort is not None:
        overrides["thinking_effort"] = _require_cli_nonempty_str(ns.thinking_effort, "--effort")
    if ns.permission_mode is not None:
        overrides["permission_mode"] = _require_cli_nonempty_str(ns.permission_mode, "--mode")

    try:
        if ns.timeout_s is not None:
            timeout_s = require_finite_float(ns.timeout_s, "--timeout")
            if timeout_s <= 0:
                raise ValueError(f"--timeout must be > 0, got {ns.timeout_s!r}")
            overrides["timeout_s"] = timeout_s
        if ns.max_turns is not None:
            overrides["max_turns"] = require_int(ns.max_turns, "--max-turns", min_value=1)
        if ns.context_window is not None:
            overrides["context_window"] = require_int(
                ns.context_window, "--context-window", min_value=1
            )
        if ns.tool_output_max_chars is not None:
            overrides["tool_output_max_chars"] = require_int(
                ns.tool_output_max_chars,
                "--tool-output-max-chars",
                min_value=MIN_TOOL_OUTPUT_MAX_CHARS,
            )
        if ns.bash_max_timeout_s is not None:
            overrides["bash_max_timeout_s"] = require_int(
                ns.bash_max_timeout_s, "--bash-max-timeout", min_value=1
            )
    except ValueError as exc:
        raise ConfigError(f"CLI: {exc}") from exc

    if ns.allow_outside_workdir is not None:
        overrides["allow_outside_workdir"] = ns.allow_outside_workdir
    if ns.stream is not None:
        overrides["stream"] = ns.stream
    return overrides


def load_config(
    argv: Sequence[str] | None,
    *,
    env: Mapping[str, str],
    home: Path,
    cwd: Path,
) -> CLIConfig:
    """Parse CLI args and merge defaults < user TOML < project TOML < env < CLI."""
    parser = _build_arg_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)

    prompt: str | None = (
        _require_cli_nonempty_str(ns.prompt, "--prompt") if ns.prompt is not None else None
    )
    overrides = _extract_cli_overrides(ns)
    rt_cfg = resolve_runtime_config(
        workdir=ns.workdir,
        env=env,
        home=home,
        cwd=cwd,
        overrides=overrides,
        session_dir=ns.session_dir,
        resume=ns.resume,
        trace_dir=ns.trace_dir,
    )
    # Forward every RuntimeConfig field so newly added fields (e.g.
    # redact_env_keys) can never be silently reset to their defaults here.
    return CLIConfig(
        **{f.name: getattr(rt_cfg, f.name) for f in fields(RuntimeConfig)},
        prompt=prompt,
        show_thinking=bool(ns.show_thinking),
        cli_mode=bool(ns.cli),
        tui_mode=bool(ns.tui),
    )


def _format_usage_line(usage: Usage) -> str:
    return (
        f"tokens(prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, "
        f"cached={usage.cached_tokens}, total={usage.total_tokens})"
    )


def _truncate_one_line(text: str, limit: int) -> str:
    """Flatten whitespace to a single line and truncate with an ellipsis."""
    compact = " ".join(text.split())
    if len(compact) > limit:
        return compact[: limit - 3] + "..."
    return compact


def _tool_start_detail(name: str, args: object) -> str | None:
    """Build the one-line args detail for a tool_start status line.

    Returns None whenever the detail cannot be trusted (missing/invalid JSON,
    non-object payload, bash without a usable command), so the renderer falls
    back to the legacy bare-name format instead of raising mid-stream.
    """
    if isinstance(args, dict):
        args_text = json.dumps(args, ensure_ascii=False)
    elif isinstance(args, str):
        args_text = args
    else:
        return None
    if not args_text.strip():
        return None
    try:
        parsed = json.loads(args_text)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    if name == "bash":
        command = parsed.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        return _truncate_one_line(command, _TOOL_CMD_SUMMARY_LIMIT)
    return _truncate_one_line(args_text, _TOOL_ARGS_SUMMARY_LIMIT)


class _EventRenderer:
    """Render live streaming deltas to stdout and lifecycle status concisely to stderr."""

    def __init__(self, out: TextIO, err: TextIO, *, show_thinking: bool = False) -> None:
        self._out = out
        self._err = err
        self._show_thinking = show_thinking
        self.streamed_text_this_turn = False
        self.stdout_needs_newline = False
        self.shown_thinking_notice_this_turn = False
        self.stderr_thinking_needs_newline = False

    def _flush_stdout_newline(self) -> None:
        if self.stdout_needs_newline:
            self._out.write("\n")
            self._out.flush()
            self.stdout_needs_newline = False

    def _flush_thinking_newline(self) -> None:
        if self.stderr_thinking_needs_newline:
            self._err.write("\n")
            self._err.flush()
            self.stderr_thinking_needs_newline = False

    def _reset_turn_state(self) -> None:
        self.streamed_text_this_turn = False
        self.stdout_needs_newline = False
        self.shown_thinking_notice_this_turn = False
        self.stderr_thinking_needs_newline = False

    def __call__(self, event: AgentEvent) -> None:
        if event.type == "run_start":
            self._reset_turn_state()
        elif event.type == "turn_start":
            self._flush_thinking_newline()
            self._flush_stdout_newline()
            self._reset_turn_state()
        elif event.type == "llm_delta":
            kind = event.data.get("kind")
            text = event.data.get("text", "")
            if kind == "thinking" and isinstance(text, str) and text:
                self._flush_stdout_newline()
                if self._show_thinking:
                    self._err.write(text)
                    self._err.flush()
                    self.stderr_thinking_needs_newline = not text.endswith("\n")
                elif not self.shown_thinking_notice_this_turn:
                    self._err.write("[thinking...]\n")
                    self._err.flush()
                    self.shown_thinking_notice_this_turn = True
            elif kind == "text" and isinstance(text, str) and text:
                self._flush_thinking_newline()
                self._out.write(text)
                self._out.flush()
                self.streamed_text_this_turn = True
                self.stdout_needs_newline = not text.endswith("\n")
        elif event.type == "tool_start":
            self._flush_thinking_newline()
            self._flush_stdout_newline()
            name = event.data.get("name", "?")
            detail = _tool_start_detail(
                name if isinstance(name, str) else "?", event.data.get("args")
            )
            if detail is not None:
                suffix = "" if detail.endswith("...") else " ..."
                self._err.write(f"[tool] {name}: {detail}{suffix}\n")
            else:
                self._err.write(f"[tool] {name} ...\n")
            self._err.flush()
        elif event.type == "tool_end":
            name = event.data.get("name", "?")
            if event.data.get("cancelled"):
                self._err.write(f"[tool] {name} cancelled\n")
            else:
                status = "error" if event.data.get("is_error") else "ok"
                self._err.write(f"[tool] {name} -> {status}\n")
            self._err.flush()
        elif event.type == "retry":
            self._flush_thinking_newline()
            self._flush_stdout_newline()
            attempt = event.data.get("attempt", "?")
            max_retries = event.data.get("max_retries", "?")
            delay_s = event.data.get("delay_s", 0.0)
            error = event.data.get("error", "")
            self._err.write(f"[retry {attempt}/{max_retries}] waiting {delay_s:.1f}s ({error})\n")
            self._err.flush()
        elif event.type == "context_compacted":
            self._flush_thinking_newline()
            self._flush_stdout_newline()
            kind = event.data.get("kind", "compaction")
            before = event.data.get("before_tokens", 0)
            after = event.data.get("after_tokens", 0)
            self._err.write(f"[compact] {kind}: {before} -> {after} tokens\n")
            self._err.flush()
        elif event.type == "error":
            self._flush_thinking_newline()
            self._flush_stdout_newline()
            err_type = event.data.get("error_type", "Error")
            msg = event.data.get("error", "")
            self._err.write(f"[error] {err_type}: {msg}\n")
            self._err.flush()
        elif event.type == "run_end":
            self._flush_thinking_newline()
            self._flush_stdout_newline()


def _run_cancellable_with_sigint(
    run_fn: Callable[[threading.Event], AgentRunResult],
    err: TextIO,
) -> AgentRunResult:
    """Run an interruptible operation turning SIGINT on the main thread into cancel.set()."""
    cancel = threading.Event()
    is_main = threading.current_thread() is threading.main_thread()
    installed = False
    prev_handler: Any = None
    notified = False

    def handle_sigint(_signum: int, _frame: Any) -> None:
        nonlocal notified
        cancel.set()
        if not notified:
            notified = True
            try:
                err.write("\n[cancelling current run...]\n")
                err.flush()
            except (RuntimeError, OSError):
                pass

    if is_main:
        prev_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, handle_sigint)
        installed = True

    try:
        return run_fn(cancel)
    finally:
        if installed and prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)


def _run_with_sigint_cancel(agent: AgentLoop, prompt: str, err: TextIO) -> AgentRunResult:
    """Run AgentLoop turning SIGINT on the main thread into CancelToken.set()."""
    return _run_cancellable_with_sigint(lambda cancel: agent.run(prompt, cancel=cancel), err)


def _exit_code_for_run(result: AgentRunResult) -> int:
    if result.status == "completed":
        return 0
    if result.status == "cancelled":
        return 130
    return 1


def _print_run_result(
    result: AgentRunResult,
    out: TextIO,
    err: TextIO,
    *,
    renderer: _EventRenderer | None = None,
) -> None:
    already_streamed = renderer is not None and renderer.streamed_text_this_turn
    if not already_streamed and result.final_text:
        out.write(result.final_text)
        if not result.final_text.endswith("\n"):
            out.write("\n")
        out.flush()
    elif already_streamed and renderer is not None and renderer.stdout_needs_newline:
        out.write("\n")
        out.flush()
        renderer.stdout_needs_newline = False
    if result.status == "cancelled":
        err.write("[cancelled]\n")
        err.flush()
    elif result.status == "max_turns":
        err.write(f"[stopped: reached max_turns ({result.turns})]\n")
        err.flush()


def _run_btw_repl(
    *,
    runtime: AgentRuntime,
    config: CLIConfig,
    initial_question: str,
    out: TextIO,
    err: TextIO,
    input_fn: Callable[[str], str],
) -> None:
    """Run an interactive read-only multi-turn /btw side session and return to main REPL."""
    btw_renderer = _EventRenderer(out, err, show_thinking=config.show_thinking)
    try:
        btw_cm = runtime.open_btw(on_event=btw_renderer)
    except (LingAgentError, ValueError, OSError) as exc:
        err.write(f"[btw error] {type(exc).__name__}: {exc}\n")
        err.flush()
        return

    with btw_cm as btw:
        err.write(
            "[btw] Read-only side session (main context untouched). "
            f"Type /back or press {_eof_key_hint()} to return.\n"
        )
        err.flush()

        def _ask_one(question: str) -> None:
            result = _run_cancellable_with_sigint(
                lambda cancel: btw.ask(question, cancel=cancel),
                err,
            )
            _print_run_result(result, out, err, renderer=btw_renderer)

        if initial_question:
            _ask_one(initial_question)

        while True:
            try:
                raw = input_fn("btw> ")
            except EOFError:
                out.write("\n")
                out.flush()
                break
            except KeyboardInterrupt:
                err.write(f"\nType /back or press {_eof_key_hint()} to return to main session.\n")
                err.flush()
                continue

            line = raw.strip()
            if not line:
                continue
            if line.startswith("/"):
                cmd = line.split(None, 1)[0].lower()
                if cmd in ("/back", "/done", "/exit", "/quit"):
                    break
                if cmd == "/help":
                    out.write(
                        "Btw commands:\n"
                        "  /status                    "
                        "Show side-session usage and snapshot size\n"
                        "  /back                      "
                        f"Return to main session (also /done, /exit, or {_eof_key_hint()})\n"
                        "  /help                      Show this help\n"
                    )
                    out.flush()
                    continue
                if cmd == "/status":
                    out.write(
                        f"btw questions={btw.question_count} | "
                        f"snapshot_messages={btw.snapshot_length} | "
                        f"{_format_usage_line(btw.total_usage)}\n"
                    )
                    out.flush()
                    continue
                err.write(f"Unknown btw command: {cmd}. Type /help or /back.\n")
                err.flush()
                continue

            _ask_one(line)

        err.write(
            f"[btw closed] questions={btw.question_count} | {_format_usage_line(btw.total_usage)}\n"
        )
        err.flush()


def _handle_slash_command(
    line: str,
    *,
    agent: AgentLoop,
    config: CLIConfig,
    out: TextIO,
    err: TextIO,
    session_dir: Path | None = None,
    trace_dir: Path | None = None,
    home: Path | None = None,
    runtime: AgentRuntime | None = None,
    input_fn: Callable[[str], str] = input,
    approval_hook: ApprovalHook | None = None,
) -> bool | None:
    """Handle a REPL slash command; return int-like quit bool (True=exit) or None if not a cmd."""
    if not line.startswith("/"):
        return None
    parts = line.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return True
    if cmd == "/help":
        out.write(
            "Commands:\n"
            "  /btw [question]            Open read-only multi-turn side session\n"
            "  /rewind [id|list] [--chat|--code]  Rewind chat/code (no id = latest; list = all)\n"
            "  /compact [focus]           Compact conversation context\n"
            "  /clone [target_dir]        Clone current session into a new session dir\n"
            "  /fork [idx] [target_dir]   List safe fork points or fork at cut_index\n"
            "  /status                    Show session status and cumulative usage\n"
            "  /effort [level]            Show or set thinking effort (off|low|medium|high)\n"
            "  /mode [mode]               Show or set permission mode "
            "(request-review|auto|turbo)\n"
            "  /help                      Show this help\n"
            f"  /exit                      Exit lingagent (or {_eof_key_hint()}, "
            "or Ctrl+C twice within 2s)\n"
        )
        out.flush()
        return False
    if cmd == "/status":
        win = f"/{config.context_window}" if config.context_window is not None else ""
        head = f"profile={config.profile} | provider={config.provider} | model={config.model}"
        lines = [
            f"{head} | effort={_current_effort(runtime, config)} "
            f"| mode={_current_mode(approval_hook, config)}",
            f"workdir={config.workdir}",
        ]
        if session_dir is not None:
            lines.append(f"session_dir={session_dir.as_posix()}")
        if trace_dir is not None:
            lines.append(f"trace_dir={trace_dir.as_posix()}")
        lines.append(
            f"last_prompt_tokens={agent.last_prompt_tokens}{win} | "
            f"{_format_usage_line(agent.total_usage)}"
        )
        out.write("\n".join(lines) + "\n")
        out.flush()
        return False
    if cmd == "/effort":
        if not arg:
            out.write(
                f"effort={_current_effort(runtime, config)} "
                "(levels: off, low, medium, high; set with /effort <level>)\n"
            )
            out.flush()
            return False
        level = arg.lower()
        if level not in _EFFORT_LEVELS:
            err.write(f"[effort error] Unknown level '{arg}'. Use off, low, medium, or high.\n")
            err.flush()
            return False
        if runtime is None:
            err.write("[effort error] runtime is not available.\n")
            err.flush()
            return False
        try:
            runtime.set_thinking_effort(level)
        except (RuntimeError, ValueError) as exc:
            err.write(f"[effort error] {exc}\n")
            err.flush()
            return False
        out.write(f"Thinking effort set to: {level}\n")
        out.flush()
        return False
    if cmd == "/mode":
        if not arg:
            out.write(
                f"mode={_current_mode(approval_hook, config)} "
                "(modes: request-review, auto, turbo; set with /mode <mode>)\n"
            )
            out.flush()
            return False
        level = arg.lower()
        if level not in _MODE_LEVELS:
            err.write(f"[mode error] Unknown mode '{arg}'. Use request-review, auto, or turbo.\n")
            err.flush()
            return False
        if approval_hook is None:
            err.write("[mode error] approval hook is not available.\n")
            err.flush()
            return False
        try:
            approval_hook.set_mode(level)
        except ValueError as exc:
            err.write(f"[mode error] {exc}\n")
            err.flush()
            return False
        out.write(f"Permission mode set to: {level}\n")
        out.flush()
        return False
    if cmd == "/compact":
        focus = arg or None
        try:
            res = agent.compact(focus=focus)
        except ProviderError as exc:
            err.write(f"[compact error] {type(exc).__name__}: {exc}\n")
            err.flush()
            return False
        if res is None:
            out.write("Compaction not available or not needed in the current profile.\n")
        else:
            out.write(
                f"Compacted ({res.kind}): {res.before_tokens} -> {res.after_tokens} tokens.\n"
            )
        out.flush()
        return False
    if cmd == "/clone":
        if session_dir is None:
            err.write("[clone error] session_dir is not available.\n")
            err.flush()
            return False
        eff_home = Path.home() if home is None else home
        try:
            target_dir = resolve_session_target(
                arg,
                home=eff_home,
                workdir=config.workdir,
                trace_dir=trace_dir,
            )
            cloned = clone_session(session_dir, target_dir)
        except (LingAgentError, ValueError, OSError) as exc:
            err.write(f"[clone error] {type(exc).__name__}: {exc}\n")
            err.flush()
            return False
        out.write(
            f"Cloned session to: {cloned.as_posix()}\n"
            f"Resume with: lingagent --resume {cloned.as_posix()}\n"
        )
        out.flush()
        return False
    if cmd == "/fork":
        if session_dir is None:
            err.write("[fork error] session_dir is not available.\n")
            err.flush()
            return False
        eff_home = Path.home() if home is None else home
        if not arg:
            try:
                items = read_transcript_items(session_dir)
            except (LingAgentError, ValueError, OSError) as exc:
                err.write(f"[fork error] {type(exc).__name__}: {exc}\n")
                err.flush()
                return False
            if not items:
                out.write("No conversation history available to fork.\n")
                out.flush()
                return False
            boundaries = find_safe_turn_boundaries(items)
            out.write("Safe fork boundaries:\n")
            for idx in boundaries:
                out.write(f"  {idx}: {summarize_fork_boundary(items, idx)}\n")
            out.write("Usage: /fork <cut_index> [target_dir]\n")
            out.flush()
            return False

        fork_parts = arg.split(None, 1)
        idx_str = fork_parts[0]
        target_str = fork_parts[1].strip() if len(fork_parts) > 1 else ""
        try:
            cut_index = int(idx_str)
        except ValueError:
            err.write(f"[fork error] Invalid cut_index: {idx_str!r} (expected an integer).\n")
            err.flush()
            return False
        try:
            target_dir = resolve_session_target(
                target_str,
                home=eff_home,
                workdir=config.workdir,
                trace_dir=trace_dir,
            )
            forked = fork_session(session_dir, target_dir, cut_index=cut_index)
        except (LingAgentError, ValueError, OSError) as exc:
            err.write(f"[fork error] {type(exc).__name__}: {exc}\n")
            err.flush()
            return False
        out.write(
            f"Forked session at cut_index={cut_index} to: {forked.as_posix()}\n"
            f"Resume with: lingagent --resume {forked.as_posix()}\n"
        )
        out.flush()
        return False
    if cmd == "/btw":
        if runtime is None:
            err.write("[btw error] runtime is not available.\n")
            err.flush()
            return False
        _run_btw_repl(
            runtime=runtime,
            config=config,
            initial_question=arg,
            out=out,
            err=err,
            input_fn=input_fn,
        )
        return False
    if cmd == "/rewind":
        if runtime is None:
            err.write("[rewind error] runtime is not available.\n")
            err.flush()
            return False

        cp_id: str | None = None
        selected_mode: Literal["chat", "code"] | None = None
        for token in arg.split():
            if token == "--chat":
                if selected_mode is not None:
                    err.write("[rewind error] Specify at most one of --chat or --code.\n")
                    err.flush()
                    return False
                selected_mode = "chat"
            elif token == "--code":
                if selected_mode is not None:
                    err.write("[rewind error] Specify at most one of --chat or --code.\n")
                    err.flush()
                    return False
                selected_mode = "code"
            elif token.startswith("-"):
                err.write(f"[rewind error] Unknown flag: {token!r}. Use --chat or --code.\n")
                err.flush()
                return False
            elif cp_id is not None:
                err.write(
                    f"[rewind error] Unexpected extra argument {token!r}. "
                    "Usage: /rewind [id|list] [--chat|--code]\n"
                )
                err.flush()
                return False
            else:
                cp_id = token

        # `/rewind list` shows the checkpoint table (the old no-arg behavior).
        if cp_id == "list":
            if selected_mode is not None:
                err.write("[rewind error] 'list' does not accept --chat/--code.\n")
                err.flush()
                return False
            try:
                records = runtime.list_checkpoints()
            except (LingAgentError, ValueError, OSError) as exc:
                err.write(f"[rewind error] {type(exc).__name__}: {exc}\n")
                err.flush()
                return False
            if not records:
                out.write("No checkpoints recorded yet.\n")
                out.flush()
                return False
            out.write("Checkpoints:\n")
            for rec in records:
                scope = "code+chat" if rec.workspace_tree is not None else "chat-only"
                stamp = rec.created_at[11:19] if len(rec.created_at) >= 19 else rec.created_at
                out.write(
                    f"  {rec.id}  {stamp}  [{scope}]  msgs={rec.message_count}  {rec.label}\n"
                )
            out.write("Usage: /rewind [id|list] [--chat|--code]\n")
            out.flush()
            return False

        # No id defaults to the most recent usable checkpoint (issue #55). Legacy
        # pre-rewind records from old sessions are skipped for the default target.
        if cp_id is None:
            try:
                records = runtime.list_checkpoints()
            except (LingAgentError, ValueError, OSError) as exc:
                err.write(f"[rewind error] {type(exc).__name__}: {exc}\n")
                err.flush()
                return False
            usable = [rec for rec in records if not rec.is_pre_rewind]
            if not usable:
                out.write("No checkpoints recorded yet.\n")
                out.flush()
                return False
            cp_id = usable[-1].id

        eff_mode: Literal["both", "chat", "code"] = selected_mode or "both"
        try:
            rewind_res = runtime.rewind(cp_id, mode=eff_mode)
        except (LingAgentError, ValueError, OSError) as exc:
            err.write(f"[rewind error] {type(exc).__name__}: {exc}\n")
            err.flush()
            return False

        chat_word = "yes" if rewind_res.chat_reverted else "no"
        code_word = "yes" if rewind_res.code_reverted else "no"
        out.write(
            f"Rewound to {rewind_res.checkpoint.id} "
            f"(chat={chat_word}, code={code_word}; "
            f"restored={len(rewind_res.restored_paths)}, "
            f"deleted={len(rewind_res.deleted_paths)}).\n"
        )
        if rewind_res.note:
            out.write(f"Note: {rewind_res.note}\n")
        out.flush()
        return False

    err.write(f"Unknown command: {cmd}. Type /help for available commands.\n")
    err.flush()
    return False


def _run_repl(
    *,
    agent: AgentLoop,
    config: CLIConfig,
    session_dir: Path,
    trace_dir: Path,
    home: Path,
    out: TextIO,
    err: TextIO,
    renderer: _EventRenderer,
    input_fn: Callable[[str], str],
    clock: Callable[[], float],
    runtime: AgentRuntime | None = None,
    approval_hook: ApprovalHook | None = None,
) -> int:
    out.write(
        f"lingagent ({config.profile} | {config.provider}:{config.model} | "
        f"effort={_current_effort(runtime, config)} | "
        f"mode={_current_mode(approval_hook, config)}) in {config.workdir}\n"
        f"Type /help for commands, {_eof_key_hint()} to exit.\n"
    )
    out.flush()
    last_interrupt_at: float | None = None

    while True:
        try:
            raw = input_fn("lingagent> ")
        except EOFError:
            out.write("\n")
            out.flush()
            return 0
        except KeyboardInterrupt:
            now = clock()
            if (
                last_interrupt_at is not None
                and (now - last_interrupt_at) <= _IDLE_EXIT_CONFIRM_WINDOW_S
            ):
                out.write("\n")
                out.flush()
                return 0
            last_interrupt_at = now
            err.write(f"\nPress Ctrl+C again within 2s (or {_eof_key_hint()}) to exit.\n")
            err.flush()
            continue

        last_interrupt_at = None
        line = raw.strip()
        if not line:
            continue

        cmd_action = _handle_slash_command(
            line,
            agent=agent,
            config=config,
            out=out,
            err=err,
            session_dir=session_dir,
            trace_dir=trace_dir,
            home=home,
            runtime=runtime,
            input_fn=input_fn,
            approval_hook=approval_hook,
        )
        if cmd_action is True:
            return 0
        if cmd_action is False:
            continue

        if runtime is not None:
            try:
                runtime.create_checkpoint(label=line)
            except (LingAgentError, ValueError, OSError) as exc:
                err.write(f"[checkpoint warning] Skipped auto-checkpoint: {exc}\n")
                err.flush()

        result = _run_with_sigint_cancel(agent, line, err)
        _print_run_result(result, out, err, renderer=renderer)


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
    input_fn: Callable[[str], str] = input,
    clock: Callable[[], float] = time.monotonic,
    provider_registry: ProviderRegistry | None = None,
    shell_backend_factory: Callable[[], ShellBackend] | None = None,
    is_tty: Callable[[], bool] | None = None,
    tui_runner: Callable[..., int] | None = None,
    key_reader: KeyReader | None = None,
) -> int:
    """CLI entrypoint: route to single-shot (-p), plain REPL (default), or the TUI (--tui)."""
    eff_env: Mapping[str, str] = os.environ if env is None else env
    eff_home = Path.home() if home is None else home
    eff_out = sys.stdout if out is None else out
    eff_err = sys.stderr if err is None else err
    eff_registry = default_provider_registry() if provider_registry is None else provider_registry
    eff_shell_factory = (
        create_shell_backend if shell_backend_factory is None else shell_backend_factory
    )

    try:
        config = load_config(argv, env=eff_env, home=eff_home, cwd=Path.cwd())
        eff_is_tty = (
            (lambda: sys.stdin.isatty() and sys.stdout.isatty()) if is_tty is None else is_tty
        )
        if config.prompt is None and config.tui_mode:
            # TUI branch (opt-in via --tui): both guards must run before
            # create_runtime so pipes/CI or a CLI-only installation never
            # leave empty session/trace dirs behind.
            try:
                importlib.import_module("textual")
            except ImportError:
                eff_err.write(
                    "Error: TUI requires optional dependencies. Install with: "
                    'pip install "lingagent[tui]" (or pass --cli for plain terminal mode).\n'
                )
                eff_err.flush()
                return 2
            if not eff_is_tty():
                eff_err.write(
                    "Error: TUI requires an interactive terminal (TTY). "
                    "Run without --tui for the plain REPL or -p/--prompt for single-shot mode.\n"
                )
                eff_err.flush()
                return 2
            if tui_runner is None:
                from lingagent.tui import run_tui as eff_tui_runner
            else:
                eff_tui_runner = tui_runner
            return eff_tui_runner(
                config,
                show_thinking=config.show_thinking,
                env=eff_env,
                home=eff_home,
                provider_registry=eff_registry,
                shell_backend_factory=eff_shell_factory,
            )
        renderer = _EventRenderer(eff_out, eff_err, show_thinking=config.show_thinking)

        def _on_trace_warning(message: str) -> None:
            eff_err.write(f"[trace] {message}\n")
            eff_err.flush()

        # Permission gating (issue #60): the CLI owns the hook so /mode can
        # switch it live; non-TTY runs get confirm=None (headless deny path).
        confirm = make_confirm_fn(err=eff_err, key_reader=key_reader) if eff_is_tty() else None
        approval_hook = ApprovalHook(mode=config.permission_mode, confirm=confirm)

        with create_runtime(
            config,
            env=eff_env,
            home=eff_home,
            on_event=renderer,
            on_trace_warning=_on_trace_warning,
            provider_registry=eff_registry,
            shell_backend_factory=eff_shell_factory,
            tool_hooks=[approval_hook],
        ) as runtime:
            if config.prompt is not None:
                result = _run_with_sigint_cancel(runtime.agent, config.prompt, eff_err)
                _print_run_result(result, eff_out, eff_err, renderer=renderer)
                return _exit_code_for_run(result)
            return _run_repl(
                agent=runtime.agent,
                config=config,
                session_dir=runtime.session_dir,
                trace_dir=runtime.trace_dir,
                home=eff_home,
                out=eff_out,
                err=eff_err,
                renderer=renderer,
                input_fn=input_fn,
                clock=clock,
                runtime=runtime,
                approval_hook=approval_hook,
            )
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) and not isinstance(code, bool) else 1
    except ConfigError as exc:
        eff_err.write(f"Error: {exc}\n")
        eff_err.flush()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
