"""CLI composition root: configuration loading, agent assembly, and REPL."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime
import os
from pathlib import Path
import signal
import sys
import threading
import time
import tomllib
from typing import Any, TextIO
from uuid import uuid4

from lingagent.core.agent import AgentLoop
from lingagent.core.io import PathPolicy, resolve_path
from lingagent.core.protocols import ShellBackend
from lingagent.core.types import (
    MIN_TOOL_OUTPUT_MAX_CHARS,
    AgentEvent,
    AgentRunResult,
    LingAgentError,
    Profile,
    ProviderError,
    Usage,
    require_finite_float,
    require_int,
)
from lingagent.prompts import load_prompt
from lingagent.providers import Pricing, ProviderRegistry, default_provider_registry
from lingagent.tools import (
    BashTool,
    EditFileTool,
    ReadFileTool,
    ShellBackendError,
    ToolContext,
    ToolRegistry,
    WriteFileTool,
    create_shell_backend,
)

_SUPPORTED_PROFILES: frozenset[str] = frozenset({"assisted"})
_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "provider",
        "model",
        "base_url",
        "api_key_env",
        "vendor",
        "timeout_s",
        "max_turns",
        "max_cost_usd",
        "context_window",
        "tool_output_max_chars",
        "bash_max_timeout_s",
        "allow_outside_workdir",
        "pricing",
    }
)
_ALLOWED_PRICING_KEYS: frozenset[str] = frozenset(
    {"input_per_mtok", "output_per_mtok", "cached_input_per_mtok"}
)
_DEFAULT_BASH_TIMEOUT_S = 120
_IDLE_EXIT_CONFIRM_WINDOW_S = 2.0


class ConfigError(LingAgentError):
    """Raised when CLI arguments, TOML configuration, or runtime assembly fail."""


@dataclass(frozen=True)
class CLIConfig:
    """Resolved, validated runtime configuration for a CLI session."""

    profile: str
    provider: str
    model: str
    base_url: str | None
    api_key_env: str
    vendor: str | None
    timeout_s: float
    max_turns: int
    max_cost_usd: float | None
    context_window: int | None
    tool_output_max_chars: int
    bash_max_timeout_s: int | None
    allow_outside_workdir: bool
    pricing: Pricing | None
    workdir: Path
    session_dir: Path | None
    prompt: str | None


def _require_nonempty_str(value: object, name: str, *, source: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{source}: '{name}' must be a non-empty string")
    stripped = value.strip()
    if not stripped:
        raise ConfigError(f"{source}: '{name}' must be a non-empty string")
    return stripped


def _require_bool(value: object, name: str, *, source: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{source}: '{name}' must be a boolean")
    return value


def _parse_pricing(raw: object, *, source: str) -> Pricing:
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: '[pricing]' must be a table")
    unknown = sorted(set(raw) - _ALLOWED_PRICING_KEYS)
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_PRICING_KEYS))
        raise ConfigError(
            f"{source}: unknown key(s) in [pricing]: {', '.join(unknown)}. Allowed keys: {allowed}"
        )
    missing = [k for k in ("input_per_mtok", "output_per_mtok") if k not in raw]
    if missing:
        raise ConfigError(
            f"{source}: [pricing] requires both 'input_per_mtok' and 'output_per_mtok' "
            f"(missing: {', '.join(missing)})"
        )
    try:
        input_per_mtok = require_finite_float(
            raw["input_per_mtok"], "pricing.input_per_mtok", min_value=0.0
        )
        output_per_mtok = require_finite_float(
            raw["output_per_mtok"], "pricing.output_per_mtok", min_value=0.0
        )
        cached_raw = raw.get("cached_input_per_mtok")
        cached_per_mtok = (
            require_finite_float(cached_raw, "pricing.cached_input_per_mtok", min_value=0.0)
            if cached_raw is not None
            else None
        )
    except ValueError as exc:
        raise ConfigError(f"{source}: {exc}") from exc
    return Pricing(
        input_per_mtok=input_per_mtok,
        output_per_mtok=output_per_mtok,
        cached_input_per_mtok=cached_per_mtok,
    )


def _load_toml_file(path: Path) -> dict[str, Any]:
    source = str(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{source}: failed to parse TOML configuration: {exc}") from exc

    if "api_key" in data:
        raise ConfigError(
            f"{source}: plaintext 'api_key' is forbidden in TOML; configure 'api_key_env' instead."
        )

    unknown = sorted(set(data) - _ALLOWED_TOP_LEVEL_KEYS)
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_TOP_LEVEL_KEYS))
        raise ConfigError(
            f"{source}: unknown configuration key(s): {', '.join(unknown)}. Allowed keys: {allowed}"
        )

    parsed: dict[str, Any] = {}
    for key in ("provider", "model", "base_url", "api_key_env", "vendor"):
        if key in data:
            parsed[key] = _require_nonempty_str(data[key], key, source=source)

    if "allow_outside_workdir" in data:
        parsed["allow_outside_workdir"] = _require_bool(
            data["allow_outside_workdir"], "allow_outside_workdir", source=source
        )

    try:
        if "timeout_s" in data:
            timeout_s = require_finite_float(data["timeout_s"], "timeout_s")
            if timeout_s <= 0:
                raise ValueError(f"timeout_s must be > 0, got {data['timeout_s']!r}")
            parsed["timeout_s"] = timeout_s
        if "max_turns" in data:
            parsed["max_turns"] = require_int(data["max_turns"], "max_turns", min_value=1)
        if "max_cost_usd" in data:
            parsed["max_cost_usd"] = require_finite_float(
                data["max_cost_usd"], "max_cost_usd", min_value=0.0
            )
        if "context_window" in data:
            parsed["context_window"] = require_int(
                data["context_window"], "context_window", min_value=1
            )
        if "tool_output_max_chars" in data:
            parsed["tool_output_max_chars"] = require_int(
                data["tool_output_max_chars"],
                "tool_output_max_chars",
                min_value=MIN_TOOL_OUTPUT_MAX_CHARS,
            )
        if "bash_max_timeout_s" in data:
            parsed["bash_max_timeout_s"] = require_int(
                data["bash_max_timeout_s"], "bash_max_timeout_s", min_value=1
            )
    except ValueError as exc:
        raise ConfigError(f"{source}: {exc}") from exc

    if "pricing" in data:
        parsed["pricing"] = _parse_pricing(data["pricing"], source=source)

    return parsed


def _find_user_config_path(home: Path) -> Path | None:
    """Return user config path preferring ~/.lingagent/config.toml over lingagent.toml."""
    base_dir = home / ".lingagent"
    primary = base_dir / "config.toml"
    if primary.is_file():
        return primary
    fallback = base_dir / "lingagent.toml"
    if fallback.is_file():
        return fallback
    return None


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lingagent",
        description="Minimal, cross-platform Python Agent Harness CLI.",
    )
    parser.add_argument("-p", "--prompt", default=None, help="Run a single prompt and exit.")
    parser.add_argument("--profile", default=None, help="Execution profile (default: assisted).")
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider name (e.g. openai, openai-compatible).",
    )
    parser.add_argument("--model", default=None, help="Model identifier.")
    parser.add_argument("--base-url", default=None, help="Provider API base URL.")
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable holding the API key (default: OPENAI_API_KEY).",
    )
    parser.add_argument("--vendor", default=None, help="Vendor tag for raw_extra isolation.")
    parser.add_argument(
        "--timeout", dest="timeout_s", type=float, default=None, help="HTTP timeout in seconds."
    )
    parser.add_argument("--max-turns", type=int, default=None, help="Max turns per run.")
    parser.add_argument(
        "--max-cost", dest="max_cost_usd", type=float, default=None, help="USD cap."
    )
    parser.add_argument(
        "--context-window", type=int, default=None, help="Model context window in tokens."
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
    return parser


def _extract_env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    mapping = {
        "LINGAGENT_PROVIDER": "provider",
        "LINGAGENT_MODEL": "model",
        "LINGAGENT_BASE_URL": "base_url",
        "LINGAGENT_API_KEY_ENV": "api_key_env",
        "LINGAGENT_VENDOR": "vendor",
    }
    overrides: dict[str, Any] = {}
    for env_key, cfg_key in mapping.items():
        val = env.get(env_key)
        if val is not None:
            stripped = val.strip()
            if stripped:
                overrides[cfg_key] = stripped
    return overrides


def _extract_cli_overrides(ns: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for key in ("profile", "provider", "model", "base_url", "api_key_env", "vendor"):
        val = getattr(ns, key)
        if val is not None:
            overrides[key] = _require_nonempty_str(val, f"--{key.replace('_', '-')}", source="CLI")

    try:
        if ns.timeout_s is not None:
            timeout_s = require_finite_float(ns.timeout_s, "--timeout")
            if timeout_s <= 0:
                raise ValueError(f"--timeout must be > 0, got {ns.timeout_s!r}")
            overrides["timeout_s"] = timeout_s
        if ns.max_turns is not None:
            overrides["max_turns"] = require_int(ns.max_turns, "--max-turns", min_value=1)
        if ns.max_cost_usd is not None:
            overrides["max_cost_usd"] = require_finite_float(
                ns.max_cost_usd, "--max-cost", min_value=0.0
            )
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

    base_cwd = cwd.resolve(strict=False)
    workdir = (
        resolve_path(_require_nonempty_str(ns.workdir, "--workdir", source="CLI"), base_cwd)
        if ns.workdir is not None
        else base_cwd
    )
    if not workdir.exists() or not workdir.is_dir():
        raise ConfigError(f"workdir does not exist or is not a directory: {workdir}")

    session_dir: Path | None = (
        resolve_path(_require_nonempty_str(ns.session_dir, "--session-dir", source="CLI"), base_cwd)
        if ns.session_dir is not None
        else None
    )
    prompt: str | None = (
        _require_nonempty_str(ns.prompt, "--prompt", source="CLI")
        if ns.prompt is not None
        else None
    )

    merged: dict[str, Any] = {
        "profile": "assisted",
        "provider": "openai",
        "model": None,
        "base_url": None,
        "api_key_env": "OPENAI_API_KEY",
        "vendor": None,
        "timeout_s": 120.0,
        "max_turns": 100,
        "max_cost_usd": None,
        "context_window": None,
        "tool_output_max_chars": 40_000,
        "bash_max_timeout_s": 600,
        "allow_outside_workdir": False,
        "pricing": None,
    }

    user_toml = _find_user_config_path(home)
    if user_toml is not None:
        merged.update(_load_toml_file(user_toml))

    project_toml = workdir / "lingagent.toml"
    if project_toml.is_file():
        merged.update(_load_toml_file(project_toml))

    merged.update(_extract_env_overrides(env))
    merged.update(_extract_cli_overrides(ns))

    profile_name = str(merged["profile"])
    if profile_name not in _SUPPORTED_PROFILES:
        supported = ", ".join(sorted(_SUPPORTED_PROFILES))
        raise ConfigError(f"Unsupported profile '{profile_name}'. Supported profiles: {supported}")

    model = merged["model"]
    if not model:
        raise ConfigError(
            "No model configured. Pass --model, set LINGAGENT_MODEL, or set 'model' in "
            "lingagent.toml."
        )

    provider_name = str(merged["provider"])
    base_url: str | None = merged["base_url"]
    if provider_name == "openai-compatible" and not base_url:
        raise ConfigError(
            "Provider 'openai-compatible' requires 'base_url' (--base-url, LINGAGENT_BASE_URL, "
            "or 'base_url' in lingagent.toml)."
        )
    if base_url is not None and not base_url.startswith(("http://", "https://")):
        raise ConfigError(f"base_url must start with http:// or https://, got {base_url!r}")

    return CLIConfig(
        profile=profile_name,
        provider=provider_name,
        model=str(model),
        base_url=base_url,
        api_key_env=str(merged["api_key_env"]),
        vendor=merged["vendor"],
        timeout_s=float(merged["timeout_s"]),
        max_turns=int(merged["max_turns"]),
        max_cost_usd=merged["max_cost_usd"],
        context_window=merged["context_window"],
        tool_output_max_chars=int(merged["tool_output_max_chars"]),
        bash_max_timeout_s=merged["bash_max_timeout_s"],
        allow_outside_workdir=bool(merged["allow_outside_workdir"]),
        pricing=merged["pricing"],
        workdir=workdir,
        session_dir=session_dir,
        prompt=prompt,
    )


def _format_usage_line(usage: Usage, cost_usd: float | None) -> str:
    cost_str = f" | cost=${cost_usd:.4f}" if cost_usd is not None else ""
    return (
        f"tokens(prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, "
        f"cached={usage.cached_tokens}, total={usage.total_tokens}){cost_str}"
    )


class _EventRenderer:
    """Render AgentEvent progress concisely without polluting stdout final answers."""

    def __init__(self, err: TextIO) -> None:
        self._err = err

    def __call__(self, event: AgentEvent) -> None:
        if event.type == "tool_start":
            name = event.data.get("name", "?")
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
            attempt = event.data.get("attempt", "?")
            max_retries = event.data.get("max_retries", "?")
            delay_s = event.data.get("delay_s", 0.0)
            error = event.data.get("error", "")
            self._err.write(f"[retry {attempt}/{max_retries}] waiting {delay_s:.1f}s ({error})\n")
            self._err.flush()
        elif event.type == "context_compacted":
            kind = event.data.get("kind", "compaction")
            before = event.data.get("before_tokens", 0)
            after = event.data.get("after_tokens", 0)
            self._err.write(f"[compact] {kind}: {before} -> {after} tokens\n")
            self._err.flush()
        elif event.type == "error":
            err_type = event.data.get("error_type", "Error")
            msg = event.data.get("error", "")
            self._err.write(f"[error] {err_type}: {msg}\n")
            self._err.flush()


def _run_with_sigint_cancel(agent: AgentLoop, prompt: str, err: TextIO) -> AgentRunResult:
    """Run AgentLoop turning SIGINT on the main thread into CancelToken.set()."""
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
        return agent.run(prompt, cancel=cancel)
    finally:
        if installed and prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)


def _exit_code_for_run(result: AgentRunResult) -> int:
    if result.status == "completed":
        return 0
    if result.status == "cancelled":
        return 130
    return 1


def _print_run_result(result: AgentRunResult, agent: AgentLoop, out: TextIO, err: TextIO) -> None:
    if result.final_text:
        out.write(result.final_text)
        if not result.final_text.endswith("\n"):
            out.write("\n")
        out.flush()
    if result.status == "cancelled":
        err.write("[cancelled]\n")
        err.flush()
    elif result.status == "max_turns":
        err.write(f"[stopped: reached max_turns ({result.turns})]\n")
        err.flush()
    elif result.status == "max_cost":
        usage_line = _format_usage_line(agent.total_usage, agent.total_cost_usd)
        err.write(f"[stopped: reached max_cost_usd ({usage_line})]\n")
        err.flush()


def _handle_slash_command(
    line: str,
    *,
    agent: AgentLoop,
    config: CLIConfig,
    out: TextIO,
    err: TextIO,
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
            "  /compact [focus]  Compact conversation context\n"
            "  /status           Show session status and cumulative usage\n"
            "  /help             Show this help\n"
            "  /exit             Exit lingagent (or Ctrl+D, or Ctrl+C twice within 2s)\n"
        )
        out.flush()
        return False
    if cmd == "/status":
        win = f"/{config.context_window}" if config.context_window is not None else ""
        out.write(
            f"profile={config.profile} | provider={config.provider} | model={config.model}\n"
            f"workdir={config.workdir}\n"
            f"last_prompt_tokens={agent.last_prompt_tokens}{win} | "
            f"{_format_usage_line(agent.total_usage, agent.total_cost_usd)}\n"
        )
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

    err.write(f"Unknown command: {cmd}. Type /help for available commands.\n")
    err.flush()
    return False


def _run_repl(
    *,
    agent: AgentLoop,
    config: CLIConfig,
    out: TextIO,
    err: TextIO,
    input_fn: Callable[[str], str],
    clock: Callable[[], float],
) -> int:
    out.write(
        f"lingagent ({config.profile} | {config.provider}:{config.model}) in {config.workdir}\n"
        "Type /help for commands, Ctrl+D to exit.\n"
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
            err.write("\nPress Ctrl+C again within 2s (or Ctrl+D) to exit.\n")
            err.flush()
            continue

        last_interrupt_at = None
        line = raw.strip()
        if not line:
            continue

        cmd_action = _handle_slash_command(line, agent=agent, config=config, out=out, err=err)
        if cmd_action is True:
            return 0
        if cmd_action is False:
            continue

        result = _run_with_sigint_cancel(agent, line, err)
        _print_run_result(result, agent, out, err)


def _assemble_agent(
    config: CLIConfig,
    *,
    env: Mapping[str, str],
    home: Path,
    err: TextIO,
    stack: contextlib.ExitStack,
    provider_registry: ProviderRegistry,
    shell_backend_factory: Callable[[], ShellBackend],
) -> AgentLoop:
    if config.provider not in provider_registry.names():
        available = ", ".join(provider_registry.names()) or "(none)"
        raise ConfigError(
            f"Unknown provider '{config.provider}'. Available providers: {available}."
        )

    api_key = env.get(config.api_key_env, "").strip()
    if not api_key:
        raise ConfigError(
            f"Missing API key: environment variable '{config.api_key_env}' is not set or empty."
        )

    session_dir = config.session_dir
    if session_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        session_dir = home / ".lingagent" / "sessions" / f"{stamp}-{uuid4().hex[:8]}"
    output_dir = session_dir / "log" / "outputs"

    profile = Profile(
        name=config.profile,
        prompt_name="assisted.md",
        enabled_tools=["read_file", "write_file", "edit_file", "bash"],
        context_strategy="pass_through",
        expose_transcript_path=False,
        enable_status_line=True,
        max_turns=config.max_turns,
        max_cost_usd=config.max_cost_usd,
        tool_output_max_chars=config.tool_output_max_chars,
        allow_outside_workdir=config.allow_outside_workdir,
        bash_max_timeout_s=config.bash_max_timeout_s,
    )

    try:
        policy = PathPolicy.from_dirs(
            config.workdir,
            output_dir=output_dir,
            session_dir=session_dir,
            expose_transcript_path=profile.expose_transcript_path,
            allow_outside_workdir=profile.allow_outside_workdir,
        )
    except ValueError as exc:
        raise ConfigError(
            f"Invalid workspace/session directory layout ({exc}). "
            "If running from ~ or ~/.lingagent, pass --session-dir outside workdir."
        ) from exc

    try:
        backend = shell_backend_factory()
    except ShellBackendError as exc:
        raise ConfigError(f"Shell backend unavailable: {exc}") from exc

    default_bash_timeout = (
        min(_DEFAULT_BASH_TIMEOUT_S, profile.bash_max_timeout_s)
        if profile.bash_max_timeout_s is not None
        else _DEFAULT_BASH_TIMEOUT_S
    )
    bash_tool = BashTool(
        backend,
        default_timeout_s=default_bash_timeout,
        max_timeout_s=profile.bash_max_timeout_s,
    )
    tools = ToolRegistry([ReadFileTool(), WriteFileTool(), EditFileTool(), bash_tool])
    tool_ctx = ToolContext(
        workdir=config.workdir,
        policy=policy,
        output_dir=output_dir,
        api_key_env=config.api_key_env,
        tool_output_max_chars=profile.tool_output_max_chars,
    )

    provider_kwargs: dict[str, Any] = {
        "api_key": api_key,
        "model": config.model,
        "timeout_s": config.timeout_s,
    }
    if config.base_url is not None:
        provider_kwargs["base_url"] = config.base_url
    if config.vendor is not None:
        provider_kwargs["vendor"] = config.vendor
    if config.pricing is not None:
        provider_kwargs["pricing"] = config.pricing

    provider = provider_registry.create(config.provider, **provider_kwargs)
    close_fn = getattr(provider, "close", None)
    if callable(close_fn):
        stack.callback(close_fn)

    system_prompt = load_prompt(profile.prompt_name)
    return AgentLoop(
        provider=provider,
        tools=tools,
        tool_ctx=tool_ctx,
        profile=profile,
        system_prompt=system_prompt,
        on_event=_EventRenderer(err),
        context_window=config.context_window,
    )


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
) -> int:
    """CLI entrypoint: assemble runtime dependencies and run single-shot or REPL."""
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
        with contextlib.ExitStack() as stack:
            agent = _assemble_agent(
                config,
                env=eff_env,
                home=eff_home,
                err=eff_err,
                stack=stack,
                provider_registry=eff_registry,
                shell_backend_factory=eff_shell_factory,
            )
            if config.prompt is not None:
                result = _run_with_sigint_cancel(agent, config.prompt, eff_err)
                _print_run_result(result, agent, eff_out, eff_err)
                return _exit_code_for_run(result)
            return _run_repl(
                agent=agent,
                config=config,
                out=eff_out,
                err=eff_err,
                input_fn=input_fn,
                clock=clock,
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
