"""CLI composition root: configuration loading, agent assembly, and REPL."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import tomllib
from typing import Any, TextIO
from uuid import uuid4

from lingagent.context import (
    BatchThresholdStrategy,
    FileTranscriptStore,
    PassThroughStrategy,
    clone_session,
    find_safe_turn_boundaries,
    fork_session,
)
from lingagent.core.agent import AgentLoop
from lingagent.core.io import PathPolicy, resolve_path
from lingagent.core.protocols import ContextStrategy, ShellBackend, Tool
from lingagent.core.types import (
    MIN_TOOL_OUTPUT_MAX_CHARS,
    AgentEvent,
    AgentRunResult,
    InvalidTranscriptError,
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
from lingagent.trace import CallTrace, CompositeTraceSink, RunSummaryCollector


@dataclass(frozen=True)
class _ProfilePreset:
    prompt_name: str
    enabled_tools: tuple[str, ...]
    context_strategy: str
    expose_transcript_path: bool
    default_bash_max_timeout_s: int | None


_PROFILE_PRESETS: dict[str, _ProfilePreset] = {
    "assisted": _ProfilePreset(
        prompt_name="assisted.md",
        enabled_tools=("read_file", "write_file", "edit_file", "bash"),
        context_strategy="batch_threshold",
        expose_transcript_path=False,
        default_bash_max_timeout_s=600,
    ),
    "freehand": _ProfilePreset(
        prompt_name="freehand.md",
        enabled_tools=("read_file", "write_file", "edit_file", "bash"),
        context_strategy="pass_through",
        expose_transcript_path=True,
        default_bash_max_timeout_s=None,
    ),
}
_SUPPORTED_PROFILES: frozenset[str] = frozenset(_PROFILE_PRESETS)
_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "profile",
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
    resume: bool = False
    trace_dir: Path | None = None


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
    for key in ("profile", "provider", "model", "base_url", "api_key_env", "vendor"):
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
    parser.add_argument(
        "--profile",
        default=None,
        help="Execution profile: assisted or freehand (default: assisted).",
    )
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

    if ns.resume is not None and ns.session_dir is not None:
        raise ConfigError("--resume and --session-dir are mutually exclusive.")

    resume = ns.resume is not None
    session_dir: Path | None = None
    if ns.resume is not None:
        session_dir = resolve_path(
            _require_nonempty_str(ns.resume, "--resume", source="CLI"), base_cwd
        )
        if not session_dir.is_dir() or not (session_dir / "transcript.json").is_file():
            raise ConfigError(
                f"Cannot resume session: {session_dir / 'transcript.json'} does not exist."
            )
    elif ns.session_dir is not None:
        session_dir = resolve_path(
            _require_nonempty_str(ns.session_dir, "--session-dir", source="CLI"), base_cwd
        )

    trace_dir: Path | None = (
        resolve_path(_require_nonempty_str(ns.trace_dir, "--trace-dir", source="CLI"), base_cwd)
        if ns.trace_dir is not None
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
    preset = _PROFILE_PRESETS[profile_name]
    bash_max_timeout_s = (
        merged["bash_max_timeout_s"]
        if "bash_max_timeout_s" in merged
        else preset.default_bash_max_timeout_s
    )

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
        bash_max_timeout_s=bash_max_timeout_s,
        allow_outside_workdir=bool(merged["allow_outside_workdir"]),
        pricing=merged["pricing"],
        workdir=workdir,
        session_dir=session_dir,
        prompt=prompt,
        resume=resume,
        trace_dir=trace_dir,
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


def _new_session_dir(home: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return home / ".lingagent" / "sessions" / f"{stamp}-{uuid4().hex[:8]}"


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve(strict=False)
    rb = b.resolve(strict=False)
    return ra.is_relative_to(rb) or rb.is_relative_to(ra)


def _resolve_session_target(
    raw_target: str,
    *,
    home: Path,
    workdir: Path,
    trace_dir: Path | None,
) -> Path:
    """Resolve /clone or /fork target relative to ~/.lingagent/sessions and block overlaps."""
    sessions_root = home / ".lingagent" / "sessions"
    target_dir = resolve_path(raw_target, sessions_root) if raw_target else _new_session_dir(home)
    if _paths_overlap(target_dir, workdir):
        raise ValueError(
            f"Target session directory ({target_dir.as_posix()}) must not overlap "
            f"workdir ({workdir.as_posix()})."
        )
    if trace_dir is not None and _paths_overlap(target_dir, trace_dir):
        raise ValueError(
            f"Target session directory ({target_dir.as_posix()}) must not overlap "
            f"trace_dir ({trace_dir.as_posix()})."
        )
    return target_dir


def _build_tool_registry(
    profile: Profile,
    shell_backend_factory: Callable[[], ShellBackend],
) -> ToolRegistry:
    """Instantiate only the tools declared in profile.enabled_tools."""
    built: list[Tool] = []
    for tool_name in profile.enabled_tools:
        if tool_name == "read_file":
            built.append(ReadFileTool())
        elif tool_name == "write_file":
            built.append(WriteFileTool())
        elif tool_name == "edit_file":
            built.append(EditFileTool())
        elif tool_name == "bash":
            try:
                backend = shell_backend_factory()
            except ShellBackendError as exc:
                raise ConfigError(f"Shell backend unavailable: {exc}") from exc
            default_bash_timeout = (
                min(_DEFAULT_BASH_TIMEOUT_S, profile.bash_max_timeout_s)
                if profile.bash_max_timeout_s is not None
                else _DEFAULT_BASH_TIMEOUT_S
            )
            built.append(
                BashTool(
                    backend,
                    default_timeout_s=default_bash_timeout,
                    max_timeout_s=profile.bash_max_timeout_s,
                )
            )
        else:
            raise ConfigError(f"Unsupported tool in profile: {tool_name!r}")
    try:
        return ToolRegistry(built)
    except ValueError as exc:
        raise ConfigError(f"Invalid enabled_tools configuration: {exc}") from exc


def _read_transcript_items_readonly(session_dir: Path) -> list[dict[str, Any]]:
    """Read transcript.json without touching FileTranscriptStore external-edit tracking."""
    transcript_path = session_dir / "transcript.json"
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript not found: {transcript_path.as_posix()}")
    try:
        data = json.loads(transcript_path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidTranscriptError(
            f"Failed to read transcript {transcript_path.as_posix()}: {exc}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise InvalidTranscriptError(
            f"Transcript must be a JSON object with an 'items' list: {transcript_path.as_posix()}"
        )
    return data["items"]


def _summarize_fork_boundary(items: Sequence[dict[str, Any]], cut_idx: int) -> str:
    if cut_idx == 0:
        return "<empty session>"
    prev = items[cut_idx - 1]
    if not isinstance(prev, dict):
        return f"after #{cut_idx - 1} (invalid entry)"
    role = str(prev.get("role", "?"))
    content = prev.get("content")
    if isinstance(content, str) and content.strip():
        snippet = " ".join(content.split())
        if len(snippet) > 60:
            snippet = snippet[:57] + "..."
    elif isinstance(prev.get("tool_calls"), list) and prev["tool_calls"]:
        snippet = f"[tool_calls x{len(prev['tool_calls'])}]"
    else:
        snippet = "(empty)"
    return f"after #{cut_idx - 1} ({role}): {snippet}"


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
            "  /compact [focus]           Compact conversation context\n"
            "  /clone [target_dir]        Clone current session into a new session dir\n"
            "  /fork [idx] [target_dir]   List safe fork points or fork at cut_index\n"
            "  /status                    Show session status and cumulative usage\n"
            "  /help                      Show this help\n"
            "  /exit                      Exit lingagent (or Ctrl+D, or Ctrl+C twice within 2s)\n"
        )
        out.flush()
        return False
    if cmd == "/status":
        win = f"/{config.context_window}" if config.context_window is not None else ""
        lines = [
            f"profile={config.profile} | provider={config.provider} | model={config.model}",
            f"workdir={config.workdir}",
        ]
        if session_dir is not None:
            lines.append(f"session_dir={session_dir.as_posix()}")
        if trace_dir is not None:
            lines.append(f"trace_dir={trace_dir.as_posix()}")
        lines.append(
            f"last_prompt_tokens={agent.last_prompt_tokens}{win} | "
            f"{_format_usage_line(agent.total_usage, agent.total_cost_usd)}"
        )
        out.write("\n".join(lines) + "\n")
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
            target_dir = _resolve_session_target(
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
                items = _read_transcript_items_readonly(session_dir)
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
                out.write(f"  {idx}: {_summarize_fork_boundary(items, idx)}\n")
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
            target_dir = _resolve_session_target(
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

        cmd_action = _handle_slash_command(
            line,
            agent=agent,
            config=config,
            out=out,
            err=err,
            session_dir=session_dir,
            trace_dir=trace_dir,
            home=home,
        )
        if cmd_action is True:
            return 0
        if cmd_action is False:
            continue

        result = _run_with_sigint_cancel(agent, line, err)
        _print_run_result(result, agent, out, err)


@dataclass(frozen=True)
class _AssembledSession:
    agent: AgentLoop
    session_dir: Path
    output_dir: Path
    trace_dir: Path
    profile: Profile
    policy: PathPolicy


def _assemble_runtime(
    config: CLIConfig,
    *,
    env: Mapping[str, str],
    home: Path,
    err: TextIO,
    stack: contextlib.ExitStack,
    provider_registry: ProviderRegistry,
    shell_backend_factory: Callable[[], ShellBackend],
) -> _AssembledSession:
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

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    rand_suffix = uuid4().hex[:8]
    session_dir = config.session_dir
    if session_dir is None:
        session_dir = home / ".lingagent" / "sessions" / f"{stamp}-{rand_suffix}"
    output_dir = session_dir / "log" / "outputs"

    if config.trace_dir is not None:
        trace_dir = config.trace_dir
    else:
        session_id = session_dir.resolve(strict=False).name or "session"
        if config.resume:
            trace_dir = (
                home / ".lingagent" / "traces" / f"{session_id}-resume-{stamp}-{rand_suffix}"
            )
        else:
            trace_dir = home / ".lingagent" / "traces" / session_id

    preset = _PROFILE_PRESETS[config.profile]
    profile = Profile(
        name=config.profile,
        prompt_name=preset.prompt_name,
        enabled_tools=list(preset.enabled_tools),
        context_strategy=preset.context_strategy,
        expose_transcript_path=preset.expose_transcript_path,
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
            "If running from ~ or ~/.lingagent, pass --session-dir and --trace-dir outside workdir."
        ) from exc

    for label, other in (
        ("workdir", config.workdir),
        ("session_dir", session_dir),
        ("output_dir", output_dir),
    ):
        if _paths_overlap(trace_dir, other):
            raise ConfigError(
                f"trace_dir ({trace_dir}) must be physically isolated from {label} ({other}). "
                "Pass --trace-dir outside workdir and session_dir."
            )

    if session_dir.exists() and not session_dir.is_dir():
        raise ConfigError(f"session_dir must be a directory, not a file: {session_dir}")
    if trace_dir.exists() and not trace_dir.is_dir():
        raise ConfigError(f"trace_dir must be a directory, not a file: {trace_dir}")

    tools = _build_tool_registry(profile, shell_backend_factory)
    tool_ctx = ToolContext(
        workdir=config.workdir,
        policy=policy,
        output_dir=output_dir,
        api_key_env=config.api_key_env,
        tool_output_max_chars=profile.tool_output_max_chars,
    )

    strategy: ContextStrategy
    if profile.context_strategy == "batch_threshold":
        strategy = BatchThresholdStrategy(output_dir=output_dir)
    elif profile.context_strategy == "pass_through":
        strategy = PassThroughStrategy(output_dir=output_dir)
    else:
        raise ConfigError(f"Unsupported context_strategy: {profile.context_strategy!r}")

    system_prompt = load_prompt(profile.prompt_name)
    if profile.expose_transcript_path:
        transcript_posix = (session_dir / "transcript.json").resolve(strict=False).as_posix()
        system_prompt = (
            f"{system_prompt.rstrip()}\n\n"
            "## Session Transcript\n"
            f"- Path: `{transcript_posix}` "
            '(JSON object `{"items": [...]}` in OpenAI Chat message format).\n'
            "- You may inspect or carefully edit this file to trim stale context, "
            "preserving valid tool-call/result pairings. "
            "Invalid edits trigger automatic rollback to `.state/transcript.last_good.json`.\n"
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

    def _on_trace_warning(message: str) -> None:
        err.write(f"[trace] {message}\n")
        err.flush()

    try:
        store = FileTranscriptStore(session_dir)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Failed to initialize session store ({session_dir}): {exc}") from exc

    try:
        call_trace = CallTrace(trace_dir)
        summary_collector = RunSummaryCollector(
            trace_dir,
            profile=profile.name,
            provider=config.provider,
            model=config.model,
        )
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Failed to initialize trace directory ({trace_dir}): {exc}") from exc
    trace_sink = CompositeTraceSink(
        [call_trace, summary_collector],
        on_warning=_on_trace_warning,
    )

    agent = AgentLoop(
        provider=provider,
        tools=tools,
        tool_ctx=tool_ctx,
        profile=profile,
        system_prompt=system_prompt,
        store=store,
        strategy=strategy,
        trace=trace_sink,
        on_event=_EventRenderer(err),
        context_window=config.context_window,
    )
    return _AssembledSession(
        agent=agent,
        session_dir=session_dir,
        output_dir=output_dir,
        trace_dir=trace_dir,
        profile=profile,
        policy=policy,
    )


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
    return _assemble_runtime(
        config,
        env=env,
        home=home,
        err=err,
        stack=stack,
        provider_registry=provider_registry,
        shell_backend_factory=shell_backend_factory,
    ).agent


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
            runtime = _assemble_runtime(
                config,
                env=eff_env,
                home=eff_home,
                err=eff_err,
                stack=stack,
                provider_registry=eff_registry,
                shell_backend_factory=eff_shell_factory,
            )
            if config.prompt is not None:
                result = _run_with_sigint_cancel(runtime.agent, config.prompt, eff_err)
                _print_run_result(result, runtime.agent, eff_out, eff_err)
                return _exit_code_for_run(result)
            return _run_repl(
                agent=runtime.agent,
                config=config,
                session_dir=runtime.session_dir,
                trace_dir=runtime.trace_dir,
                home=eff_home,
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
