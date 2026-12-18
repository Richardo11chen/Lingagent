"""Zero-I/O configuration loading and runtime assembly factory for lingagent."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
import os
from pathlib import Path
import tempfile
import threading
import tomllib
from typing import Any, Literal
from uuid import uuid4

from lingagent.context import (
    CheckpointRecord,
    CheckpointStore,
    ContextStrategyRegistry,
    FileTranscriptStore,
    default_context_strategy_registry,
    find_safe_turn_boundaries,
    read_transcript_items,
    repair_orphan_tool_calls,
)
from lingagent.core.agent import AgentLoop, InMemoryTranscriptStore
from lingagent.core.io import PathPolicy, paths_overlap, resolve_path
from lingagent.core.protocols import Provider, ShellBackend, Tool, ToolHook
from lingagent.core.types import (
    MIN_TOOL_OUTPUT_MAX_CHARS,
    AgentEvent,
    AgentRunResult,
    LingAgentError,
    Profile,
    Usage,
    require_finite_float,
    require_int,
)
from lingagent.prompts import load_prompt
from lingagent.providers import ProviderRegistry, default_provider_registry
from lingagent.tools import (
    BashTool,
    EditFileTool,
    GitCheckpointError,
    GitShadowStore,
    ReadFileTool,
    ShellBackendError,
    ToolContext,
    ToolRegistry,
    WorkspaceRestoreResult,
    WriteFileTool,
    create_shell_backend,
)
from lingagent.trace import CallTrace, CompositeTraceSink, RunSummaryCollector

__all__ = [
    "AgentRuntime",
    "BtwSession",
    "ConfigError",
    "RewindResult",
    "RuntimeConfig",
    "create_runtime",
    "load_toml_config",
    "resolve_runtime_config",
    "resolve_session_target",
    "summarize_fork_boundary",
]


@dataclass(frozen=True)
class _ProfilePreset:
    prompt_name: str
    enabled_tools: tuple[str, ...]
    context_strategy: str
    expose_transcript_path: bool
    default_bash_max_timeout_s: int | None
    enable_status_line: bool


_PROFILE_PRESETS: dict[str, _ProfilePreset] = {
    "assisted": _ProfilePreset(
        prompt_name="assisted.md",
        enabled_tools=("read_file", "write_file", "edit_file", "bash"),
        context_strategy="batch_threshold",
        expose_transcript_path=False,
        default_bash_max_timeout_s=600,
        enable_status_line=False,
    ),
    "freehand": _ProfilePreset(
        prompt_name="freehand.md",
        enabled_tools=("read_file", "write_file", "edit_file", "bash"),
        context_strategy="pass_through",
        expose_transcript_path=True,
        default_bash_max_timeout_s=None,
        enable_status_line=True,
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
        "context_window",
        "tool_output_max_chars",
        "bash_max_timeout_s",
        "allow_outside_workdir",
        "stream",
        "context_strategy",
        "redact_env_keys",
        "thinking_effort",
        "permission_mode",
    }
)
_STRING_CONFIG_KEYS: tuple[str, ...] = (
    "profile",
    "provider",
    "model",
    "base_url",
    "api_key_env",
    "vendor",
    "context_strategy",
    "thinking_effort",
    "permission_mode",
)
_THINKING_EFFORT_LEVELS: tuple[str, ...] = ("off", "low", "medium", "high")
_PERMISSION_MODES: tuple[str, ...] = ("request-review", "auto", "turbo")
_DEFAULT_BASH_TIMEOUT_S = 120
_DEFAULT_BTW_MAX_TURNS = 6


class ConfigError(LingAgentError):
    """Raised when CLI/runtime arguments, TOML configuration, or assembly fail."""


@dataclass(frozen=True)
class RuntimeConfig:
    """Pure structured configuration shared across CLI, TUI, and Web entrypoints."""

    profile: str
    provider: str
    model: str
    base_url: str | None
    api_key_env: str
    vendor: str | None
    timeout_s: float
    max_turns: int
    context_window: int | None
    tool_output_max_chars: int
    bash_max_timeout_s: int | None
    allow_outside_workdir: bool
    workdir: Path
    session_dir: Path | None
    resume: bool = False
    trace_dir: Path | None = None
    stream: bool = True
    context_strategy: str | None = None
    redact_env_keys: tuple[str, ...] = ()
    thinking_effort: str = "off"
    permission_mode: str = "auto"


class BtwSession:
    """Isolated multi-turn read-only side session anchored to a main-session snapshot."""

    def __init__(
        self,
        *,
        agent: AgentLoop,
        temp_dir: tempfile.TemporaryDirectory[str],
        output_dir: Path,
        policy: PathPolicy,
        snapshot_length: int,
    ) -> None:
        self._agent = agent
        self._temp_dir = temp_dir
        self._output_dir = output_dir
        self._policy = policy
        self._snapshot_length = snapshot_length
        self._question_count = 0
        self._closed = False

    @property
    def agent(self) -> AgentLoop:
        """Isolated AgentLoop backing this side session."""
        return self._agent

    @property
    def policy(self) -> PathPolicy:
        """Strict read-only PathPolicy used by this side session."""
        return self._policy

    @property
    def output_dir(self) -> Path:
        """Temporary output directory used for spilled tool outputs during /btw."""
        return self._output_dir

    @property
    def snapshot_length(self) -> int:
        """Number of messages seeded from the main-session snapshot."""
        return self._snapshot_length

    @property
    def question_count(self) -> int:
        """Number of user questions completed or attempted on this side session."""
        return self._question_count

    @property
    def total_usage(self) -> Usage:
        """Cumulative token usage across turns in this side session."""
        return self._agent.total_usage

    @property
    def is_closed(self) -> bool:
        """Whether this side session has been closed and its temp directory removed."""
        return self._closed

    def ask(
        self,
        question: str,
        *,
        cancel: threading.Event | None = None,
    ) -> AgentRunResult:
        """Run one side question against the isolated in-memory transcript."""
        if self._closed:
            raise RuntimeError("BtwSession is closed.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")
        result = self._agent.run(question, cancel=cancel)
        self._question_count += 1
        return result

    def history(self) -> list[dict[str, Any]]:
        """Return a deep copy of the side-session transcript items."""
        return self._agent.store.load()

    def close(self) -> None:
        """Clean up temporary output directory without closing the shared Provider."""
        if self._closed:
            return
        self._closed = True
        self._temp_dir.cleanup()

    def __enter__(self) -> BtwSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@dataclass(frozen=True)
class RewindResult:
    """Outcome summary returned by AgentRuntime.rewind().

    ``pre_rewind_checkpoint`` is deprecated (issue #55): rewind is one-shot and no
    longer produces an addressable undo checkpoint, so it is always ``None``. The
    field is retained solely for backward compatibility with existing接入层 (e.g.
    the TUI, which still reads it) and will be removed by the TUI panels PR.
    """

    checkpoint: CheckpointRecord
    mode: Literal["both", "chat", "code"]
    chat_reverted: bool
    code_reverted: bool
    restored_paths: tuple[str, ...]
    deleted_paths: tuple[str, ...]
    skipped_gitlinks: tuple[str, ...]
    # Deprecated: always None under one-shot semantics; kept for TUI compat (#55).
    pre_rewind_checkpoint: CheckpointRecord | None = None
    note: str | None = None


@dataclass
class AgentRuntime:
    """Context-managed bundle of assembled session dependencies."""

    agent: AgentLoop
    session_dir: Path
    output_dir: Path
    trace_dir: Path
    profile: Profile
    policy: PathPolicy
    _stack: contextlib.ExitStack = field(repr=False)
    _provider: Provider | None = field(default=None, repr=False)
    _workdir: Path | None = field(default=None, repr=False)
    _api_key_env: str | None = field(default=None, repr=False)
    _context_window: int | None = field(default=None, repr=False)
    _tool_ctx: ToolContext | None = field(default=None, repr=False)
    _checkpoint_store: CheckpointStore | None = field(default=None, repr=False)
    _git_shadow: GitShadowStore | None = field(default=None, repr=False)

    def _effective_checkpoint_store(self) -> CheckpointStore:
        if self._checkpoint_store is None:
            self._checkpoint_store = CheckpointStore(self.session_dir)
        return self._checkpoint_store

    def create_checkpoint(self, *, label: str) -> CheckpointRecord:
        """Capture current disk transcript and optional shadow Git tree as a checkpoint."""
        items = read_transcript_items(self.session_dir)
        ws = (
            self._git_shadow.snapshot(message=f"lingagent: {label[:80]}")
            if self._git_shadow is not None and self._git_shadow.is_git_repo
            else None
        )
        return self._effective_checkpoint_store().save(
            items,
            label=label,
            workspace_tree=ws.tree_sha if ws is not None else None,
            workspace_commit=ws.commit_sha if ws is not None else None,
        )

    def list_checkpoints(self) -> list[CheckpointRecord]:
        """List saved checkpoints in chronological order."""
        return self._effective_checkpoint_store().list_records()

    def rewind(
        self,
        checkpoint_id: str,
        *,
        mode: Literal["both", "chat", "code"] = "both",
    ) -> RewindResult:
        """Revert workspace files and/or conversation history to a saved checkpoint."""
        if mode not in ("both", "chat", "code"):
            raise ValueError(
                f"Unsupported rewind mode {mode!r}; expected 'both', 'chat', or 'code'."
            )

        cp_store = self._effective_checkpoint_store()
        target = cp_store.get_record(checkpoint_id)

        target_items: list[dict[str, Any]] | None = None
        if mode in ("both", "chat"):
            target_items = cp_store.load_items(target.id)

        note: str | None = None
        do_code = mode in ("both", "code")
        if do_code:
            has_git = self._git_shadow is not None and self._git_shadow.is_git_repo
            if not has_git or target.workspace_tree is None:
                if mode == "code":
                    reason = (
                        "workspace is not a Git repository"
                        if not has_git
                        else f"checkpoint {target.id} has no workspace snapshot"
                    )
                    raise GitCheckpointError(f"Cannot rewind workspace code: {reason}.")
                do_code = False
                note = (
                    f"Checkpoint {target.id} has no workspace snapshot; "
                    "reverted conversation history only."
                    if has_git
                    else "Workspace is not a Git repository; reverted conversation history only."
                )

        ws_res: WorkspaceRestoreResult | None = None
        if do_code:
            assert self._git_shadow is not None
            assert target.workspace_tree is not None
            # restore() still takes an internal pre-rewind shadow-Git snapshot as a
            # safety net on the private ref, but it is NOT registered as an
            # addressable checkpoint: rewind is one-shot (issue #55).
            ws_res = self._git_shadow.restore(
                target.workspace_tree,
                pre_rewind_message=f"lingagent pre-rewind before {target.id}",
            )

        if do_code and self._tool_ctx is not None:
            self._tool_ctx.clear_file_states()

        chat_reverted = mode in ("both", "chat")
        if chat_reverted:
            assert target_items is not None
            self.agent.replace_history(
                target_items,
                reason="rewind",
                meta={
                    "checkpoint_id": target.id,
                    "mode": mode,
                    "code_reverted": do_code,
                },
            )

        # One-shot semantics: invalidate the abandoned "future" timeline so the
        # rewind itself cannot be undone by targeting a later checkpoint (#55).
        cp_store.truncate_after(target.id)

        return RewindResult(
            checkpoint=target,
            mode=mode,
            chat_reverted=chat_reverted,
            code_reverted=do_code,
            # One-shot: no undo checkpoint is ever produced (#55). Field kept None
            # for backward compatibility with existing接入层 (e.g. the TUI).
            pre_rewind_checkpoint=None,
            restored_paths=ws_res.restored_paths if ws_res is not None else (),
            deleted_paths=ws_res.deleted_paths if ws_res is not None else (),
            skipped_gitlinks=ws_res.skipped_gitlinks if ws_res is not None else (),
            note=note,
        )

    @property
    def thinking_effort(self) -> str:
        """Current thinking effort of the shared provider.

        Third-party providers that do not expose the property report 'off'
        (they receive no thinking parameter at assembly time).
        """
        if self._provider is None:
            raise RuntimeError("AgentRuntime does not hold a provider to read thinking effort.")
        return str(getattr(self._provider, "thinking_effort", "off"))

    def set_thinking_effort(self, effort: str) -> None:
        """Switch the shared provider's thinking effort; effective from the next request.

        /btw sessions share the same provider instance, so the switch applies
        to them as well. Providers without the setter raise RuntimeError.
        """
        if self._provider is None:
            raise RuntimeError("AgentRuntime does not hold a provider to switch thinking effort.")
        setter = getattr(self._provider, "set_thinking_effort", None)
        if not callable(setter):
            raise RuntimeError(
                f"Provider '{self._provider.name}' does not support thinking effort switching."
            )
        setter(effort)

    def open_btw(
        self,
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
        max_turns: int = _DEFAULT_BTW_MAX_TURNS,
        allow_read_file: bool = True,
    ) -> BtwSession:
        """Open a multi-turn read-only /btw side session from a safe disk snapshot."""
        eff_max_turns = require_int(max_turns, "max_turns", min_value=1)
        if not isinstance(allow_read_file, bool):
            raise ValueError(
                f"allow_read_file must be a bool, got {type(allow_read_file).__name__}."
            )
        if self._provider is None:
            raise RuntimeError("AgentRuntime does not hold a provider for /btw sessions.")

        # Read atomically from disk without consuming FileTranscriptStore sync state;
        # corrupt transcripts fail fast rather than silently seeding an empty session.
        raw_items = read_transcript_items(self.session_dir)
        boundaries = find_safe_turn_boundaries(raw_items)
        safe_items = raw_items[: boundaries[-1]]
        snapshot, _ = repair_orphan_tool_calls(safe_items)

        temp_dir = tempfile.TemporaryDirectory(prefix="lingagent-btw-")
        try:
            btw_output_dir = Path(temp_dir.name).resolve(strict=False)
            workdir = (self._workdir if self._workdir is not None else self.policy.workdir).resolve(
                strict=False
            )
            main_output_dir = self.output_dir.resolve(strict=False)
            btw_policy = PathPolicy(
                workdir=workdir,
                allowed_read_roots=(workdir, btw_output_dir, main_output_dir),
                allowed_write_roots=(),
                allowed_write_files=frozenset(),
                allow_outside_workdir=False,
            )
            enabled_tools = ["read_file"] if allow_read_file else []
            btw_profile = Profile(
                name="btw",
                prompt_name="btw.md",
                enabled_tools=enabled_tools,
                context_strategy="pass_through",
                expose_transcript_path=False,
                enable_status_line=False,
                max_turns=eff_max_turns,
                tool_output_max_chars=self.profile.tool_output_max_chars,
                allow_outside_workdir=False,
                bash_max_timeout_s=None,
            )
            btw_tools = ToolRegistry([ReadFileTool()] if allow_read_file else ())
            btw_tool_ctx = ToolContext(
                workdir=workdir,
                policy=btw_policy,
                output_dir=btw_output_dir,
                api_key_env=self._api_key_env,
                tool_output_max_chars=btw_profile.tool_output_max_chars,
            )
            store = InMemoryTranscriptStore()
            store.apply_replacement(snapshot)
            store.commit_good()
            system_prompt = load_prompt(btw_profile.prompt_name)
            btw_agent = AgentLoop(
                provider=self._provider,
                tools=btw_tools,
                tool_ctx=btw_tool_ctx,
                profile=btw_profile,
                system_prompt=system_prompt,
                store=store,
                strategy=None,
                trace=None,
                on_event=on_event,
                context_window=self._context_window,
            )
            return BtwSession(
                agent=btw_agent,
                temp_dir=temp_dir,
                output_dir=btw_output_dir,
                policy=btw_policy,
                snapshot_length=len(snapshot),
            )
        except BaseException:
            temp_dir.cleanup()
            raise

    def close(self) -> None:
        """Release resources registered during runtime assembly (e.g. HTTP pools)."""
        self._stack.close()

    def __enter__(self) -> AgentRuntime:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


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


def _validate_config_mapping(
    raw: Mapping[str, Any],
    *,
    source: str,
    ignore_none: bool = False,
) -> dict[str, Any]:
    """Strictly validate a configuration mapping against the allowed key whitelist."""
    if "api_key" in raw and raw["api_key"] is not None:
        raise ConfigError(
            f"{source}: plaintext 'api_key' is forbidden in TOML; configure 'api_key_env' instead."
        )

    unknown = sorted(set(raw) - _ALLOWED_TOP_LEVEL_KEYS)
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_TOP_LEVEL_KEYS))
        raise ConfigError(
            f"{source}: unknown configuration key(s): {', '.join(unknown)}. Allowed keys: {allowed}"
        )

    parsed: dict[str, Any] = {}
    for key in _STRING_CONFIG_KEYS:
        if key in raw:
            val = raw[key]
            if ignore_none and val is None:
                continue
            parsed[key] = _require_nonempty_str(val, key, source=source)

    for bool_key in ("allow_outside_workdir", "stream"):
        if bool_key in raw:
            val = raw[bool_key]
            if ignore_none and val is None:
                continue
            parsed[bool_key] = _require_bool(val, bool_key, source=source)

    if "redact_env_keys" in raw and not (ignore_none and raw["redact_env_keys"] is None):
        val = raw["redact_env_keys"]
        # Python callers may pass tuples via overrides; TOML arrays arrive as lists.
        if not isinstance(val, (list, tuple)):
            raise ConfigError(f"{source}: 'redact_env_keys' must be a list of strings")
        parsed["redact_env_keys"] = tuple(
            _require_nonempty_str(item, f"redact_env_keys[{i}]", source=source)
            for i, item in enumerate(val)
        )

    try:
        if "timeout_s" in raw and not (ignore_none and raw["timeout_s"] is None):
            timeout_s = require_finite_float(raw["timeout_s"], "timeout_s")
            if timeout_s <= 0:
                raise ValueError(f"timeout_s must be > 0, got {raw['timeout_s']!r}")
            parsed["timeout_s"] = timeout_s
        if "max_turns" in raw and not (ignore_none and raw["max_turns"] is None):
            parsed["max_turns"] = require_int(raw["max_turns"], "max_turns", min_value=1)
        if "context_window" in raw and not (ignore_none and raw["context_window"] is None):
            parsed["context_window"] = require_int(
                raw["context_window"], "context_window", min_value=1
            )
        if "tool_output_max_chars" in raw and not (
            ignore_none and raw["tool_output_max_chars"] is None
        ):
            parsed["tool_output_max_chars"] = require_int(
                raw["tool_output_max_chars"],
                "tool_output_max_chars",
                min_value=MIN_TOOL_OUTPUT_MAX_CHARS,
            )
        if "bash_max_timeout_s" in raw and not (ignore_none and raw["bash_max_timeout_s"] is None):
            parsed["bash_max_timeout_s"] = require_int(
                raw["bash_max_timeout_s"], "bash_max_timeout_s", min_value=1
            )
    except ValueError as exc:
        raise ConfigError(f"{source}: {exc}") from exc

    return parsed


def load_toml_config(path: Path) -> dict[str, Any]:
    """Load and validate a lingagent TOML configuration file."""
    source = str(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{source}: failed to parse TOML configuration: {exc}") from exc
    return _validate_config_mapping(data, source=source, ignore_none=False)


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


def _extract_env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    mapping = {
        "LINGAGENT_PROVIDER": "provider",
        "LINGAGENT_MODEL": "model",
        "LINGAGENT_BASE_URL": "base_url",
        "LINGAGENT_API_KEY_ENV": "api_key_env",
        "LINGAGENT_VENDOR": "vendor",
        "LINGAGENT_THINKING_EFFORT": "thinking_effort",
        "LINGAGENT_PERMISSION_MODE": "permission_mode",
    }
    overrides: dict[str, Any] = {}
    for env_key, cfg_key in mapping.items():
        val = env.get(env_key)
        if val is not None:
            stripped = val.strip()
            if stripped:
                overrides[cfg_key] = stripped
    return overrides


def _resolve_optional_dir_arg(
    raw_value: str | Path,
    *,
    flag_name: str,
    base_cwd: Path,
) -> Path:
    if isinstance(raw_value, Path):
        text = str(raw_value)
    elif isinstance(raw_value, str):
        text = raw_value
    else:
        raise ConfigError(f"Runtime: '{flag_name}' must be a path or non-empty string")
    cleaned = _require_nonempty_str(text, flag_name, source="Runtime")
    return resolve_path(cleaned, base_cwd)


def resolve_runtime_config(
    *,
    workdir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    cwd: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    session_dir: str | Path | None = None,
    resume: str | Path | None = None,
    trace_dir: str | Path | None = None,
) -> RuntimeConfig:
    """Merge defaults < user TOML < project TOML < env < explicit overrides."""
    eff_env: Mapping[str, str] = os.environ if env is None else env
    eff_home = Path.home() if home is None else home
    base_cwd = (Path.cwd() if cwd is None else cwd).resolve(strict=False)

    resolved_workdir = (
        _resolve_optional_dir_arg(workdir, flag_name="--workdir", base_cwd=base_cwd)
        if workdir is not None
        else base_cwd
    )
    if not resolved_workdir.exists() or not resolved_workdir.is_dir():
        raise ConfigError(f"workdir does not exist or is not a directory: {resolved_workdir}")

    if resume is not None and session_dir is not None:
        raise ConfigError("--resume and --session-dir are mutually exclusive.")

    is_resume = resume is not None
    resolved_session_dir: Path | None = None
    if resume is not None:
        resolved_session_dir = _resolve_optional_dir_arg(
            resume, flag_name="--resume", base_cwd=base_cwd
        )
        if (
            not resolved_session_dir.is_dir()
            or not (resolved_session_dir / "transcript.json").is_file()
        ):
            raise ConfigError(
                f"Cannot resume session: {resolved_session_dir / 'transcript.json'} does not exist."
            )
    elif session_dir is not None:
        resolved_session_dir = _resolve_optional_dir_arg(
            session_dir, flag_name="--session-dir", base_cwd=base_cwd
        )

    resolved_trace_dir: Path | None = (
        _resolve_optional_dir_arg(trace_dir, flag_name="--trace-dir", base_cwd=base_cwd)
        if trace_dir is not None
        else None
    )

    # Do NOT prefill profile/provider-dependent defaults (api_key_env, context_strategy,
    # bash_max_timeout_s) before merging so lower-layer presets never shadow explicit overrides
    # or get misattributed across profiles/providers.
    merged: dict[str, Any] = {
        "profile": "assisted",
        "provider": "openai",
        "model": None,
        "base_url": None,
        "vendor": None,
        "timeout_s": 120.0,
        "max_turns": 100,
        "context_window": None,
        "tool_output_max_chars": 40_000,
        "allow_outside_workdir": False,
        "stream": True,
        "thinking_effort": "off",
        "permission_mode": "auto",
    }

    user_toml = _find_user_config_path(eff_home)
    if user_toml is not None:
        merged.update(load_toml_config(user_toml))

    project_toml = resolved_workdir / "lingagent.toml"
    if project_toml.is_file():
        merged.update(load_toml_config(project_toml))

    merged.update(_extract_env_overrides(eff_env))
    if overrides is not None:
        merged.update(_validate_config_mapping(overrides, source="overrides", ignore_none=True))

    profile_name = str(merged["profile"])
    if profile_name not in _SUPPORTED_PROFILES:
        supported = ", ".join(sorted(_SUPPORTED_PROFILES))
        raise ConfigError(f"Unsupported profile '{profile_name}'. Supported profiles: {supported}")
    preset = _PROFILE_PRESETS[profile_name]

    thinking_effort = str(merged["thinking_effort"])
    if thinking_effort not in _THINKING_EFFORT_LEVELS:
        levels = ", ".join(_THINKING_EFFORT_LEVELS)
        raise ConfigError(
            f"Unsupported thinking_effort '{thinking_effort}'. Supported levels: {levels}"
        )

    permission_mode = str(merged["permission_mode"])
    if permission_mode not in _PERMISSION_MODES:
        modes = ", ".join(_PERMISSION_MODES)
        raise ConfigError(
            f"Unsupported permission_mode '{permission_mode}'. Supported modes: {modes}"
        )

    bash_max_timeout_s = (
        merged["bash_max_timeout_s"]
        if "bash_max_timeout_s" in merged
        else preset.default_bash_max_timeout_s
    )
    context_strategy = (
        str(merged["context_strategy"]) if "context_strategy" in merged else preset.context_strategy
    )

    model = merged["model"]
    if not model:
        raise ConfigError(
            "No model configured. Pass --model, set LINGAGENT_MODEL, or set 'model' in "
            "lingagent.toml."
        )

    provider_name = str(merged["provider"])
    api_key_env = (
        str(merged["api_key_env"])
        if "api_key_env" in merged
        else ("ANTHROPIC_API_KEY" if provider_name == "anthropic" else "OPENAI_API_KEY")
    )

    base_url: str | None = merged["base_url"]
    if provider_name == "openai-compatible" and not base_url:
        raise ConfigError(
            "Provider 'openai-compatible' requires 'base_url' (--base-url, LINGAGENT_BASE_URL, "
            "or 'base_url' in lingagent.toml)."
        )
    if base_url is not None and not base_url.startswith(("http://", "https://")):
        raise ConfigError(f"base_url must start with http:// or https://, got {base_url!r}")

    return RuntimeConfig(
        profile=profile_name,
        provider=provider_name,
        model=str(model),
        base_url=base_url,
        api_key_env=api_key_env,
        vendor=merged["vendor"],
        timeout_s=float(merged["timeout_s"]),
        max_turns=int(merged["max_turns"]),
        context_window=merged["context_window"],
        tool_output_max_chars=int(merged["tool_output_max_chars"]),
        bash_max_timeout_s=bash_max_timeout_s,
        allow_outside_workdir=bool(merged["allow_outside_workdir"]),
        workdir=resolved_workdir,
        session_dir=resolved_session_dir,
        resume=is_resume,
        trace_dir=resolved_trace_dir,
        stream=bool(merged["stream"]),
        context_strategy=context_strategy,
        redact_env_keys=tuple(merged.get("redact_env_keys", ())),
        thinking_effort=thinking_effort,
        permission_mode=permission_mode,
    )


def _build_tool_registry(
    profile: Profile,
    shell_backend_factory: Callable[[], ShellBackend],
    hooks: Sequence[ToolHook] = (),
    redact_env_keys: Sequence[str] = (),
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
                    redact_env_keys=redact_env_keys,
                )
            )
        else:
            raise ConfigError(f"Unsupported tool in profile: {tool_name!r}")
    try:
        return ToolRegistry(built, hooks=hooks)
    except ValueError as exc:
        raise ConfigError(f"Invalid enabled_tools configuration: {exc}") from exc


def create_runtime(
    config: RuntimeConfig,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
    on_trace_warning: Callable[[str], None] | None = None,
    provider_registry: ProviderRegistry | None = None,
    strategy_registry: ContextStrategyRegistry | None = None,
    tool_hooks: Sequence[ToolHook] | None = None,
    shell_backend_factory: Callable[[], ShellBackend] | None = None,
) -> AgentRuntime:
    """Validate layout and assemble Profile, tools, store, strategy, trace, and AgentLoop."""
    eff_env: Mapping[str, str] = os.environ if env is None else env
    eff_home = (Path.home() if home is None else home).resolve(strict=False)
    eff_registry = default_provider_registry() if provider_registry is None else provider_registry
    eff_strategy_registry = (
        default_context_strategy_registry() if strategy_registry is None else strategy_registry
    )
    eff_shell_factory = (
        create_shell_backend if shell_backend_factory is None else shell_backend_factory
    )

    if config.profile not in _SUPPORTED_PROFILES:
        supported = ", ".join(sorted(_SUPPORTED_PROFILES))
        raise ConfigError(
            f"Unsupported profile '{config.profile}'. Supported profiles: {supported}"
        )

    if config.provider not in eff_registry.names():
        available = ", ".join(eff_registry.names()) or "(none)"
        raise ConfigError(
            f"Unknown provider '{config.provider}'. Available providers: {available}."
        )

    if config.provider == "openai-compatible" and not config.base_url:
        raise ConfigError(
            "Provider 'openai-compatible' requires 'base_url' (--base-url, LINGAGENT_BASE_URL, "
            "or 'base_url' in lingagent.toml)."
        )
    if config.base_url is not None and not config.base_url.startswith(("http://", "https://")):
        raise ConfigError(f"base_url must start with http:// or https://, got {config.base_url!r}")

    api_key = eff_env.get(config.api_key_env, "").strip()
    if not api_key:
        raise ConfigError(
            f"Missing API key: environment variable '{config.api_key_env}' is not set or empty."
        )

    workdir = config.workdir.resolve(strict=False)
    if not workdir.exists() or not workdir.is_dir():
        raise ConfigError(f"workdir does not exist or is not a directory: {workdir}")

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    rand_suffix = uuid4().hex[:8]
    if config.resume:
        if config.session_dir is None:
            raise ConfigError(
                "Cannot resume session: session_dir must be provided when resume=True."
            )
        session_dir = config.session_dir.resolve(strict=False)
        if not session_dir.is_dir() or not (session_dir / "transcript.json").is_file():
            raise ConfigError(
                f"Cannot resume session: {session_dir / 'transcript.json'} does not exist."
            )
    elif config.session_dir is not None:
        session_dir = config.session_dir.resolve(strict=False)
    else:
        session_dir = (eff_home / ".lingagent" / "sessions" / f"{stamp}-{rand_suffix}").resolve(
            strict=False
        )
    output_dir = (session_dir / "log" / "outputs").resolve(strict=False)

    if config.trace_dir is not None:
        trace_dir = config.trace_dir.resolve(strict=False)
    else:
        session_id = session_dir.name or "session"
        if config.resume:
            trace_dir = (
                eff_home / ".lingagent" / "traces" / f"{session_id}-resume-{stamp}-{rand_suffix}"
            ).resolve(strict=False)
        else:
            trace_dir = (eff_home / ".lingagent" / "traces" / session_id).resolve(strict=False)

    preset = _PROFILE_PRESETS[config.profile]
    strategy_name = (
        config.context_strategy if config.context_strategy is not None else preset.context_strategy
    )
    try:
        profile = Profile(
            name=config.profile,
            prompt_name=preset.prompt_name,
            enabled_tools=list(preset.enabled_tools),
            context_strategy=strategy_name,
            expose_transcript_path=preset.expose_transcript_path,
            enable_status_line=preset.enable_status_line,
            max_turns=config.max_turns,
            tool_output_max_chars=config.tool_output_max_chars,
            allow_outside_workdir=config.allow_outside_workdir,
            bash_max_timeout_s=config.bash_max_timeout_s,
        )
    except ValueError as exc:
        raise ConfigError(f"Invalid profile configuration: {exc}") from exc

    try:
        policy = PathPolicy.from_dirs(
            workdir,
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
        ("workdir", workdir),
        ("session_dir", session_dir),
        ("output_dir", output_dir),
    ):
        if paths_overlap(trace_dir, other):
            raise ConfigError(
                f"trace_dir ({trace_dir}) must be physically isolated from {label} ({other}). "
                "Pass --trace-dir outside workdir and session_dir."
            )

    if session_dir.exists() and not session_dir.is_dir():
        raise ConfigError(f"session_dir must be a directory, not a file: {session_dir}")
    if trace_dir.exists() and not trace_dir.is_dir():
        raise ConfigError(f"trace_dir must be a directory, not a file: {trace_dir}")

    try:
        strategy = eff_strategy_registry.create(profile.context_strategy, output_dir=output_dir)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"Unsupported context_strategy: {exc}") from exc

    tools = _build_tool_registry(
        profile,
        eff_shell_factory,
        hooks=tool_hooks or (),
        redact_env_keys=config.redact_env_keys,
    )
    tool_ctx = ToolContext(
        workdir=workdir,
        policy=policy,
        output_dir=output_dir,
        api_key_env=config.api_key_env,
        tool_output_max_chars=profile.tool_output_max_chars,
    )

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
        "stream": config.stream,
    }
    if config.base_url is not None:
        provider_kwargs["base_url"] = config.base_url
    if config.vendor is not None:
        provider_kwargs["vendor"] = config.vendor
    # Only pass non-default effort so third-party providers without the kwarg
    # keep assembling unchanged; explicit effort on them fails fast below.
    if config.thinking_effort != "off":
        provider_kwargs["thinking_effort"] = config.thinking_effort

    stack = contextlib.ExitStack()
    try:
        try:
            provider = eff_registry.create(config.provider, **provider_kwargs)
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"Failed to initialize provider '{config.provider}': {exc}") from exc
        close_fn = getattr(provider, "close", None)
        if callable(close_fn):
            stack.callback(close_fn)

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
            on_warning=on_trace_warning,
        )

        try:
            agent = AgentLoop(
                provider=provider,
                tools=tools,
                tool_ctx=tool_ctx,
                profile=profile,
                system_prompt=system_prompt,
                store=store,
                strategy=strategy,
                trace=trace_sink,
                on_event=on_event,
                context_window=config.context_window,
            )
        except ValueError as exc:
            raise ConfigError(f"Invalid runtime configuration: {exc}") from exc
    except BaseException:
        stack.close()
        raise

    checkpoint_store = CheckpointStore(session_dir)
    git_shadow = GitShadowStore(workdir, session_dir=session_dir)

    return AgentRuntime(
        agent=agent,
        session_dir=session_dir,
        output_dir=output_dir,
        trace_dir=trace_dir,
        profile=profile,
        policy=policy,
        _stack=stack,
        _provider=provider,
        _workdir=workdir,
        _api_key_env=config.api_key_env,
        _context_window=config.context_window,
        _tool_ctx=tool_ctx,
        _checkpoint_store=checkpoint_store,
        _git_shadow=git_shadow,
    )


def _new_session_dir(home: Path) -> Path:
    """Generate a unique timestamped session directory under ~/.lingagent/sessions."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return home / ".lingagent" / "sessions" / f"{stamp}-{uuid4().hex[:8]}"


def resolve_session_target(
    raw_target: str,
    *,
    home: Path,
    workdir: Path,
    trace_dir: Path | None,
) -> Path:
    """Resolve /clone or /fork target relative to ~/.lingagent/sessions and block overlaps."""
    sessions_root = home / ".lingagent" / "sessions"
    target_dir = resolve_path(raw_target, sessions_root) if raw_target else _new_session_dir(home)
    if paths_overlap(target_dir, workdir):
        raise ValueError(
            f"Target session directory ({target_dir.as_posix()}) must not overlap "
            f"workdir ({workdir.as_posix()})."
        )
    if trace_dir is not None and paths_overlap(target_dir, trace_dir):
        raise ValueError(
            f"Target session directory ({target_dir.as_posix()}) must not overlap "
            f"trace_dir ({trace_dir.as_posix()})."
        )
    return target_dir


def summarize_fork_boundary(items: Sequence[dict[str, Any]], cut_idx: int) -> str:
    """Format a concise one-line preview for a safe fork boundary index."""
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
