"""Built-in bash tool: OS-aware description and restrained exit-code semantics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from lingagent.core.protocols import ShellBackend, ToolContext
from lingagent.core.types import CancelledError, ToolResult, require_int

_DEFAULT_TIMEOUT_S = 120
_DEFAULT_MAX_TIMEOUT_S = 600

_POSIX_DESCRIPTION = (
    "Run a bash command on Linux/macOS (/bin/bash -lc). stdout and stderr are captured "
    "to a file; oversized output is truncated in the middle with the full path preserved. "
    "Detached background tasks are allowed when needed, e.g. `nohup CMD > LOG 2>&1 &`. "
    "Non-zero exit codes are reported as errors without special-casing (grep exit 1 included)."
)

_WINDOWS_DESCRIPTION = (
    "Run a command in Git Bash on Windows (bash -c). stdout and stderr are captured to a "
    "file; oversized output is truncated in the middle with the full path preserved. "
    "Avoid detached background processes that outlive this call. To test a local service, "
    "start, probe and stop it within a single command, e.g. "
    "`server & PID=$!; trap 'kill $PID 2>/dev/null' EXIT; sleep 1; curl -s localhost:8000`. "
    "On timeout or cancellation the whole process tree is force-killed, so EXIT traps "
    "may not get a chance to run. "
    "Non-zero exit codes are reported as errors without special-casing (grep exit 1 included)."
)


class BashTool:
    """Thin tool wrapper over ShellBackend; description adapts to the current OS."""

    name = "bash"
    max_output_chars: int | None = None

    def __init__(
        self,
        backend: ShellBackend,
        *,
        default_timeout_s: int = _DEFAULT_TIMEOUT_S,
        max_timeout_s: int | None = _DEFAULT_MAX_TIMEOUT_S,
        redact_env_keys: Iterable[str] = (),
    ) -> None:
        default_timeout_s = require_int(default_timeout_s, "default_timeout_s", min_value=1)
        if max_timeout_s is not None:
            max_timeout_s = require_int(max_timeout_s, "max_timeout_s", min_value=1)
            if default_timeout_s > max_timeout_s:
                raise ValueError(
                    f"default_timeout_s ({default_timeout_s}) must be <= max_timeout_s "
                    f"({max_timeout_s})"
                )

        self._backend = backend
        self._default_timeout_s = default_timeout_s
        self._max_timeout_s = max_timeout_s
        # Public SDK entry: a bare str is an Iterable[str] of characters, which
        # would silently shred the key into single letters and disable redaction.
        if isinstance(redact_env_keys, (str, bytes)):
            raise ValueError("redact_env_keys must be an iterable of strings, not a string")
        keys: list[str] = []
        for i, item in enumerate(redact_env_keys):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"redact_env_keys[{i}] must be a non-empty string")
            keys.append(item.strip())
        # Additive on top of the built-in redaction list.
        self._redact_env_keys = frozenset(keys)
        self.description = (
            _WINDOWS_DESCRIPTION if backend.os_name == "windows" else _POSIX_DESCRIPTION
        )
        timeout_desc = (
            f"Timeout in seconds (default {default_timeout_s}, max {max_timeout_s})."
            if max_timeout_s is not None
            else f"Timeout in seconds (default {default_timeout_s})."
        )
        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run."},
                "timeout_s": {"type": "integer", "description": timeout_desc},
            },
            "required": ["command"],
        }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        timeout_s = args.get("timeout_s", self._default_timeout_s)
        if self._max_timeout_s is not None:
            if not 1 <= timeout_s <= self._max_timeout_s:
                return ToolResult(
                    content=f"timeout_s must be between 1 and {self._max_timeout_s} seconds.",
                    is_error=True,
                )
        elif timeout_s < 1:
            return ToolResult(
                content="timeout_s must be at least 1 second.",
                is_error=True,
            )
        output_file = ctx.next_output_path()
        redact = set(self._redact_env_keys)
        if ctx.api_key_env:
            redact.add(ctx.api_key_env)
        result = self._backend.run(
            args["command"],
            cwd=ctx.workdir,
            output_file=output_file,
            timeout_s=timeout_s,
            cancel=ctx.cancel,
            redact_env_keys=redact or None,
        )
        if result.cancelled:
            raise CancelledError("bash command cancelled")
        content = result.output_preview
        if result.output_limit_exceeded:
            # Distinct from timeout: telling the model to raise timeout_s would
            # just let it fill the disk again.
            content += (
                f"\nCommand output exceeded the size limit (wrote {result.total_bytes} bytes); "
                "the process tree was killed. Narrow the output, e.g. pipe to head or tail."
            )
            return ToolResult(content=content, is_error=True, output_file=output_file)
        if result.timed_out:
            content += f"\nCommand timed out after {timeout_s}s; the process tree was killed."
            return ToolResult(content=content, is_error=True, output_file=output_file)
        if result.exit_code != 0:
            # Deliberately no heuristics: grep exit 1 is an error like any other.
            content += f"\nCommand exited with code {result.exit_code}"
            return ToolResult(content=content, is_error=True, output_file=output_file)
        return ToolResult(content=content, output_file=output_file)
