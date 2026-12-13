"""Built-in bash tool: OS-aware description and restrained exit-code semantics."""

from __future__ import annotations

from typing import Any

from lingagent.core.protocols import ShellBackend, ToolContext
from lingagent.core.types import CancelledError, ToolResult

_DEFAULT_TIMEOUT_S = 120
_MAX_TIMEOUT_S = 600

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
    "Non-zero exit codes are reported as errors without special-casing (grep exit 1 included)."
)


class BashTool:
    """Thin tool wrapper over ShellBackend; description adapts to the current OS."""

    name = "bash"
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The bash command to run."},
            "timeout_s": {
                "type": "integer",
                "description": (
                    f"Timeout in seconds (default {_DEFAULT_TIMEOUT_S}, "
                    f"max {_MAX_TIMEOUT_S})."
                ),
            },
        },
        "required": ["command"],
    }
    max_output_chars: int | None = None

    def __init__(self, backend: ShellBackend) -> None:
        self._backend = backend
        self.description = (
            _WINDOWS_DESCRIPTION if backend.os_name == "windows" else _POSIX_DESCRIPTION
        )

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        timeout_s = args.get("timeout_s", _DEFAULT_TIMEOUT_S)
        if not 1 <= timeout_s <= _MAX_TIMEOUT_S:
            return ToolResult(
                content=f"timeout_s must be between 1 and {_MAX_TIMEOUT_S} seconds.",
                is_error=True,
            )
        output_file = ctx.next_output_path()
        redact = {ctx.api_key_env} if ctx.api_key_env else None
        result = self._backend.run(
            args["command"],
            cwd=ctx.workdir,
            output_file=output_file,
            timeout_s=timeout_s,
            cancel=ctx.cancel,
            redact_env_keys=redact,
        )
        if result.cancelled:
            raise CancelledError("bash command cancelled")
        content = result.output_preview
        if result.timed_out:
            content += f"\nCommand timed out after {timeout_s}s; the process tree was killed."
            return ToolResult(content=content, is_error=True, output_file=output_file)
        if result.exit_code != 0:
            # Deliberately no heuristics: grep exit 1 is an error like any other.
            content += f"\nCommand exited with code {result.exit_code}"
            return ToolResult(content=content, is_error=True, output_file=output_file)
        return ToolResult(content=content, output_file=output_file)
