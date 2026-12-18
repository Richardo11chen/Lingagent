"""Tool family extension axis: registry middleware and built-in tools."""

from __future__ import annotations

from lingagent.tools.approval import Approval, ApprovalHook, ConfirmFn
from lingagent.tools.bash import BashTool
from lingagent.tools.checkpoint import (
    GitCheckpointError,
    GitShadowStore,
    WorkspaceRestoreResult,
    WorkspaceSnapshot,
)
from lingagent.tools.fs import EditFileTool, ReadFileTool, WriteFileTool
from lingagent.tools.registry import ToolContext, ToolRegistry
from lingagent.tools.shell import (
    GitBashShellBackend,
    PosixShellBackend,
    ShellBackendError,
    create_shell_backend,
)

__all__ = [
    "Approval",
    "ApprovalHook",
    "BashTool",
    "ConfirmFn",
    "EditFileTool",
    "GitBashShellBackend",
    "GitCheckpointError",
    "GitShadowStore",
    "PosixShellBackend",
    "ReadFileTool",
    "ShellBackendError",
    "ToolContext",
    "ToolRegistry",
    "WorkspaceRestoreResult",
    "WorkspaceSnapshot",
    "WriteFileTool",
    "create_shell_backend",
]
