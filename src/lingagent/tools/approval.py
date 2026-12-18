"""Interactive approval ToolHook implementing the permission gating modes (issue #60).

Decision matrix: turbo allows everything; auto allows read-only tools and asks
for every other tool (unknown tools are fail-safe treated as risky);
request-review asks for every tool. Terminal I/O lives in the injected confirm
callback (cli/tui adapter layer), never in this hook, so the decision logic is
fully offline-testable. Static baseline guardrails (arg validation, env
redaction, path whitelists, output truncation) live outside the hook in
ToolRegistry.dispatch and are never bypassed in any mode.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from lingagent.core.protocols import ToolContext
from lingagent.core.types import HookDecision, ToolResult

Approval = Literal["approve", "deny", "always"]
ConfirmFn = Callable[[str, dict[str, Any]], Approval]

_PERMISSION_MODES: frozenset[str] = frozenset({"request-review", "auto", "turbo"})
_READ_ONLY_TOOLS: frozenset[str] = frozenset({"read_file"})


def _validate_permission_mode(mode: str) -> str:
    """Validate a neutral permission mode; invalid values raise ValueError."""
    if mode not in _PERMISSION_MODES:
        allowed = ", ".join(sorted(_PERMISSION_MODES))
        raise ValueError(f"permission_mode must be one of {{{allowed}}}, got {mode!r}")
    return mode


class ApprovalHook:
    """ToolHook gating tool execution behind request-review / auto / turbo.

    The session allowlist remembers tools answered with 'always' (per tool
    name, in-memory only; a new instance starts empty). A deny decision becomes
    error text fed back to the model via the existing dispatch denial path.
    CancelledError raised by the confirm callback (Ctrl+C) propagates untouched
    and cancels the whole run.
    """

    def __init__(self, *, mode: str = "auto", confirm: ConfirmFn | None = None) -> None:
        self._mode = _validate_permission_mode(mode)
        self._confirm = confirm
        self._session_allowed: set[str] = set()

    @property
    def mode(self) -> str:
        """Current permission mode."""
        return self._mode

    def set_mode(self, mode: str) -> None:
        """Switch permission mode; takes effect on the next tool dispatch.

        Thread contract: a plain attribute assignment (atomic under the GIL),
        so a UI thread may call this while a worker thread is inside
        before_tool(); the in-flight decision keeps its original mode. Invalid
        modes raise ValueError without changing the current state.
        """
        validated = _validate_permission_mode(mode)
        self._mode = validated

    def before_tool(self, name: str, args: dict[str, Any], ctx: ToolContext) -> HookDecision:
        mode = self._mode
        if mode == "turbo":
            return HookDecision()
        if mode == "auto" and name in _READ_ONLY_TOOLS:
            return HookDecision()
        if name in self._session_allowed:
            return HookDecision()
        if self._confirm is None:
            return HookDecision(
                allow=False,
                reason=(
                    f"permission mode '{mode}' requires approval for '{name}' but no "
                    "interactive terminal is available (headless). "
                    "Use --mode turbo for unattended runs."
                ),
            )
        answer = self._confirm(name, args)
        if answer == "always":
            self._session_allowed.add(name)
            return HookDecision()
        if answer == "approve":
            return HookDecision()
        return HookDecision(allow=False, reason="user denied this call at the approval prompt")

    def after_tool(
        self, name: str, args: dict[str, Any], result: ToolResult, ctx: ToolContext
    ) -> None:
        """No post-execution behavior."""
