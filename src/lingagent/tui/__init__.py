"""Textual TUI entry point; textual itself stays optional via lazy imports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from lingagent.core.protocols import ShellBackend
from lingagent.providers import ProviderRegistry
from lingagent.runtime import RuntimeConfig

__all__ = ["run_tui"]


def run_tui(
    config: RuntimeConfig,
    *,
    show_thinking: bool = False,
    env: Mapping[str, str],
    home: Path,
    provider_registry: ProviderRegistry | None = None,
    shell_backend_factory: Callable[[], ShellBackend] | None = None,
) -> int:
    """Run the interactive TUI against one runtime; returns the process exit code."""
    from lingagent.tui.app import run_tui_app

    return run_tui_app(
        config,
        show_thinking=show_thinking,
        env=env,
        home=home,
        provider_registry=provider_registry,
        shell_backend_factory=shell_backend_factory,
    )
