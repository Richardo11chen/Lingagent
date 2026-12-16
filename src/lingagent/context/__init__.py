"""Dual-mode context storage, compaction strategies, and session cloning/forking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from lingagent.context.checkpoint import CheckpointRecord, CheckpointStore
from lingagent.context.compaction import (
    BatchThresholdStrategy,
    PassThroughStrategy,
    estimate_message_tokens,
    estimate_messages_tokens,
)
from lingagent.context.store import (
    FileTranscriptStore,
    clone_session,
    find_safe_turn_boundaries,
    fork_session,
    read_transcript_items,
    repair_orphan_tool_calls,
)
from lingagent.core.protocols import ContextStrategy

__all__ = [
    "BatchThresholdStrategy",
    "CheckpointRecord",
    "CheckpointStore",
    "ContextStrategyRegistry",
    "FileTranscriptStore",
    "PassThroughStrategy",
    "clone_session",
    "default_context_strategy_registry",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "find_safe_turn_boundaries",
    "fork_session",
    "read_transcript_items",
    "repair_orphan_tool_calls",
]


class ContextStrategyRegistry:
    """Name-to-factory registry owned by the composition root.

    Deliberately instance-level: no module-global registry, so multiple agent
    sessions in one process never share mutable strategy state.
    """

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., ContextStrategy]] = {}

    def register(self, name: str, factory: Callable[..., ContextStrategy]) -> None:
        """Register a strategy factory; duplicate names fail fast."""
        if name in self._factories:
            raise ValueError(f"Duplicate context strategy name: {name}")
        self._factories[name] = factory

    def create(self, name: str, /, **kwargs: Any) -> ContextStrategy:
        """Instantiate a registered strategy; unknown names fail fast.

        The registry name is positional-only so kwargs can carry a strategy
        kwarg also called ``name`` without a clash.
        """
        factory = self._factories.get(name)
        if factory is None:
            available = ", ".join(sorted(self._factories)) or "(none)"
            raise ValueError(
                f"Unknown context strategy '{name}'. Registered strategies: {available}."
            )
        return factory(**kwargs)

    def names(self) -> list[str]:
        """Return registered strategy names in sorted order."""
        return sorted(self._factories)


def default_context_strategy_registry() -> ContextStrategyRegistry:
    """Build a fresh registry with the built-in presets (pass_through / batch_threshold)."""
    registry = ContextStrategyRegistry()
    registry.register("pass_through", PassThroughStrategy)
    registry.register("batch_threshold", BatchThresholdStrategy)
    return registry
