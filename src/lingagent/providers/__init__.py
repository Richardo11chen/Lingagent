"""Provider extension axis: instance-level registry and built-in adapters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from lingagent.core.protocols import Provider
from lingagent.providers.anthropic import AnthropicProvider
from lingagent.providers.openai_chat import OpenAIChatProvider

__all__ = [
    "AnthropicProvider",
    "OpenAIChatProvider",
    "ProviderRegistry",
    "default_provider_registry",
]


class ProviderRegistry:
    """Name-to-factory registry owned by the composition root.

    Deliberately instance-level: no module-global registry, so multiple agent
    sessions in one process never share mutable provider state.
    """

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., Provider]] = {}

    def register(self, name: str, factory: Callable[..., Provider]) -> None:
        """Register a provider factory; duplicate names fail fast."""
        if name in self._factories:
            raise ValueError(f"Duplicate provider name: {name}")
        self._factories[name] = factory

    def create(self, name: str, /, **kwargs: Any) -> Provider:
        """Instantiate a registered provider; unknown names fail fast.

        The registry name is positional-only so kwargs can carry a provider
        kwarg also called ``name`` (e.g. overriding a preset's display name).
        """
        factory = self._factories.get(name)
        if factory is None:
            available = ", ".join(sorted(self._factories)) or "(none)"
            raise ValueError(f"Unknown provider '{name}'. Registered providers: {available}.")
        return factory(**kwargs)

    def names(self) -> list[str]:
        """Return registered provider names in sorted order."""
        return sorted(self._factories)


def default_provider_registry() -> ProviderRegistry:
    """Build a fresh registry with the built-in presets (openai / openai-compatible / anthropic)."""
    registry = ProviderRegistry()
    registry.register("openai", OpenAIChatProvider)
    registry.register(
        "openai-compatible",
        # Dict merge lets callers override the preset name without a kwarg clash.
        lambda **kwargs: OpenAIChatProvider(**{"name": "openai-compatible", **kwargs}),
    )
    registry.register("anthropic", AnthropicProvider)
    return registry
