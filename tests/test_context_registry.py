"""Instance-level ContextStrategyRegistry contract tests (Stage 4 Wave 1 line B1)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from lingagent.context import (
    BatchThresholdStrategy,
    ContextStrategyRegistry,
    PassThroughStrategy,
    default_context_strategy_registry,
)
from lingagent.core.protocols import ContextStrategy, Provider
from lingagent.core.types import CompactionResult


class _CustomStrategy:
    """Minimal custom strategy recording constructor kwargs for injection tests."""

    name = "custom"

    def __init__(self, *, marker: str = "default", name: str | None = None) -> None:
        self.marker = marker
        if name is not None:
            self.name = name

    def maybe_compact(
        self,
        items: list[dict[str, Any]],
        *,
        context_tokens: int,
        context_window: int | None,
        provider: Provider,
        force: bool = False,
        focus: str | None = None,
    ) -> CompactionResult | None:
        return None


def test_register_create_and_names_sorted() -> None:
    registry = ContextStrategyRegistry()
    registry.register("zeta", _CustomStrategy)
    registry.register("alpha", _CustomStrategy)
    assert registry.names() == ["alpha", "zeta"]
    strategy = registry.create("zeta", marker="injected")
    assert isinstance(strategy, _CustomStrategy)
    assert strategy.marker == "injected"


def test_duplicate_name_fail_fast() -> None:
    registry = ContextStrategyRegistry()
    registry.register("dup", _CustomStrategy)
    # A different factory makes an overwrite-then-raise regression observable.
    with pytest.raises(ValueError, match="Duplicate context strategy name: dup"):
        registry.register("dup", lambda **kwargs: _CustomStrategy(marker="usurper"))
    # The original factory stays intact after the rejected re-registration.
    assert registry.names() == ["dup"]
    strategy = registry.create("dup")
    assert isinstance(strategy, _CustomStrategy)
    assert strategy.marker == "default"


def test_unknown_name_fail_fast_lists_available() -> None:
    empty = ContextStrategyRegistry()
    with pytest.raises(ValueError, match=r"Unknown context strategy 'nope'.*\(none\)"):
        empty.create("nope")
    registry = ContextStrategyRegistry()
    registry.register("zeta", _CustomStrategy)
    registry.register("alpha", _CustomStrategy)
    with pytest.raises(ValueError, match="Registered strategies: alpha, zeta"):
        registry.create("nope")


def test_create_name_positional_only_allows_name_kwarg() -> None:
    registry = ContextStrategyRegistry()
    registry.register("custom", _CustomStrategy)
    # name is positional-only on create, so a strategy kwarg called name must not clash.
    strategy = registry.create("custom", name="override")
    assert isinstance(strategy, _CustomStrategy)
    assert strategy.name == "override"


def test_default_registry_presets() -> None:
    registry = default_context_strategy_registry()
    assert registry.names() == ["batch_threshold", "pass_through"]
    pass_through = registry.create("pass_through")
    assert isinstance(pass_through, PassThroughStrategy)
    assert isinstance(pass_through, ContextStrategy)
    batch = registry.create("batch_threshold", trigger_ratio=0.9)
    assert isinstance(batch, BatchThresholdStrategy)
    assert isinstance(batch, ContextStrategy)
    # kwargs must reach the constructor: default trigger_ratio is 0.80.
    assert batch._trigger_ratio == 0.9


def test_default_registry_fresh_instance_isolation() -> None:
    first = default_context_strategy_registry()
    second = default_context_strategy_registry()
    first.register("extra", _CustomStrategy)
    assert first.names() == ["batch_threshold", "extra", "pass_through"]
    # A second factory call must not share mutable registry state (constraint 9).
    assert second.names() == ["batch_threshold", "pass_through"]


def test_custom_strategy_zero_kernel_change() -> None:
    registry = default_context_strategy_registry()
    registry.register("custom", _CustomStrategy)
    strategy = registry.create("custom", marker="ab-experiment")
    assert isinstance(strategy, ContextStrategy)
    assert isinstance(strategy, _CustomStrategy)
    assert strategy.marker == "ab-experiment"
    assert (
        strategy.maybe_compact(
            [], context_tokens=0, context_window=None, provider=cast(Provider, None)
        )
        is None
    )


def test_create_propagates_constructor_fail_fast() -> None:
    registry = default_context_strategy_registry()
    # kwargs must reach the strategy constructor so its validation stays effective.
    with pytest.raises(ValueError, match="trigger_ratio"):
        registry.create("batch_threshold", trigger_ratio=0.0)
