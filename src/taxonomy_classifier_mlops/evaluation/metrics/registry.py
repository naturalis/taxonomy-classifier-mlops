"""Name→builder registry for evaluation metrics.

Each metric registers a builder under its configured name, so adding a metric is a new
module plus one ``@register_metric`` call — the factory never has to grow an ``if/elif``
branch (Open/Closed). ``MetricContext`` carries the shared construction inputs so builders
with different constructor needs share one call signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from . import Metric


@dataclass(frozen=True)
class MetricContext:
    """Construction inputs available to every metric builder."""

    taxonomic_levels: list[str]
    taxonomy_tree: dict[str, dict[str, str]]


MetricBuilder = Callable[["MetricContext"], "Metric"]

_REGISTRY: dict[str, MetricBuilder] = {}


def register_metric(name: str) -> Callable[[MetricBuilder], MetricBuilder]:
    """Register ``builder`` under ``name``; raises if the name is already taken."""

    def decorator(builder: MetricBuilder) -> MetricBuilder:
        if name in _REGISTRY:
            raise ValueError(f"Metric already registered: {name}")
        _REGISTRY[name] = builder
        return builder

    return decorator


def build_metric(name: str, context: MetricContext) -> "Metric":
    """Build the metric registered under ``name``; raises ``ValueError`` if unknown."""
    try:
        builder = _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported metric: {name}") from exc
    return builder(context)


def registered_metric_names() -> frozenset[str]:
    """All names with a registered builder."""
    return frozenset(_REGISTRY)
