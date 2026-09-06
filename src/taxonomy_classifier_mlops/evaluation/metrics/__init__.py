from collections.abc import Mapping
from typing import Protocol


class Metric(Protocol):
    @property
    def name(self) -> str: ...

    def update(
        self,
        pred: dict[str, str],
        truth: dict[str, str],
        conf: dict[str, float],
        known: dict[str, bool],
    ) -> None: ...

    def result(self) -> dict[str, float | int]: ...

    def comparable(self, result: Mapping[str, float | int]) -> dict[str, float]:
        """Project ``result()`` into comparable series for cross-run charts.

        Returns a flat mapping: an optional ``"headline"`` scalar (the number used to rank runs)
        and per-rank values keyed by rank name (``kingdom`` .. ``species``). The default opts a
        metric out of bar-chart comparison (for metrics that do not reduce to scalars, such as a
        reliability curve); such metrics are surfaced via record-level overlays instead.
        """
        return {}


from .biological_consistency import BiologicalConsistencyMetric  # noqa: E402
from .confidence_binning import ConfidenceBinningMetric  # noqa: E402
from .f1 import F1Metric  # noqa: E402
from .hierarchical_f1 import HierarchicalF1Metric  # noqa: E402
from .over_classification import OverClassificationMetric  # noqa: E402

__all__ = [
    "BiologicalConsistencyMetric",
    "ConfidenceBinningMetric",
    "F1Metric",
    "HierarchicalF1Metric",
    "OverClassificationMetric",
]
