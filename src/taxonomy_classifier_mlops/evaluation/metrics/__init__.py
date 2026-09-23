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
