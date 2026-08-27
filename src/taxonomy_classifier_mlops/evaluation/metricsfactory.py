from taxonomy_classifier_mlops.evaluation.metrics import Metric
from taxonomy_classifier_mlops.evaluation.metrics.biological_consistency import (
    BiologicalConsistencyMetric,
)
from taxonomy_classifier_mlops.evaluation.metrics.confidence_binning import (
    ConfidenceBinningMetric,
)
from taxonomy_classifier_mlops.evaluation.metrics.f1 import F1Metric
from taxonomy_classifier_mlops.evaluation.metrics.hierarchical_f1 import (
    HierarchicalF1Metric,
)
from taxonomy_classifier_mlops.evaluation.metrics.over_classification import (
    OverClassificationMetric,
)
from taxonomy_classifier_mlops.pipelines.contracts import SUPPORTED_EVALUATION_METRICS


class MetricsFactory:
    """Factory to turn configured metric names into ready-to-use metric objects."""

    def __init__(
        self,
        taxonomic_levels: list[str],
        taxonomy_tree: dict[str, dict[str, str]],
    ):
        self.taxonomic_levels = taxonomic_levels
        self.taxonomy_tree = taxonomy_tree

    def create_metric(self, name: str) -> Metric:
        if name not in SUPPORTED_EVALUATION_METRICS:
            raise ValueError(f"Unsupported metric: {name}")

        if name == "f1":
            return F1Metric()
        elif name == "hierarchical_f1":
            return HierarchicalF1Metric()
        elif name == "biological_consistency":
            return BiologicalConsistencyMetric(taxonomy_tree=self.taxonomy_tree)
        elif name == "confidence_binning":
            return ConfidenceBinningMetric()
        elif name == "over_classification":
            return OverClassificationMetric(self.taxonomic_levels)
        else:
            raise NotImplementedError(f"Metric {name} is supported but not implemented in factory")

    def create_metrics(self, names: list[str]) -> list[Metric]:
        return [self.create_metric(name) for name in names]
