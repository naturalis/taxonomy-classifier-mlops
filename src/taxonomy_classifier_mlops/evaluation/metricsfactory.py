from taxonomy_classifier_mlops.evaluation.metrics import Metric
from taxonomy_classifier_mlops.evaluation.metrics.registry import MetricContext, build_metric

# Importing the metrics package above runs each metric module, whose module-level
# ``register_metric`` calls populate the registry that ``build_metric`` reads.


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
        return build_metric(name, MetricContext(self.taxonomic_levels, self.taxonomy_tree))

    def create_metrics(self, names: list[str]) -> list[Metric]:
        return [self.create_metric(name) for name in names]
