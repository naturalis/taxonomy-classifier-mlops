"""Biological Consistency — rate of valid taxonomic paths in predictions."""

from collections import Counter
from collections.abc import Mapping
from numbers import Number

from ...pipelines.contracts import SUPPORTED_TAXONOMIC_LEVELS
from . import Metric
from .registry import register_metric


class BiologicalConsistencyMetric(Metric):
    @property
    def name(self) -> str:
        return "biological_consistency_metrics"

    def __init__(self, taxonomy_tree: dict[str, dict[str, str]] | None = None):
        self._taxonomy_tree = taxonomy_tree or {}
        self._total_samples = 0
        self._evaluated = 0
        self._consistent = 0
        self._violations = Counter()

    def update(
        self,
        pred: dict[str, str],
        truth: dict[str, str],
        conf: dict[str, float],
        known: dict[str, bool],
    ) -> None:
        self._total_samples += 1
        is_consistent = True
        first_violation = None
        has_valid_pair = False

        for i in range(1, len(SUPPORTED_TAXONOMIC_LEVELS)):
            child_rank = SUPPORTED_TAXONOMIC_LEVELS[i]
            parent_rank = SUPPORTED_TAXONOMIC_LEVELS[i - 1]

            child_taxon = pred.get(child_rank, "")
            predicted_parent = pred.get(parent_rank, "")

            if not child_taxon or not predicted_parent:
                continue
            has_valid_pair = True

            if child_taxon in self._taxonomy_tree:
                expected_parent = self._taxonomy_tree[child_taxon].get(parent_rank, "")
                if expected_parent and expected_parent != predicted_parent:
                    is_consistent = False
                    first_violation = child_rank
                    break

        if has_valid_pair:
            self._evaluated += 1
            if is_consistent:
                self._consistent += 1
            else:
                self._violations[first_violation] += 1

    def result(self) -> dict[str, Number]:
        result = {"total_samples": self._total_samples}
        n_null = self._total_samples - self._evaluated

        result["n_evaluated"] = self._evaluated
        result["n_null"] = n_null
        result["consistency_rate"] = (
            self._consistent / self._evaluated if self._evaluated > 0 else 0.0
        )
        result["consistent_count"] = self._consistent
        result["inconsistent_count"] = self._evaluated - self._consistent

        for level in SUPPORTED_TAXONOMIC_LEVELS:
            if self._violations[level] > 0:
                result[f"violations_at_{level}"] = self._violations[level]

        return result

    def comparable(self, result: Mapping[str, float | int]) -> dict[str, float]:
        return {"headline": float(result.get("consistency_rate", 0.0))}


register_metric("biological_consistency")(
    lambda ctx: BiologicalConsistencyMetric(taxonomy_tree=ctx.taxonomy_tree)
)
