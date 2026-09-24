"""Hierarchical F1 (hF1) — taxonomy-aware F1 using ancestor-set overlap."""

from collections.abc import Mapping
from numbers import Number

from ...pipelines.contracts import SUPPORTED_TAXONOMIC_LEVELS
from . import Metric
from .registry import register_metric


def _ancestor_set(labels: dict[str, str], up_to_rank: str) -> set[str]:
    ancestors = set()
    for level in SUPPORTED_TAXONOMIC_LEVELS:
        label = labels.get(level, "")
        if label and label != "unknown":
            ancestors.add(f"{level}:{label}")
        if level == up_to_rank:
            break
    return ancestors


class HierarchicalF1Metric(Metric):
    @property
    def name(self) -> str:
        return "hierarchical_f1_metrics"

    def __init__(self):
        self._total_samples = 0
        self._hf1_sum = {level: 0.0 for level in SUPPORTED_TAXONOMIC_LEVELS}
        self._hf1_count = {level: 0 for level in SUPPORTED_TAXONOMIC_LEVELS}
        self._nan_count = {level: 0 for level in SUPPORTED_TAXONOMIC_LEVELS}

    def update(
        self,
        pred: dict[str, str],
        truth: dict[str, str],
        conf: dict[str, float],
        known: dict[str, bool],
    ) -> None:
        self._total_samples += 1
        for level in SUPPORTED_TAXONOMIC_LEVELS:
            if not known.get(level, False):
                continue

            pred_ancestors = _ancestor_set(pred, level)
            true_ancestors = _ancestor_set(truth, level)

            if not pred_ancestors and not true_ancestors:
                self._nan_count[level] += 1
                continue

            overlap = pred_ancestors & true_ancestors
            precision_h = len(overlap) / len(pred_ancestors) if pred_ancestors else 0.0
            recall_h = len(overlap) / len(true_ancestors) if true_ancestors else 0.0

            if precision_h + recall_h > 0:
                hf1 = 2 * precision_h * recall_h / (precision_h + recall_h)
            else:
                hf1 = 0.0

            self._hf1_sum[level] += hf1
            self._hf1_count[level] += 1

    def result(self) -> dict[str, Number]:
        result = {"total_samples": self._total_samples}
        rank_means = []

        for level in SUPPORTED_TAXONOMIC_LEVELS:
            count = self._hf1_count[level]
            if count > 0:
                mean_val = self._hf1_sum[level] / count
                result[f"mean_{level}_hf1"] = mean_val
                result[f"{level}_n_samples"] = count
                result[f"{level}_n_nan"] = self._nan_count[level]
                rank_means.append(mean_val)
            else:
                result[f"mean_{level}_hf1"] = 0.0
                result[f"{level}_n_samples"] = 0
                result[f"{level}_n_nan"] = self._nan_count[level]

        result["mean_hf1"] = sum(rank_means) / len(rank_means) if rank_means else 0.0
        return result

    def comparable(self, result: Mapping[str, float | int]) -> dict[str, float]:
        out: dict[str, float] = {"headline": float(result.get("mean_hf1", 0.0))}
        for level in SUPPORTED_TAXONOMIC_LEVELS:
            key = f"mean_{level}_hf1"
            if key in result:
                out[level] = float(result[key])
        return out


register_metric("hierarchical_f1")(lambda _ctx: HierarchicalF1Metric())
