"""Confidence Binning — reliability diagram for unknown detection at each rank."""

from numbers import Number

import numpy as np

from ...pipelines.contracts import SUPPORTED_TAXONOMIC_LEVELS
from . import Metric
from .registry import register_metric

_DEFAULT_BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


class ConfidenceBinningMetric(Metric):
    @property
    def name(self) -> str:
        return "confidence_binning_metrics"

    def __init__(self, bin_edges: list[float] | None = None):
        self._bin_edges = bin_edges or _DEFAULT_BIN_EDGES
        self._total_samples = 0
        n_bins = len(self._bin_edges) - 1

        self._counts = {level: np.zeros(n_bins, dtype=int) for level in SUPPORTED_TAXONOMIC_LEVELS}
        self._unknowns = {
            level: np.zeros(n_bins, dtype=int) for level in SUPPORTED_TAXONOMIC_LEVELS
        }

    def update(
        self,
        pred: dict[str, str],
        truth: dict[str, str],
        conf: dict[str, float],
        known: dict[str, bool],
    ) -> None:
        self._total_samples += 1
        edges = np.array(self._bin_edges)

        for level in SUPPORTED_TAXONOMIC_LEVELS:
            if level in conf:
                c = conf[level]
                is_unk = truth.get(level, "") == "unknown"

                bin_idx = int(np.clip(np.digitize([c], edges[1:])[0], 0, len(edges) - 2))

                self._counts[level][bin_idx] += 1
                if is_unk:
                    self._unknowns[level][bin_idx] += 1

    def result(self) -> dict[str, Number]:
        result = {"total_samples": self._total_samples}
        edges = self._bin_edges

        for level in SUPPORTED_TAXONOMIC_LEVELS:
            total_samples = int(self._counts[level].sum())
            if total_samples == 0:
                continue

            result[f"{level}_n_samples"] = total_samples
            result[f"{level}_n_unknown"] = int(self._unknowns[level].sum())

            for bin_idx in range(len(edges) - 1):
                bin_lo = edges[bin_idx]
                bin_hi = edges[bin_idx + 1]
                bin_label = f"{bin_lo:.1f}-{bin_hi:.1f}"

                count = int(self._counts[level][bin_idx])
                unk_count = int(self._unknowns[level][bin_idx])

                result[f"{level}_bin_{bin_label}_count"] = count
                if count > 0:
                    result[f"{level}_bin_{bin_label}_unknown_rate"] = float(unk_count / count)
                else:
                    result[f"{level}_bin_{bin_label}_unknown_rate"] = 0.0

        return result


register_metric("confidence_binning")(lambda _ctx: ConfidenceBinningMetric())
