"""Over-classification rate tracking."""

from collections.abc import Mapping
from numbers import Number

from . import Metric
from .registry import register_metric


class OverClassificationMetric(Metric):
    @property
    def name(self) -> str:
        return "over_classification_rates"

    def __init__(self, taxonomic_levels: list[str]):
        self._taxonomic_levels = taxonomic_levels
        self._over_classified = {level: 0 for level in taxonomic_levels}
        self._total_unknown = {level: 0 for level in taxonomic_levels}
        self._total_samples = 0

    def update(
        self,
        pred: dict[str, str],
        truth: dict[str, str],
        conf: dict[str, float],
        known: dict[str, bool],
    ) -> None:
        self._total_samples += 1
        for level in self._taxonomic_levels:
            if truth.get(level, "") == "unknown":
                self._total_unknown[level] += 1
                if pred.get(level, "") != "unknown":
                    self._over_classified[level] += 1

    def result(self) -> dict[str, Number]:
        return {
            level: (
                round(self._over_classified[level] / self._total_unknown[level], 4)
                if self._total_unknown[level] > 0
                else 0.0
            )
            for level in self._taxonomic_levels
        }

    def comparable(self, result: Mapping[str, float | int]) -> dict[str, float]:
        rates = {level: float(rate) for level, rate in result.items()}
        out: dict[str, float] = dict(rates)
        if rates:
            out["headline"] = sum(rates.values()) / len(rates)
        return out


register_metric("over_classification")(lambda ctx: OverClassificationMetric(ctx.taxonomic_levels))
