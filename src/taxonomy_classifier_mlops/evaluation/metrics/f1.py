"""F1 — per-rank classification F1 with macro and micro aggregation."""

from collections import Counter
from collections.abc import Mapping
from numbers import Number

import numpy as np
from sklearn.metrics import f1_score

from ...pipelines.contracts import SUPPORTED_TAXONOMIC_LEVELS
from . import Metric
from .registry import register_metric


class F1Metric(Metric):
    @property
    def name(self) -> str:
        return "f1_metrics"

    def __init__(self):
        self._counts = {level: Counter() for level in SUPPORTED_TAXONOMIC_LEVELS}
        self._total_samples = 0

    def update(
        self,
        pred: dict[str, str],
        truth: dict[str, str],
        conf: dict[str, float],
        known: dict[str, bool],
    ) -> None:
        self._total_samples += 1
        for level in SUPPORTED_TAXONOMIC_LEVELS:
            if known.get(level, False):
                self._counts[level][(truth.get(level, ""), pred.get(level, ""))] += 1

    def result(self) -> dict[str, Number]:
        result = {"total_samples": self._total_samples}
        macro_f1s = []
        micro_f1s = []

        for level in SUPPORTED_TAXONOMIC_LEVELS:
            y_true = []
            y_pred = []
            n_samples = 0
            for (t, p), count in self._counts[level].items():
                y_true.extend([t] * count)
                y_pred.extend([p] * count)
                n_samples += count

            if y_true:
                macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
                micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
                result[f"{level}_macro_f1"] = macro
                result[f"{level}_micro_f1"] = micro
                result[f"{level}_n_samples"] = n_samples
                macro_f1s.append(macro)
                micro_f1s.append(micro)
            else:
                result[f"{level}_macro_f1"] = 0.0
                result[f"{level}_micro_f1"] = 0.0
                result[f"{level}_n_samples"] = 0

        result["mean_macro_f1"] = float(np.mean(macro_f1s)) if macro_f1s else 0.0
        result["mean_micro_f1"] = float(np.mean(micro_f1s)) if micro_f1s else 0.0
        return result

    def comparable(self, result: Mapping[str, float | int]) -> dict[str, float]:
        out: dict[str, float] = {"headline": float(result.get("mean_macro_f1", 0.0))}
        for level in SUPPORTED_TAXONOMIC_LEVELS:
            key = f"{level}_macro_f1"
            if key in result:
                out[level] = float(result[key])
        return out


register_metric("f1")(lambda _ctx: F1Metric())
