"""Typed contracts and metric metadata for the cross-run comparison report.

``RunRef`` / ``ComparisonSpec`` describe the requested comparison; ``LoadedRun`` is a run's
artifacts after reading from disk. The metric label/blurb/ordering tables live here as the single
source of truth shared by the analysis and rendering layers.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

_HEADLINE = "headline"

# Human-facing label and one-line explanation per known metric (keyed by the report's metric name,
# i.e. ``Metric.name``). Unknown metrics fall back to their raw key.
_METRIC_LABELS: dict[str, str] = {
    "f1_metrics": "Macro-F1",
    "hierarchical_f1_metrics": "Hierarchical F1",
    "biological_consistency_metrics": "Biological consistency",
    "over_classification_rates": "Over-classification rate",
}
_METRIC_BLURB: dict[str, str] = {
    "f1_metrics": "Balance of precision and recall at each rank. Higher is better.",
    "hierarchical_f1_metrics": "F1 that credits partially-correct lineages. Higher is better.",
    "biological_consistency_metrics": (
        "Share of predictions whose parent-child lineage is valid. Higher is better."
    ),
    "over_classification_rates": (
        "Share of 'unknown' truths the model labelled anyway. Lower is better."
    ),
}
_LOWER_IS_BETTER: frozenset[str] = frozenset({"over_classification_rates"})

# Canonical metric ordering for stable presentation; unknown metrics follow, sorted by name.
_METRIC_ORDER = tuple(_METRIC_LABELS)


def metric_label(key: str) -> str:
    return _METRIC_LABELS.get(key, key)


class RunRef(BaseModel):
    """One run to include in the comparison.

    A run is sourced either locally (``report_dir``) or from Azure ML (``aml_job``, resolved to a
    local folder by :mod:`.aml_source` before rendering) — exactly one of the two.
    """

    model_config = ConfigDict(frozen=True)

    label: str = Field(description="Short unique name shown in the report.")
    report_dir: str = Field(default="", description="Local folder with evaluation_report.json.")
    aml_job: str | None = Field(default=None, description="Azure ML job whose report to download.")
    model_version: str | None = Field(default=None, description="Override; else eval_metadata.")
    data_version: str | None = Field(default=None, description="Override; else eval_metadata.")

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "RunRef":
        if bool(self.report_dir) == bool(self.aml_job):
            raise ValueError(f"run '{self.label}' needs exactly one of report_dir or aml_job")
        return self


class ComparisonSpec(BaseModel):
    """The set of runs to compare and how to present them."""

    model_config = ConfigDict(frozen=True)

    runs: tuple[RunRef, ...]
    title: str = "Model / data comparison"
    baseline: str | None = Field(default=None, description="Run label used as the delta baseline.")
    ranks: tuple[str, ...] | None = Field(
        default=None, description="Restrict per-rank charts to these ranks; None keeps all present."
    )

    @model_validator(mode="after")
    def _unique_labels_and_valid_baseline(self) -> "ComparisonSpec":
        # Labels key the deltas, record maps, and chart traces; duplicates would silently
        # overwrite one run's data with another's. A baseline must name an actual run.
        labels = [run.label for run in self.runs]
        if len(labels) != len(set(labels)):
            dupes = sorted({name for name in labels if labels.count(name) > 1})
            raise ValueError(f"run labels must be unique; duplicated: {dupes}")
        if self.baseline is not None and self.baseline not in labels:
            raise ValueError(
                f"baseline {self.baseline!r} must match one of the run labels: {labels}"
            )
        return self


class LoadedRun(BaseModel):
    """A run's artifacts after reading from disk."""

    model_config = ConfigDict(frozen=True)

    label: str
    model_version: str | None
    data_version: str | None
    comparable: dict[str, dict[str, float]]
    metrics: tuple[str, ...]
    taxonomic_levels: tuple[str, ...]
    model_ref: str | None
    git_commit: str | None
    created_at: str | None
    report_dir: str = ""
    records_file: str | None = None
