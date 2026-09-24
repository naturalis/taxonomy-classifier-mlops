"""Pure analysis over loaded runs: metric selection, per-rank series, deltas, and warnings."""

from __future__ import annotations

from ..preprocessing import TAXONOMY_RANKS
from .contracts import (
    _HEADLINE,
    _METRIC_BLURB,
    _METRIC_ORDER,
    ComparisonSpec,
    LoadedRun,
    metric_label,
)


def metric_keys(runs: list[LoadedRun]) -> list[str]:
    """Metric keys present across runs, in canonical order (known first, then extras sorted)."""
    present: set[str] = set()
    for run in runs:
        present.update(k for k, v in run.comparable.items() if v)
    known = [k for k in _METRIC_ORDER if k in present]
    extras = sorted(present - set(_METRIC_ORDER))
    return known + extras


def _rank_series(runs: list[LoadedRun], metric: str, spec: ComparisonSpec) -> list[str]:
    """Per-rank series for a metric across runs, ordered by taxonomic rank then extras."""
    seen: set[str] = set()
    for run in runs:
        seen.update(s for s in run.comparable.get(metric, {}) if s != _HEADLINE)
    if spec.ranks is not None:
        seen &= set(spec.ranks)
    ordered = [r for r in TAXONOMY_RANKS if r in seen]
    ordered += sorted(seen - set(TAXONOMY_RANKS))
    return ordered


def headline_table(runs: list[LoadedRun], keys: list[str]) -> list[dict[str, object]]:
    """One row per run with the headline value for each metric (None when absent)."""
    rows: list[dict[str, object]] = []
    for run in runs:
        values = {k: run.comparable.get(k, {}).get(_HEADLINE) for k in keys}
        rows.append(
            {
                "label": run.label,
                "model_version": run.model_version,
                "data_version": run.data_version,
                "values": values,
            }
        )
    return rows


def compute_deltas(
    runs: list[LoadedRun], keys: list[str], baseline_label: str
) -> dict[str, dict[str, float]]:
    """Headline deltas per metric versus the baseline run: ``{metric: {run_label: delta}}``."""
    baseline = next((r for r in runs if r.label == baseline_label), None)
    if baseline is None:
        raise ValueError(f"baseline run '{baseline_label}' not found among the compared runs")
    deltas: dict[str, dict[str, float]] = {}
    for key in keys:
        base_val = baseline.comparable.get(key, {}).get(_HEADLINE)
        if base_val is None:
            continue
        per_run: dict[str, float] = {}
        for run in runs:
            val = run.comparable.get(key, {}).get(_HEADLINE)
            if val is not None:
                per_run[run.label] = val - base_val
        deltas[key] = per_run
    return deltas


def collect_warnings(runs: list[LoadedRun]) -> list[str]:
    """Comparability caveats to surface in the report (not silent skips)."""
    warnings: list[str] = []
    metric_sets = {tuple(sorted(r.metrics)) for r in runs if r.metrics}
    if len(metric_sets) > 1:
        warnings.append(
            "Runs were evaluated with different metric sets; only metrics common to a run appear "
            "for it, and cross-run cells may be blank."
        )
    level_sets = {tuple(r.taxonomic_levels) for r in runs if r.taxonomic_levels}
    if len(level_sets) > 1:
        warnings.append(
            "Runs were evaluated on different taxonomic levels; per-rank charts only show ranks a "
            "run scored."
        )
    data_versions = {r.data_version for r in runs if r.data_version}
    if len(data_versions) > 1:
        warnings.append(
            "Runs use different reference label sets (data versions), so their metrics are not "
            "like-for-like; deltas are only strictly valid within a single data version."
        )
    return warnings


def charts_payload(runs: list[LoadedRun], keys: list[str], spec: ComparisonSpec) -> list[dict]:
    """Per-metric grouped-bar chart data: x = ranks, one trace per run."""
    charts: list[dict] = []
    for key in keys:
        ranks = _rank_series(runs, key, spec)
        if not ranks:
            continue  # no per-rank series (e.g. a scalar-only metric) -> no bar chart
        traces = [
            {"name": run.label, "y": [run.comparable.get(key, {}).get(rank) for rank in ranks]}
            for run in runs
        ]
        charts.append(
            {
                "key": key,
                "label": metric_label(key),
                "blurb": _METRIC_BLURB.get(key, ""),
                "x": ranks,
                "traces": traces,
            }
        )
    return charts
