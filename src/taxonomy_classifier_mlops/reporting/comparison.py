"""Cross-run comparison report: coordinator and public API.

Phase 1 of ``docs/design/model_data_comparison_report.md``. The implementation is split across
focused modules — :mod:`.contracts` (typed spec + metric metadata), :mod:`.loading` (read
artifacts), :mod:`.analysis` (metrics, deltas, warnings), :mod:`.renderers.html` (HTML/Plotly),
and :mod:`.records` (per-record analyses). This module wires them together and re-exports the
public names so ``taxonomy_classifier_mlops.reporting.comparison`` stays a stable import surface.
"""

from __future__ import annotations

from .analysis import collect_warnings, compute_deltas, headline_table, metric_keys
from .contracts import ComparisonSpec, LoadedRun, RunRef, metric_label
from .loading import load_run, load_runs
from .renderers.html import render_html

__all__ = [
    "ComparisonSpec",
    "LoadedRun",
    "RunRef",
    "collect_warnings",
    "compute_deltas",
    "generate_report",
    "headline_table",
    "load_run",
    "load_runs",
    "metric_keys",
    "metric_label",
    "render_html",
]


def generate_report(spec: ComparisonSpec) -> str:
    """Load the spec's runs and render the HTML page."""
    return render_html(spec, load_runs(spec))
