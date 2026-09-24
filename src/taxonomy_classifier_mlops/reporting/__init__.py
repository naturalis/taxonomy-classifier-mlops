"""Cross-run comparison reporting (model/data version dashboards)."""

from .aml_source import azure_downloader, materialize_runs
from .comparison import ComparisonSpec, RunRef, generate_report, render_html

__all__ = [
    "ComparisonSpec",
    "RunRef",
    "azure_downloader",
    "generate_report",
    "materialize_runs",
    "render_html",
]
