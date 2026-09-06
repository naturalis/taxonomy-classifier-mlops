"""Cross-run comparison reporting (model/data version dashboards)."""

from .comparison import ComparisonSpec, RunRef, generate_report, render_html

__all__ = ["ComparisonSpec", "RunRef", "generate_report", "render_html"]
