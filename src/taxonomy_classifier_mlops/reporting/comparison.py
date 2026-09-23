"""Cross-run comparison report: read evaluation artifacts and render an HTML dashboard.

Phase 1 of ``docs/design/model_data_comparison_report.md``: local report folders only. Each run
folder is expected to contain ``evaluation_report.json`` (with a ``comparable_metrics`` block,
see :mod:`taxonomy_classifier_mlops.evaluation.pipeline`) and, optionally, ``eval_metadata.json``.

The module is pure and dependency-light (standard library + Pydantic): it reads the artifacts,
normalises the schema-stable ``comparable_metrics`` into tidy structures, computes deltas versus a
baseline, collects comparability warnings, and renders a self-contained HTML page whose only
external resource is the Plotly.js CDN.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..preprocessing import TAXONOMY_RANKS
from .records import (
    CALIBRATION_EDGES,
    RECORD_FILE_DEFAULT,
    RunRecords,
    calibration_curve,
    load_run_records,
    pairwise_change,
    per_rank_known_accuracy,
)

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


def load_run(run: RunRef) -> LoadedRun:
    """Read one run's ``evaluation_report.json`` and optional ``eval_metadata.json``.

    A missing report is a hard error (an invalid input), consistent with the evaluation stage's
    fail-loud policy.
    """
    if not run.report_dir:
        raise ValueError(f"run '{run.label}' has no local report_dir; materialize AML runs first")
    report_dir = Path(run.report_dir)
    report_path = report_dir / "evaluation_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"evaluation_report.json not found in {report_dir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    comparable = report.get("comparable_metrics", {})

    meta_path = report_dir / "eval_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    return LoadedRun(
        label=run.label,
        model_version=run.model_version or meta.get("model_ref"),
        data_version=run.data_version or meta.get("expected_labels_ref"),
        comparable={k: dict(v) for k, v in comparable.items()},
        metrics=tuple(meta.get("metrics", ())),
        taxonomic_levels=tuple(meta.get("taxonomic_levels", ())),
        model_ref=meta.get("model_ref"),
        git_commit=meta.get("git_commit"),
        created_at=meta.get("created_at"),
        report_dir=str(report_dir),
        records_file=report.get("record_files", {}).get("model"),
    )


def load_runs(spec: ComparisonSpec) -> list[LoadedRun]:
    return [load_run(run) for run in spec.runs]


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


def metric_label(key: str) -> str:
    return _METRIC_LABELS.get(key, key)


def _charts_payload(runs: list[LoadedRun], keys: list[str], spec: ComparisonSpec) -> list[dict]:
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


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _json_for_html(value: object) -> str:
    """Serialise ``value`` to JSON safe to embed inside an HTML element.

    Escapes the characters the HTML tokenizer acts on (notably ``<``/``>`` so a run
    label containing ``</script>`` cannot close the element) plus the JS line
    separators, so run-provided text is always parsed as data, never markup.
    """
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _headline_table_html(rows: list[dict[str, object]], keys: list[str]) -> str:
    head = "".join(f"<th>{_html_escape(metric_label(k))}</th>" for k in keys)
    body = []
    for row in rows:
        values = row["values"]  # type: ignore[index]
        cells = "".join(f"<td>{_fmt(values.get(k))}</td>" for k in keys)  # type: ignore[union-attr]
        label = _html_escape(str(row["label"]))
        model = _html_escape(str(row["model_version"] or "—"))
        data = _html_escape(str(row["data_version"] or "—"))
        body.append(f"<tr><td>{label}</td><td>{model}</td><td>{data}</td>{cells}</tr>")
    return (
        "<table><thead><tr><th>Run</th><th>Model</th><th>Data</th>"
        f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _delta_table_html(deltas: dict[str, dict[str, float]], runs: list[LoadedRun]) -> str:
    if not deltas:
        return ""
    keys = list(deltas)
    head = "".join(f"<th>{_html_escape(metric_label(k))}</th>" for k in keys)
    body = []
    for run in runs:
        cells = []
        for key in keys:
            delta = deltas[key].get(run.label)
            if delta is None:
                cells.append("<td>—</td>")
                continue
            better = (delta < 0) if key in _LOWER_IS_BETTER else (delta > 0)
            cls = "up" if better else ("down" if delta != 0 else "flat")
            cells.append(f'<td class="{cls}">{delta:+.3f}</td>')
        body.append(f"<tr><td>{_html_escape(run.label)}</td>{''.join(cells)}</tr>")
    return (
        "<table><thead><tr><th>Run</th>"
        f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _provenance_html(runs: list[LoadedRun]) -> str:
    body = []
    for run in runs:
        body.append(
            "<tr>"
            f"<td>{_html_escape(run.label)}</td>"
            f"<td>{_html_escape(run.model_ref or '—')}</td>"
            f"<td>{_html_escape(run.data_version or '—')}</td>"
            f"<td>{_html_escape(run.git_commit or '—')}</td>"
            f"<td>{_html_escape(run.created_at or '—')}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Run</th><th>Model ref</th><th>Data ref</th>"
        f"<th>Commit</th><th>Generated</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #111; }}
 h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
 table {{ border-collapse: collapse; margin: 0.5rem 0 1rem; }}
 th, td {{ border: 1px solid #ddd; padding: 4px 10px; text-align: right; }}
 th:first-child, td:first-child {{ text-align: left; }}
 td.up {{ color: #157347; }} td.down {{ color: #b02a37; }} td.flat {{ color: #666; }}
 .blurb {{ color: #555; font-size: 0.9rem; margin: 0 0 0.25rem; }}
 .warn {{ background: #fff3cd; border: 1px solid #e0b400; padding: 8px 12px; border-radius: 4px; }}
 .chart {{ max-width: 900px; }}
 footer {{ color: #666; font-size: 0.85rem; margin-top: 2rem; }}
</style>
</head>
<body>
<h1>{title}</h1>
{warnings}
<h2>Headline metrics</h2>
{headline}
{deltas_section}
<h2>Per-rank comparison</h2>
<div id="charts"></div>
{records_section}
<h2>Provenance</h2>
{provenance}
<footer>
<p>Generated by <code>scripts/generate_comparison_report.py</code>. Each number traces to a run's
<code>evaluation_report.json</code> (<code>comparable_metrics</code>).</p>
<p><strong>Limitations.</strong> Only runs sharing the same metrics and taxonomic levels are
directly comparable. Comparisons across data versions change the reference labels, so metrics are
not like-for-like. Per-record and calibration analyses are out of scope for this view.</p>
</footer>
<script id="charts-data" type="application/json">{charts_json}</script>
<script>
const CHARTS = JSON.parse(document.getElementById("charts-data").textContent);
const container = document.getElementById("charts");
for (const c of CHARTS) {{
  const div = document.createElement("div");
  div.className = "chart";
  const blurb = document.createElement("p");
  blurb.className = "blurb";
  blurb.textContent = c.label + " — " + c.blurb;
  container.appendChild(blurb);
  container.appendChild(div);
  const data = c.traces.map(t => ({{ type: "bar", name: t.name, x: c.x, y: t.y }}));
  Plotly.newPlot(div, data, {{ barmode: "group", height: 360,
    margin: {{ t: 10 }}, yaxis: {{ rangemode: "tozero" }} }}, {{ displayModeBar: false }});
}}
</script>
</body>
</html>
"""


_CAL_SCRIPT = """
<script id="cal-data" type="application/json">__CAL_JSON__</script>
<script>
const CAL = JSON.parse(document.getElementById("cal-data").textContent);
const box = document.getElementById("cal-charts");
for (const c of CAL) {
  const label = document.createElement("p");
  label.className = "blurb";
  label.textContent = c.rank;
  box.appendChild(label);
  const div = document.createElement("div");
  div.className = "chart";
  box.appendChild(div);
  const traces = c.traces.map(t => ({
    type: "scatter", mode: "lines+markers", name: t.name, x: c.x, y: t.y
  }));
  traces.push({ type: "scatter", mode: "lines", name: "ideal", x: [0, 1], y: [0, 1],
    line: { dash: "dot", color: "#999" } });
  Plotly.newPlot(div, traces, { height: 340, margin: { t: 10 },
    xaxis: { title: "confidence", range: [0, 1] },
    yaxis: { title: "accuracy", range: [0, 1] } }, { displayModeBar: false });
}
</script>
"""


def _acc_cell(entry: dict[str, float] | None) -> str:
    if entry is None:
        return "<td>—</td>"
    n_correct = int(entry["n_correct"])
    n_known = int(entry["n_known"])
    return f'<td>{entry["accuracy"]:.3f}<br><span class="blurb">({n_correct}/{n_known})</span></td>'


def _change_cell(entry: dict[str, int] | None) -> str:
    if entry is None:
        return "<td>—</td>"
    return (
        f'<td><span class="up">+{entry["fixed"]}</span> / '
        f'<span class="down">−{entry["regressed"]}</span></td>'
    )


def _record_section_html(spec: ComparisonSpec, runs: list[LoadedRun]) -> str:
    run_records: dict[str, RunRecords] = {}
    for run in runs:
        if not run.report_dir:
            continue
        path = Path(run.report_dir) / (run.records_file or RECORD_FILE_DEFAULT)
        if path.exists():
            run_records[run.label] = load_run_records(path)
    if not run_records:
        return ""

    accuracy = {
        label: per_rank_known_accuracy(recs, list(TAXONOMY_RANKS))
        for label, recs in run_records.items()
    }
    seen: set[str] = set()
    for acc in accuracy.values():
        seen.update(acc)
    if spec.ranks is not None:
        seen &= set(spec.ranks)
    ranks = [r for r in TAXONOMY_RANKS if r in seen]
    if not ranks:
        return ""

    head = "".join(f"<th>{_html_escape(r)}</th>" for r in ranks)
    acc_body = []
    for run in runs:
        acc = accuracy.get(run.label)
        if acc is None:
            continue
        cells = "".join(_acc_cell(acc.get(r)) for r in ranks)
        acc_body.append(f"<tr><td>{_html_escape(run.label)}</td>{cells}</tr>")
    acc_table = (
        "<table><thead><tr><th>Run</th>"
        f"{head}</tr></thead><tbody>{''.join(acc_body)}</tbody></table>"
    )

    pair_html = ""
    if spec.baseline in run_records:
        base = run_records[spec.baseline]
        pair_body = []
        for run in runs:
            if run.label == spec.baseline or run.label not in run_records:
                continue
            change = pairwise_change(base, run_records[run.label], ranks)
            cells = "".join(_change_cell(change.get(r)) for r in ranks)
            pair_body.append(f"<tr><td>{_html_escape(run.label)}</td>{cells}</tr>")
        if pair_body:
            pair_html = (
                f"<h3>Per-id change vs baseline (<code>{_html_escape(spec.baseline)}</code>)</h3>"
                '<p class="blurb">On ids known in both runs: '
                '<span class="up">+fixed</span> (baseline wrong, this run correct) / '
                '<span class="down">−regressed</span> (baseline correct, this run wrong).</p>'
                "<table><thead><tr><th>Run</th>"
                f"{head}</tr></thead><tbody>{''.join(pair_body)}</tbody></table>"
            )

    cal_html = _calibration_html(runs, run_records, ranks)
    return (
        "<h2>Record-level analysis</h2>"
        '<p class="blurb">Known-masked accuracy per rank (correct / known), computed directly '
        "from each run's per-record evaluation stream.</p>"
        f"{acc_table}{pair_html}{cal_html}"
    )


def _calibration_html(
    runs: list[LoadedRun], run_records: dict[str, RunRecords], ranks: list[str]
) -> str:
    """Reliability-diagram overlays per rank (one trace per run); empty when no confidences."""
    mids = [
        (CALIBRATION_EDGES[i] + CALIBRATION_EDGES[i + 1]) / 2
        for i in range(len(CALIBRATION_EDGES) - 1)
    ]
    charts: list[dict] = []
    for rank in ranks:
        curves = {
            label: calibration_curve(recs, rank, CALIBRATION_EDGES)
            for label, recs in run_records.items()
        }
        if not any(any(b["n"] for b in curve) for curve in curves.values()):
            continue
        traces = [
            {"name": run.label, "y": [b["accuracy"] for b in curves[run.label]]}
            for run in runs
            if run.label in curves
        ]
        charts.append({"rank": rank, "x": mids, "traces": traces})
    if not charts:
        return ""
    return (
        "<h3>Confidence calibration</h3>"
        '<p class="blurb">Accuracy vs predicted confidence per rank (known predictions). A '
        "well-calibrated run tracks the dotted diagonal.</p>"
        '<div id="cal-charts"></div>' + _CAL_SCRIPT.replace("__CAL_JSON__", _json_for_html(charts))
    )


def render_html(spec: ComparisonSpec, runs: list[LoadedRun]) -> str:
    """Render the full self-contained comparison page."""
    keys = metric_keys(runs)
    warnings = collect_warnings(runs)
    warnings_html = (
        '<div class="warn"><strong>Read before comparing:</strong><ul>'
        + "".join(f"<li>{_html_escape(w)}</li>" for w in warnings)
        + "</ul></div>"
        if warnings
        else ""
    )

    deltas_section = ""
    if spec.baseline is not None:
        deltas = compute_deltas(runs, keys, spec.baseline)
        table = _delta_table_html(deltas, runs)
        if table:
            deltas_section = (
                f"<h2>Change vs baseline (<code>{_html_escape(spec.baseline)}</code>)</h2>{table}"
            )

    return _PAGE.format(
        title=_html_escape(spec.title),
        warnings=warnings_html,
        headline=_headline_table_html(headline_table(runs, keys), keys),
        deltas_section=deltas_section,
        records_section=_record_section_html(spec, runs),
        provenance=_provenance_html(runs),
        charts_json=_json_for_html(_charts_payload(runs, keys, spec)),
    )


def generate_report(spec: ComparisonSpec) -> str:
    """Load the spec's runs and render the HTML page."""
    return render_html(spec, load_runs(spec))
