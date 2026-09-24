"""Render the self-contained HTML comparison page (tables, Plotly charts, calibration).

The page embeds run-derived JSON inside ``application/json`` elements and reads it back with
``JSON.parse``; :func:`_json_for_html` escapes the HTML-significant characters so run-provided
text (labels, paths) is always parsed as data and can never inject markup.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...preprocessing import TAXONOMY_RANKS
from ..analysis import (
    charts_payload,
    collect_warnings,
    compute_deltas,
    headline_table,
    metric_keys,
)
from ..contracts import _LOWER_IS_BETTER, ComparisonSpec, LoadedRun, metric_label
from ..records import (
    CALIBRATION_EDGES,
    RECORD_FILE_DEFAULT,
    RunRecords,
    calibration_curve,
    load_run_records,
    pairwise_change,
    per_rank_known_accuracy,
)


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
        charts_json=_json_for_html(charts_payload(runs, keys, spec)),
    )
