# Model and data version comparison report

Status: proposed. Branch: `feat/model-data-comparison-report`.

## Purpose

Provide a single-entry-point generator that reads evaluation results from several runs and
produces a self-contained HTML dashboard comparing metrics across **model versions** and
**dataset versions**. The goal is to make "did this model/data change help, and where?"
answerable from charts rather than by hand-diffing JSON reports.

## What the pipeline already emits per run

- `evaluation_report.json` — `{"model_metrics": {...}, "comparable_metrics": {...},
  "record_files": {...}}`. `model_metrics` is keyed by metric name; each value is the metric's
  full `result()` dict (heterogeneous key schemas across metrics).
- `model_evaluation_records.jsonl` — one object per matched record:
  `{"id", "levels": {rank: {"predicted", "truth", "correct", "known", "confidence"}}}`. Row-level
  data with stable ids, identical schema across runs — the workhorse for in-depth analysis.
- Version identity — ADR 006 blob index tags plus `manifest.json`: `model_version`,
  `dataset_version`, `config_ref`, `git_commit`, `aml_run_id`, `created_at`.

## Core design decision: comparison is a model x data grid

- Vary **model only** (same reference labels) — grouped bars by model version. Directly
  comparable.
- Vary **data only** — grouped bars by data version. Different data versions use a **different
  reference set**, so numbers are not like-for-like; this must be flagged, not hidden.
- Vary **both** — facet by data version (stacked subplots, shared x axis) with grouped bars by
  model version, one panel per metric.

## The two seams that make this extensible

Two small, additive changes keep the generator generic so new metrics and deeper analyses do
not require editing the report code.

### Seam 1 — metric reporting hook (`comparable`)

The `Metric` protocol gains an optional projection method:

```python
def comparable(self, result: Mapping[str, float | int]) -> dict[str, float]:
    """Project result() into comparable series: a "headline" scalar and per-rank values."""
    return {}  # default: metric opts out of bar-chart comparison
```

Convention for the returned mapping:

- `"headline"` — the single scalar used to rank runs (omitted if the metric has no scalar).
- rank names (`kingdom` ... `species`) — the per-rank series for grouped bar charts.

The evaluation stage persists each metric's projection under `comparable_metrics` in
`evaluation_report.json`. The generator reads only `comparable_metrics`, so a newly added
metric charts itself with **zero** generator changes — the same Open/Closed property the metric
registry gives construction. Metrics that do not reduce to scalars (for example confidence
binning, which is a reliability curve) return `{}` and are shown via record-level overlays
instead.

### Seam 2 — evaluation metadata sidecar

The evaluation stage writes `eval_metadata.json` beside the report so each run self-describes
without a registry query:

```json
{
  "predictions_ref": "predictions.jsonl",
  "expected_labels_ref": "co1_lca_result.tsv",
  "model_ref": "h3-omni:4",
  "metrics": ["f1", "hierarchical_f1"],
  "taxonomic_levels": ["kingdom", "genus", "species"],
  "n_expected": 12345,
  "git_commit": "<sha or null>",
  "created_at": "<iso-8601>"
}
```

`model_ref` is read from the first prediction record's `source`; `git_commit` is best-effort
from the CI environment. This lets the generator group and label runs (by `model_ref` /
`expected_labels_ref`) from local artifacts alone.

## Visualisation (Plotly.js, client-side, self-contained HTML)

1. Headline table — one row per run: model version, data version, headline per metric; sortable.
2. Grouped bar chart per metric — x = taxonomic rank, grouped bars = model version, faceted by
   data version; consistent palette; one plain-language sentence per metric.
3. Delta view — pick a baseline run; table plus diverging bars of change vs baseline
   (green improvement, red regression, grey n/a).
4. Record-level analyses (later phase) — per-kingdom known-masked accuracy across versions;
   confidence calibration overlay; per-id agreement diff between two model versions.
5. Provenance footer — script path, run list with `git_commit` / `aml_run_id`, generation
   timestamp, and the reference labels each run used.

## Inputs — a typed comparison spec

Consistent with the repository's Pydantic-contract convention:

```yaml
baseline: e0-frozen           # label used for deltas
metrics: [f1, hierarchical_f1, biological_consistency]
ranks: [kingdom, phylum, class, order, family, genus, species]
runs:
  - {label: e0-frozen,   model_version: "m:3", data_version: "co1@2025-05", report_dir: runs/e0_frozen}
  - {label: e0-finetune, model_version: "m:4", data_version: "co1@2025-05", report_dir: runs/e0_finetune}
```

`RunRef` and `ComparisonSpec` Pydantic models; `report_dir` is a local folder (phase 1) or an
`aml_run_id` (phase 2).

## Phasing

- Phase 1 (MVP, local, dependency-light). `scripts/compare_runs.py`: read each report and its
  `eval_metadata.json` -> normalise `comparable_metrics` into a tidy long table
  `(run, model_version, data_version, metric, rank, value)` -> emit HTML with embedded JSON and
  Plotly.js. Guardrail: skip or warn when runs used different `metrics` or `taxonomic_levels`.
  Normalisation and delta computation are pure functions and unit-tested.
- Phase 2 (AML integration). Resolve runs by ADR 006 tag query
  (`model_version` / `dataset_version`), download report artifacts to a temp dir, feed phase 1.
- Phase 3 (record-level analyses and job wrapper). Per-kingdom and error breakdowns from
  `*_records.jsonl`; an AML component that runs the comparison and registers the HTML artifact.

## Limitations to surface in every report

- Cross-**data-version** comparisons change the reference labels, so metrics are not
  like-for-like; deltas are only strictly valid within a fixed data version.
- Records exist only for **matched** model predictions (the intersection with the reference
  labels); cross-version record joins are limited to the shared id intersection.
- Only runs sharing the same `metrics` and `taxonomic_levels` are directly comparable.

## Testing

- Unit: report JSON -> tidy rows on a two-report fixture; delta and baseline logic; guardrail on
  mismatched levels; each metric's `comparable()` projection.
- Smoke: HTML is produced, contains the expected chart containers, and references no network
  resources beyond the Plotly.js CDN.
