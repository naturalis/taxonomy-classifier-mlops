"""Read comparison-run artifacts (``evaluation_report.json`` + optional ``eval_metadata.json``)."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import ComparisonSpec, LoadedRun, RunRef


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
