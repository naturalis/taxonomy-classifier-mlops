"""Resolve comparison runs from Azure ML by downloading each job's evaluation report.

Phase 2 of ``docs/design/model_data_comparison_report.md``. The Azure ML SDK is an optional extra
(``azure``); it is imported lazily inside :func:`azure_downloader` so importing this module — and
the pure reporting code — never requires the SDK. The download step is injected as a ``Downloader``
callable, so the resolution logic is testable without a workspace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .comparison import ComparisonSpec, RunRef

# Populate ``dest`` with an Azure ML job's ``report`` output (evaluation_report.json et al.).
Downloader = Callable[[str, Path], None]


def _find_report_dir(root: Path) -> Path:
    """Locate the folder containing evaluation_report.json under a downloaded output tree."""
    for candidate in sorted(root.rglob("evaluation_report.json")):
        return candidate.parent
    raise FileNotFoundError(f"no evaluation_report.json found under {root}")


def materialize_runs(spec: ComparisonSpec, workdir: Path, downloader: Downloader) -> ComparisonSpec:
    """Return a spec whose AML-sourced runs are downloaded locally and point at ``report_dir``.

    Local runs (those already carrying ``report_dir``) pass through unchanged.
    """
    resolved: list[RunRef] = []
    for run in spec.runs:
        if not run.aml_job:
            resolved.append(run)
            continue
        dest = Path(workdir) / run.label
        dest.mkdir(parents=True, exist_ok=True)
        downloader(run.aml_job, dest)
        report_dir = _find_report_dir(dest)
        resolved.append(run.model_copy(update={"report_dir": str(report_dir), "aml_job": None}))
    return spec.model_copy(update={"runs": tuple(resolved)})


def azure_downloader(
    subscription: str, resource_group: str, workspace: str, *, output_name: str = "report"
) -> Downloader:
    """A ``Downloader`` backed by the Azure ML SDK (requires the ``azure`` extra)."""

    def _download(job_name: str, dest: Path) -> None:
        from azure.ai.ml import MLClient  # lazy: optional dependency
        from azure.identity import DefaultAzureCredential

        client = MLClient(DefaultAzureCredential(), subscription, resource_group, workspace)
        client.jobs.download(name=job_name, download_path=str(dest), output_name=output_name)

    return _download
