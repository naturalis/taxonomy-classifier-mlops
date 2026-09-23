"""Generate an HTML dashboard comparing evaluation results across runs.

Reads a comparison spec (YAML or JSON) that lists runs — each a folder with an
``evaluation_report.json`` (and optional ``eval_metadata.json``) — and renders a self-contained
HTML page with headline metrics, per-rank grouped bar charts, and deltas versus a baseline. See
``docs/design/model_data_comparison_report.md``.

Spec example (``compare.yml``)::

    title: CO1 E0 frozen vs finetune
    baseline: e0-frozen
    runs:
      - {label: e0-frozen,   report_dir: runs/e0_frozen}
      - {label: e0-finetune, report_dir: runs/e0_finetune}

Runs may instead name an Azure ML job (``aml_job: <job-name>``); pass
``--subscription/--resource-group/--workspace`` to download each job's ``report`` output first
(requires the ``azure`` extra).

Usage::

    python scripts/generate_comparison_report.py --spec compare.yml --out comparison_report.html
"""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from taxonomy_classifier_mlops.reporting import ComparisonSpec, generate_report


def _load_spec(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yml", ".yaml"):
        import yaml  # type: ignore[import-untyped]

        return yaml.safe_load(text)
    return json.loads(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model/data comparison report")
    parser.add_argument("--spec", required=True, help="Comparison spec (.yml or .json).")
    parser.add_argument("--out", default="comparison_report.html", help="Output HTML path.")
    parser.add_argument(
        "--subscription", default=None, help="Azure subscription (for aml_job runs)."
    )
    parser.add_argument("--resource-group", default=None, help="Resource group (for aml_job runs).")
    parser.add_argument("--workspace", default=None, help="Azure ML workspace (for aml_job runs).")
    parser.add_argument(
        "--workdir", default=None, help="Download dir for AML artifacts (temp if unset)."
    )
    return parser


def _resolve_aml(
    spec: ComparisonSpec, args: argparse.Namespace, parser: argparse.ArgumentParser, workdir: Path
) -> ComparisonSpec:
    if not any(run.aml_job for run in spec.runs):
        return spec
    from taxonomy_classifier_mlops.reporting import azure_downloader, materialize_runs

    missing = [n for n in ("subscription", "resource_group", "workspace") if not getattr(args, n)]
    if missing:
        parser.error("aml_job runs require --" + ", --".join(m.replace("_", "-") for m in missing))
    downloader = azure_downloader(args.subscription, args.resource_group, args.workspace)
    return materialize_runs(spec, workdir, downloader)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    spec = ComparisonSpec.model_validate(_load_spec(Path(args.spec)))
    needs_aml = any(run.aml_job for run in spec.runs)
    with ExitStack() as stack:
        # A user-supplied --workdir is kept; an auto-created temp dir is removed after the
        # report is rendered so repeated runs/CI don't accumulate downloaded artifacts.
        if args.workdir:
            workdir = Path(args.workdir)
        elif needs_aml:
            workdir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="cmp_")))
        else:
            workdir = Path(".")
        spec = _resolve_aml(spec, args, parser, workdir)
        html = generate_report(spec)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} comparing {len(spec.runs)} run(s).")


if __name__ == "__main__":
    main()
