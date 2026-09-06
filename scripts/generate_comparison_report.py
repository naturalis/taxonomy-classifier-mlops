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

Usage::

    python scripts/generate_comparison_report.py --spec compare.yml --out comparison_report.html
"""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument(
        "--out", default="comparison_report.html", help="Output HTML path."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    spec = ComparisonSpec.model_validate(_load_spec(Path(args.spec)))
    html = generate_report(spec)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} comparing {len(spec.runs)} run(s).")


if __name__ == "__main__":
    main()
