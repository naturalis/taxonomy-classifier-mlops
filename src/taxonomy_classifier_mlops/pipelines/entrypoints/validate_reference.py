"""Entrypoint: validate a consumer-supplied reference database (ADR 009).

Writes ``reference_validation_report.json`` and exits non-zero when hard checks fail, so it can
gate a pipeline or a local pre-flight before training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ...datasets.reference_validation import (
    ReferenceValidationThresholds,
    validate_reference_table,
    write_reference_validation_report,
)
from .logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a reference database")
    parser.add_argument("--reference", required=True, help="Reference table (.tsv/.csv/.parquet).")
    parser.add_argument("--output", required=True, help="Directory for the validation report.")
    parser.add_argument("--min-records", type=int, default=1)
    parser.add_argument("--min-id-fraction", type=float, default=1.0)
    parser.add_argument("--min-sequence-fraction", type=float, default=1.0)
    parser.add_argument("--max-ambiguous-fraction", type=float, default=0.05)
    parser.add_argument("--min-length", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = build_parser().parse_args(argv)
    thresholds = ReferenceValidationThresholds(
        min_records=args.min_records,
        min_id_fraction=args.min_id_fraction,
        min_sequence_fraction=args.min_sequence_fraction,
        max_ambiguous_fraction=args.max_ambiguous_fraction,
        min_length=args.min_length,
    )
    report = validate_reference_table(Path(args.reference), thresholds)
    report_path = write_reference_validation_report(report, Path(args.output))
    if not report.passed:
        raise SystemExit(
            f"reference validation failed: {'; '.join(report.failures)} (report: {report_path})"
        )


if __name__ == "__main__":
    main()
