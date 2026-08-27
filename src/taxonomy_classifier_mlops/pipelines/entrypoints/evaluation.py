"""Entrypoint for the h3_evaluation component."""

from __future__ import annotations

import argparse
from pathlib import Path

from ...evaluation import run_evaluation
from ..contracts import SUPPORTED_EVALUATION_METRICS, EvaluationParams
from .logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="H3 evaluation stage")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--metrics", default=",".join(SUPPORTED_EVALUATION_METRICS))
    parser.add_argument("--taxonomic-levels", default="species,genus,family")
    parser.add_argument("--baseline-refs", default="blast,lca")
    parser.add_argument("--report", required=True)
    return parser


def build_params(args: argparse.Namespace) -> EvaluationParams:
    return EvaluationParams(
        metrics=tuple(args.metrics.split(",")),
        taxonomic_levels=tuple(args.taxonomic_levels.split(",")),
        baseline_refs=tuple(args.baseline_refs.split(",")),
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = build_parser().parse_args(argv)
    run_evaluation(
        predictions=Path(args.predictions),
        baseline=Path(args.baseline),
        params=build_params(args),
        report_dir=Path(args.report),
        truth=Path(args.truth) if args.truth else None,
    )


if __name__ == "__main__":
    main()
