"""Entrypoint for the h3_inference component."""

from __future__ import annotations

import argparse
from pathlib import Path

from ...inference import run_inference
from ..contracts import InferenceParams
from .logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="H3 batch inference stage")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-format", default="jsonl", choices=["jsonl"])
    parser.add_argument("--predictions", required=True)
    return parser


def build_params(args: argparse.Namespace) -> InferenceParams:
    return InferenceParams(
        model_ref=args.model,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        output_format=args.output_format,
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = build_parser().parse_args(argv)
    run_inference(
        model=Path(args.model),
        data=Path(args.data),
        params=build_params(args),
        predictions_dir=Path(args.predictions),
    )


if __name__ == "__main__":
    main()
