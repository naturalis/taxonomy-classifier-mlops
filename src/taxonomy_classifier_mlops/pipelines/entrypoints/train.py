"""Entrypoint for the h3_training component."""

from __future__ import annotations

import argparse
from pathlib import Path

from ...training import run_training
from ..contracts import TrainingParams
from .logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="H3 training stage")
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-ids", required=True)
    parser.add_argument("--val-ids", required=True)
    parser.add_argument("--model-name", default="zehui127/Omni-DNA-20M")
    parser.add_argument(
        "--allow-unpinned-remote-code",
        type=lambda v: str(v).strip().lower() in {"1", "true", "yes", "on"},
        default=False,
        help=(
            "Allow trust_remote_code loading for model names not present in the pinned-revision "
            "allowlist. Disabled by default for secure/reproducible training."
        ),
    )
    parser.add_argument("--encoder-mode", default="finetune")
    parser.add_argument("--taxonomic-levels", default="phylum,class,order,family,genus")
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", default="fp16")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument(
        "--preprocessing-config",
        default=None,
        help="Path to the dataset stage's preprocessing_config.json (for inference parity).",
    )
    parser.add_argument("--output-dir", required=True)
    return parser


def build_params(args: argparse.Namespace) -> TrainingParams:
    levels = tuple(level.strip() for level in args.taxonomic_levels.split(",") if level.strip())
    return TrainingParams(
        model_name=args.model_name,
        allow_unpinned_remote_code=args.allow_unpinned_remote_code,
        encoder_mode=args.encoder_mode,
        taxonomic_levels=levels,
        max_seq_length=args.max_seq_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        num_workers=args.num_workers,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = build_parser().parse_args(argv)
    run_training(
        data=Path(args.data),
        train_ids=Path(args.train_ids),
        val_ids=Path(args.val_ids),
        params=build_params(args),
        output_dir=Path(args.output_dir),
        preprocessing_config=(
            Path(args.preprocessing_config) if args.preprocessing_config else None
        ),
    )


if __name__ == "__main__":
    main()
