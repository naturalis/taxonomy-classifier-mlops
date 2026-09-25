"""Entrypoint for the h3_dataset component."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ...datasets import run_dataset, run_ground_truth_dataset, run_query_dataset
from ..contracts import DatasetParams, GroundTruthParams, QueryDatasetParams
from .logging_config import configure_logging


def _str2bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _require(args: argparse.Namespace, *names: str) -> None:
    """Exit with a clear message when args required by the selected mode are missing."""
    missing = [f"--{name.replace('_', '-')}" for name in names if getattr(args, name) in (None, "")]
    if missing:
        raise SystemExit(f"mode '{args.mode}' requires: {', '.join(missing)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="H3 dataset stage")
    parser.add_argument(
        "--mode", choices=("reference", "query", "ground_truth"), default="reference"
    )
    parser.add_argument("--raw", required=True)
    parser.add_argument("--reference-db", default=None)
    parser.add_argument("--marker", default=None)
    parser.add_argument("--refdb-source", default=None)
    parser.add_argument("--refdb-snapshot", default=None)
    parser.add_argument("--crop-mode", choices=("fixed", "primer"), default="fixed")
    parser.add_argument("--primer-set", default=None)
    parser.add_argument("--crop-start", type=int, default=None)
    parser.add_argument("--crop-end", type=int, default=None)
    parser.add_argument("--forward-primer", default=None)
    parser.add_argument("--reverse-primer", default=None)
    parser.add_argument("--primer-max-mismatches", type=int, default=0)
    parser.add_argument("--max-ambiguous-fraction", type=float, default=0.05)
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--filter-marker", type=_str2bool, default=True)
    parser.add_argument(
        "--include-rank",
        default=None,
        help="Taxonomic rank to filter on (inclusion); omit to keep all records.",
    )
    parser.add_argument(
        "--include-rank-values",
        default=None,
        help="Comma-separated values to keep at --include-rank (case-insensitive).",
    )
    parser.add_argument("--taxonomy-cleaning", default="default_v1")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--dedup", type=_str2bool, default=True)
    parser.add_argument(
        "--conflict-policy", choices=("drop", "lca", "first_sorted"), default="drop"
    )
    parser.add_argument("--stratify", type=_str2bool, default=False)
    parser.add_argument("--stratify-rank", default="family")
    parser.add_argument("--min-stratum-size", type=int, default=2)
    parser.add_argument("--subsample", type=_str2bool, default=False)
    parser.add_argument("--subsample-target", type=int, default=125000)
    parser.add_argument("--subsample-min-per-family", type=int, default=5)
    parser.add_argument("--subsample-max-per-family", type=int, default=2000)
    parser.add_argument("--subsample-stratify-rank", default="family")
    parser.add_argument("--rare-collapse", type=_str2bool, default=False)
    parser.add_argument("--rare-min-genus", type=int, default=5)
    parser.add_argument("--rare-min-species", type=int, default=10)
    parser.add_argument("--output-format", choices=("tsv", "parquet"), default="tsv")
    parser.add_argument("--write-jsonl", type=_str2bool, default=True)
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Cap input records read (0 = no cap). Reads the FIRST N in file order -- a "
        "non-random head-of-file prefix, applied before filtering; profiling/smoke use only.",
    )
    parser.add_argument("--curated", default=None)
    parser.add_argument("--splits", default=None)
    # Query / ground-truth mode: primary output folder and their specific inputs.
    parser.add_argument("--output", default=None, help="Output dir for query/ground_truth modes.")
    parser.add_argument("--preprocessing-config-ref", default=None)
    parser.add_argument("--reference-dataset", default=None)
    parser.add_argument("--match-by", choices=("id", "sequence_hash"), default="id")
    parser.add_argument("--coverage-threshold", type=float, default=1.0)
    parser.add_argument("--rare-collapse-ref", default=None)
    # Optional file-level outputs mirror single artifacts out of the curated/splits folders
    # so an Azure ML pipeline can bind them into the training/inference file inputs (which
    # cannot sub-path a folder output). Unset for standalone folder-only runs.
    parser.add_argument("--curated-table-out", default=None)
    parser.add_argument("--train-ids-out", default=None)
    parser.add_argument("--val-ids-out", default=None)
    parser.add_argument("--preprocessing-config-out", default=None)
    return parser


def build_params(args: argparse.Namespace) -> DatasetParams:
    return DatasetParams(
        marker=args.marker,
        refdb_source=args.refdb_source,
        refdb_snapshot=args.refdb_snapshot,
        crop_mode=args.crop_mode,
        primer_set=args.primer_set,
        crop_start=args.crop_start,
        crop_end=args.crop_end,
        forward_primer=args.forward_primer,
        reverse_primer=args.reverse_primer,
        primer_max_mismatches=args.primer_max_mismatches,
        max_ambiguous_fraction=args.max_ambiguous_fraction,
        min_length=args.min_length,
        filter_marker=args.filter_marker,
        include_rank=args.include_rank or None,
        include_rank_values=(
            tuple(v.strip() for v in (args.include_rank_values or "").split(",") if v.strip())
            or None
        ),
        taxonomy_cleaning=args.taxonomy_cleaning,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        dedup=args.dedup,
        conflict_policy=args.conflict_policy,
        stratify=args.stratify,
        stratify_rank=args.stratify_rank,
        min_stratum_size=args.min_stratum_size,
        subsample=args.subsample,
        subsample_target=args.subsample_target,
        subsample_min_per_family=args.subsample_min_per_family,
        subsample_max_per_family=args.subsample_max_per_family,
        subsample_stratify_rank=args.subsample_stratify_rank,
        rare_collapse=args.rare_collapse,
        rare_min_genus=args.rare_min_genus,
        rare_min_species=args.rare_min_species,
        output_format=args.output_format,
        write_jsonl=args.write_jsonl,
        max_records=args.max_records,
    )


def build_query_params(args: argparse.Namespace) -> QueryDatasetParams:
    return QueryDatasetParams(
        preprocessing_config_ref=args.preprocessing_config_ref,
        marker=args.marker,
        crop_mode=args.crop_mode,
        primer_set=args.primer_set,
        crop_start=args.crop_start,
        crop_end=args.crop_end,
        forward_primer=args.forward_primer,
        reverse_primer=args.reverse_primer,
        primer_max_mismatches=args.primer_max_mismatches,
        max_ambiguous_fraction=args.max_ambiguous_fraction,
        min_length=args.min_length,
        output_format=args.output_format,
        max_records=args.max_records,
    )


def build_ground_truth_params(args: argparse.Namespace) -> GroundTruthParams:
    return GroundTruthParams(
        reference_dataset=args.reference_dataset,
        match_by=args.match_by,
        coverage_threshold=args.coverage_threshold,
        taxonomy_cleaning=args.taxonomy_cleaning,
        include_rank=args.include_rank or None,
        include_rank_values=(
            tuple(v.strip() for v in (args.include_rank_values or "").split(",") if v.strip())
            or None
        ),
        rare_collapse_ref=args.rare_collapse_ref,
        output_format=args.output_format,
    )


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.mode == "query":
        _require(args, "output")
        run_query_dataset(Path(args.raw), build_query_params(args), Path(args.output))
    elif args.mode == "ground_truth":
        _require(args, "output", "reference_dataset")
        run_ground_truth_dataset(Path(args.raw), build_ground_truth_params(args), Path(args.output))
    else:
        _require(
            args, "reference_db", "marker", "refdb_source", "refdb_snapshot", "curated", "splits"
        )
        params = build_params(args)
        curated_dir = Path(args.curated)
        splits_dir = Path(args.splits)
        run_dataset(
            raw=Path(args.raw),
            reference_db=Path(args.reference_db),
            params=params,
            curated_dir=curated_dir,
            splits_dir=splits_dir,
        )
        _emit_file_outputs(args, params, curated_dir, splits_dir)
    _ensure_declared_outputs(args)


def _ensure_declared_outputs(args: argparse.Namespace) -> None:
    """Create any component-declared outputs the current mode did not produce.

    Azure ML declares every component output for all modes and fails the run if one is not
    written, so a query/ground-truth run still emits the (empty) reference outputs and vice
    versa. Folder outputs become empty directories; the mirror file outputs are touched only
    when the mode did not already write them.
    """
    for folder in (args.output, args.curated, args.splits):
        if folder:
            Path(folder).mkdir(parents=True, exist_ok=True)
    for file_out in (
        args.curated_table_out,
        args.train_ids_out,
        args.val_ids_out,
        args.preprocessing_config_out,
    ):
        if file_out and not Path(file_out).exists():
            Path(file_out).parent.mkdir(parents=True, exist_ok=True)
            Path(file_out).touch()


def _emit_file_outputs(
    args: argparse.Namespace,
    params: DatasetParams,
    curated_dir: Path,
    splits_dir: Path,
) -> None:
    """Copy single curated/splits artifacts to the optional file-output paths (pipeline handoff)."""
    suffix = "parquet" if params.output_format == "parquet" else "tsv"
    mapping = {
        args.curated_table_out: curated_dir / f"curated_taxonomy.{suffix}",
        args.train_ids_out: splits_dir / "train_ids.txt",
        args.val_ids_out: splits_dir / "val_ids.txt",
        args.preprocessing_config_out: curated_dir / "preprocessing_config.json",
    }
    for destination, source in mapping.items():
        if destination:
            shutil.copyfile(source, destination)


if __name__ == "__main__":
    main()
