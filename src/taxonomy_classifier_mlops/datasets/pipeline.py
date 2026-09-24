"""Dataset pipeline stage: clean, crop, validate, and split sequence records."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from ..pipelines.contracts import DatasetParams, GroundTruthParams, QueryDatasetParams
from ..pipelines.lineage import write_lineage
from ..preprocessing import (
    TAXONOMY_RANKS,
    PreprocessingConfig,
    PreprocessingError,
    SequenceRecord,
    matches_marker,
    parse_header_taxonomy,
    parse_record_id,
    transform_record,
)
from ..preprocessing.taxonomy import get_cleaner
from .labels import RareCollapse, build_rare_collapse
from .readers import (
    iter_fasta_records,
    iter_tabular_rows,
    iter_tabular_sequence_records,
    normalize_tabular_row,
    resolve_fasta_sources,
)
from .splitting import (
    HashGroup,
    LabelledUnit,
    collapse_duplicates,
    compute_sequence_hash,
    split_hash_groups,
    subsample_train,
)
from .writers import CuratedTableWriter

logger = logging.getLogger(__name__)

# Emitted when the profiling-only input cap is active: islice takes a non-random head-of-file
# prefix before any filtering, so a non-zero value silently discards the tail of the source.
_MAX_RECORDS_WARNING = (
    "max_records=%d is set: reading only the first N records in file order (a non-random "
    "head-of-file prefix, applied before filtering/dedup/subsample; the rest of the source is "
    "discarded). This is a profiling/smoke knob -- unset it (0) for production data selection."
)

# Sidecar sequence-hash width: 128 bits (32 hex chars) keeps dedup collisions negligible at
# ~19M records while halving the in-memory hash footprint versus the full 64-char digest.
_SIDECAR_HASH_CHARS = 32


def read_fasta(path: Path) -> list[SequenceRecord]:
    """Read sequence records from a FASTA file, directory of FASTA files, or ``.zip``.

    Thin wrapper over the streaming reader in :mod:`.readers`, retained for backward
    compatibility. Prefer :func:`.readers.iter_fasta_records` for bounded-memory
    consumption; this helper materialises all records in a list.
    """
    sources, _excluded = resolve_fasta_sources(Path(path))
    return list(iter_fasta_records(sources))


def split_ids(ids: list[str], params: DatasetParams) -> tuple[list[str], list[str], list[str]]:
    """Deterministically split ids into train/val/test by the configured fractions."""
    shuffled = sorted(ids)
    random.Random(params.split_seed).shuffle(shuffled)  # nosec B311
    total = len(shuffled)
    n_train = int(total * params.train_fraction)
    n_val = int(total * params.val_fraction)
    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test


def _peak_rss_mb() -> float | None:
    """Return peak resident set size in MiB, or ``None`` where unavailable (e.g. Windows).

    ``ru_maxrss`` is reported in kilobytes on Linux and in bytes on macOS; normalise both
    to MiB so the measurement is comparable across the dev machine and the AML Linux node.
    """
    try:
        import resource
    except ImportError:  # pragma: no cover - non-unix platforms
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(peak / divisor, 1)


def _summarize_label_distribution(
    rank_label_counts: dict[str, Counter[str]],
    is_unknown: Callable[[str], bool],
    top_n: int = 10,
) -> dict[str, object]:
    """Compact per-rank label distribution for the manifest.

    For each rank: total curated rows, distinct non-unknown labels, unknown/blank count, and
    the ``top_n`` most frequent non-unknown labels. Fine ranks (genus/species) are truncated to
    ``top_n`` so the manifest stays small while still surfacing class imbalance.
    """
    distribution: dict[str, object] = {}
    for rank, counts in rank_label_counts.items():
        total = sum(counts.values())
        unknown = sum(c for label, c in counts.items() if is_unknown(label))
        known = sorted(
            ((label, c) for label, c in counts.items() if not is_unknown(label)),
            key=lambda kv: (-kv[1], kv[0]),
        )
        distribution[rank] = {
            "total": total,
            "distinct": len(known),
            "unknown": unknown,
            "top": [[label, c] for label, c in known[:top_n]],
        }
    return distribution


@dataclass
class _Pass1Result:
    """Outputs of the streaming pass-1 curation: the in-memory sidecar plus the on-disk store."""

    units: list[LabelledUnit]
    temp_path: Path
    input_records: int
    dropped_by_marker: int
    dropped: int
    dropped_by_filter: int
    filter_cascade_corrected: int
    records_with_taxonomy: int
    curated_records: int
    rank_label_counts: dict[str, Counter[str]]


@dataclass
class _SplitResult:
    """Train/val/test id lists plus the split bookkeeping surfaced in the manifest."""

    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    train_ids_full: list[str]
    dedup_conflicts: int
    unique_hashes: int
    rare_collapse: RareCollapse
    rare_collapse_counts: dict[str, int]
    subsampled_train_count: int


def _passes_include_filter(
    taxonomy: Mapping[str, str],
    include_rank: str | None,
    include_values: set[str],
) -> bool:
    """Whether a record passes the inclusion filter, evaluated on *cascaded* taxonomy.

    Both the reference and ground-truth paths call this on a cascade-cleaned taxonomy, so a
    named rank beneath an unresolved ancestor reads as ``unknown`` and is excluded in both
    (keeping the two filters in lock-step). ``include_rank`` unset keeps every record.
    """
    if include_rank is None:
        return True
    return (taxonomy.get(include_rank) or "").strip().lower() in include_values


def _build_preprocessing_config(params: DatasetParams) -> PreprocessingConfig:
    """Resolve the shared crop/clean transform config from the dataset params."""
    return PreprocessingConfig(
        marker=params.marker,
        crop_mode=params.crop_mode,
        primer_set=params.primer_set,
        crop_start=params.crop_start,
        crop_end=params.crop_end,
        forward_primer=params.forward_primer,
        reverse_primer=params.reverse_primer,
        primer_max_mismatches=params.primer_max_mismatches,
        max_ambiguous_fraction=params.max_ambiguous_fraction,
        taxonomy_cleaning=params.taxonomy_cleaning,
    )


def _curate_pass1(
    sources: list[Path],
    config: PreprocessingConfig,
    params: DatasetParams,
    curated_dir: Path,
) -> _Pass1Result:
    """Pass 1 (stream): transform/filter each record, append the curated row (id + raw
    taxonomy + sequence) to a temporary on-disk store, and keep only a compact sidecar in
    memory (id, truncated sequence hash, interned taxonomy). The big sequence payload is
    never fully resident, so a full BOLD-scale build fits a standard node (CO1 scale-up
    plan, two-pass architecture). ``curated.jsonl`` is written inline when requested.
    """
    record_stream: Iterator[SequenceRecord] = iter_fasta_records(sources)
    if params.max_records > 0:
        logger.warning(_MAX_RECORDS_WARNING, params.max_records)
        record_stream = islice(record_stream, params.max_records)

    units: list[LabelledUnit] = []
    input_records = 0
    dropped_by_marker = 0
    dropped = 0
    dropped_by_filter = 0
    records_with_taxonomy = 0
    curated_records = 0
    # Inclusion filter on one rank (case-insensitive); unset keeps all records. The filter is
    # evaluated on the cascaded taxonomy so a named rank under an unresolved ancestor reads as
    # ``unknown`` and is excluded -- matching ground-truth mode (see _passes_include_filter).
    include_rank = params.include_rank
    include_values = {v.strip().lower() for v in (params.include_rank_values or ()) if v.strip()}
    cleaner = get_cleaner(params.taxonomy_cleaning)
    # Records the cascade newly excludes vs a raw-header filter (parity bookkeeping).
    filter_cascade_corrected = 0
    # Per-rank label tally over the curated rows, summarized into the manifest for
    # class-imbalance/error analysis (no label distribution was persisted before).
    rank_label_counts: dict[str, Counter[str]] = {rank: Counter() for rank in TAXONOMY_RANKS}

    jsonl_handle = (
        (curated_dir / "curated.jsonl").open("w", encoding="utf-8") if params.write_jsonl else None
    )
    # Place the pass-1 temp store beside the curated outputs (on the rw_mount volume) rather
    # than the host's default temp dir, which on Azure ML is often a small ephemeral disk. The
    # store can reach CO1 scale, so co-locating it with ``curated_dir`` avoids mid-run disk
    # exhaustion and keeps the temp and final tables on the same filesystem.
    temp_fd, temp_name = tempfile.mkstemp(prefix="curated_", suffix=".tsv", dir=curated_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8") as temp_handle:
            for record in record_stream:
                input_records += 1
                if params.filter_marker and not matches_marker(record.header or "", params.marker):
                    dropped_by_marker += 1
                    continue
                try:
                    transformed = transform_record(record, config)
                except PreprocessingError:
                    dropped += 1
                    continue
                if transformed.length < params.min_length:
                    dropped += 1
                    continue
                taxonomy = parse_header_taxonomy(record.header or "")
                if include_rank is not None:
                    cascaded = dict(
                        zip(
                            TAXONOMY_RANKS,
                            cleaner.cascade([taxonomy.get(r, "") for r in TAXONOMY_RANKS]),
                        )
                    )
                    if not _passes_include_filter(cascaded, include_rank, include_values):
                        dropped_by_filter += 1
                        # The raw header names the rank, but an unresolved ancestor collapses
                        # it to ``unknown``; count it as a cascade-corrected exclusion.
                        if (taxonomy.get(include_rank) or "").strip().lower() in include_values:
                            filter_cascade_corrected += 1
                        continue
                curated_records += 1
                if taxonomy:
                    records_with_taxonomy += 1
                ranks = [taxonomy.get(rank, "") for rank in TAXONOMY_RANKS]
                for rank_name, value in zip(TAXONOMY_RANKS, ranks):
                    rank_label_counts[rank_name][value] += 1
                temp_handle.write("\t".join([transformed.id, *ranks, transformed.sequence]) + "\n")
                if jsonl_handle is not None:
                    jsonl_handle.write(transformed.model_dump_json() + "\n")
                units.append(
                    LabelledUnit(
                        id=transformed.id,
                        sequence_hash=compute_sequence_hash(transformed.sequence)[
                            :_SIDECAR_HASH_CHARS
                        ],
                        taxonomy=tuple(sys.intern(value) for value in ranks),
                    )
                )
    finally:
        if jsonl_handle is not None:
            jsonl_handle.close()

    return _Pass1Result(
        units=units,
        temp_path=temp_path,
        input_records=input_records,
        dropped_by_marker=dropped_by_marker,
        dropped=dropped,
        dropped_by_filter=dropped_by_filter,
        filter_cascade_corrected=filter_cascade_corrected,
        records_with_taxonomy=records_with_taxonomy,
        curated_records=curated_records,
        rank_label_counts=rank_label_counts,
    )


def _compute_splits(units: list[LabelledUnit], params: DatasetParams) -> _SplitResult:
    """Leakage-safe train/val/test split.

    Collapse identical sequences to hash groups so duplicates never straddle splits, partition
    the groups (optionally stratified), compute the rare-label collapse on the TRAIN split only,
    optionally subsample the train split, then expand each representative back to every member id
    so no curated row is orphaned.
    """
    if params.dedup:
        groups, dedup_conflicts = collapse_duplicates(units, params.conflict_policy)
    else:
        groups = [HashGroup(u.sequence_hash, u.id, u.taxonomy) for u in units]
        dedup_conflicts = 0
    unique_hashes = len({u.sequence_hash for u in units})
    train_ids, val_ids, test_ids = split_hash_groups(
        groups,
        train_fraction=params.train_fraction,
        val_fraction=params.val_fraction,
        seed=params.split_seed,
        stratify=params.stratify,
        stratify_rank_index=TAXONOMY_RANKS.index(params.stratify_rank),
        min_stratum_size=params.min_stratum_size,
    )

    # Rare-label collapse is computed on the TRAIN split only (avoids leaking val/test
    # label frequencies into the training label space) and then applied to every emitted
    # row so the label columns are consistent across splits.
    train_id_set = set(train_ids)
    rare_collapse = RareCollapse(frozenset(), frozenset())
    rare_collapse_counts = {"genus": 0, "species": 0}
    if params.rare_collapse:
        train_taxonomies: list[Mapping[str, str]] = [
            dict(zip(TAXONOMY_RANKS, unit.taxonomy)) for unit in units if unit.id in train_id_set
        ]
        rare_collapse = build_rare_collapse(
            train_taxonomies,
            min_genus=params.rare_min_genus,
            min_species=params.rare_min_species,
        )
        rare_collapse_counts = {
            "genus": len(rare_collapse.rare_genera),
            "species": len(rare_collapse.rare_species),
        }

    # Optional stratified subsample of the train split, preserving strata defined by
    # ``subsample_stratify_rank`` (family by default). The full train ids are retained in
    # ``train_ids_full.txt`` for reproducibility and larger reruns.
    stratum_index = TAXONOMY_RANKS.index(params.subsample_stratify_rank)
    id_to_stratum = {g.representative_id: g.taxonomy[stratum_index] for g in groups}
    train_ids_full = train_ids
    subsampled_train_count = len(train_ids)
    if params.subsample:
        train_ids = subsample_train(
            train_ids,
            id_to_stratum,
            target=params.subsample_target,
            min_per_family=params.subsample_min_per_family,
            max_per_family=params.subsample_max_per_family,
            seed=params.split_seed,
        )
        subsampled_train_count = len(train_ids)

    # Whole-cluster assignment: dedup collapsed each set of identical sequences to a single
    # representative for splitting, but every duplicate member must still land in a split so
    # no curated row is orphaned. Expand each representative back to all ids that share its
    # hash. All copies of a sequence share one hash and therefore ride into the same split,
    # so the split stays leakage-safe. In non-dedup mode each row is its own group, so this
    # is skipped entirely.
    if params.dedup:
        hash_to_member_ids: dict[str, list[str]] = {}
        for unit in units:
            hash_to_member_ids.setdefault(unit.sequence_hash, []).append(unit.id)
        rep_to_members = {
            group.representative_id: sorted(hash_to_member_ids[group.sequence_hash])
            for group in groups
        }
        train_ids = [mid for rep in train_ids for mid in rep_to_members.get(rep, [rep])]
        val_ids = [mid for rep in val_ids for mid in rep_to_members.get(rep, [rep])]
        test_ids = [mid for rep in test_ids for mid in rep_to_members.get(rep, [rep])]
        train_ids_full = [mid for rep in train_ids_full for mid in rep_to_members.get(rep, [rep])]
        subsampled_train_count = len(train_ids)

    return _SplitResult(
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        train_ids_full=train_ids_full,
        dedup_conflicts=dedup_conflicts,
        unique_hashes=unique_hashes,
        rare_collapse=rare_collapse,
        rare_collapse_counts=rare_collapse_counts,
        subsampled_train_count=subsampled_train_count,
    )


def _write_split_files(splits_dir: Path, split: _SplitResult, params: DatasetParams) -> None:
    """Write the train/val/test id manifests (and the pre-subsample full train ids)."""
    for name, ids in (("train", split.train_ids), ("val", split.val_ids), ("test", split.test_ids)):
        text = "\n".join(ids)
        (splits_dir / f"{name}_ids.txt").write_text(text + "\n" if text else "", encoding="utf-8")
    if params.subsample:
        text = "\n".join(split.train_ids_full)
        (splits_dir / "train_ids_full.txt").write_text(
            text + "\n" if text else "", encoding="utf-8"
        )


def _emit_curated_table(
    temp_path: Path,
    curated_dir: Path,
    header: list[str],
    rare_collapse: RareCollapse,
    params: DatasetParams,
) -> Path:
    """Pass 2 (stream the temp store): re-emit the labelled table (id + per-rank taxonomy +
    cropped sequence) consumable by the training stage, applying the collapse map to every row.
    The streaming writer never holds the whole table in memory.
    """
    rank_count = len(TAXONOMY_RANKS)
    suffix = "parquet" if params.output_format == "parquet" else "tsv"
    curated_table_path = curated_dir / f"curated_taxonomy.{suffix}"
    with CuratedTableWriter(header, curated_table_path, params.output_format) as writer:
        with temp_path.open("r", encoding="utf-8") as temp_handle:
            for line in temp_handle:
                cells = line.rstrip("\n").split("\t", rank_count + 1)
                row_id = cells[0]
                ranks = cells[1 : 1 + rank_count]
                sequence = cells[1 + rank_count]
                if params.rare_collapse:
                    collapsed = rare_collapse.apply(dict(zip(TAXONOMY_RANKS, ranks)))
                    ranks = [collapsed.get(rank, "") for rank in TAXONOMY_RANKS]
                writer.write_row([row_id, *ranks, sequence])
    return curated_table_path


def _write_config_artifacts(
    curated_dir: Path, config: PreprocessingConfig, rare_collapse: RareCollapse
) -> None:
    """Persist the resolved preprocessing config and the train-derived rare-collapse map.

    ``preprocessing_config.json`` lets training carry the transform into the model artifact and
    inference re-apply it (parity). ``rare_collapse.json`` lets ground-truth prep apply the same
    collapse (ADR 007); an empty map means no collapse was applied.
    """
    (curated_dir / "preprocessing_config.json").write_text(
        json.dumps(config.model_dump(), indent=2), encoding="utf-8"
    )
    (curated_dir / "rare_collapse.json").write_text(
        json.dumps(
            {
                "rare_genera": sorted(rare_collapse.rare_genera),
                "rare_species": sorted(rare_collapse.rare_species),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _build_manifest(
    params: DatasetParams,
    reference_db: Path,
    sources: list[Path],
    excluded_sources: list[str],
    pass1: _Pass1Result,
    split: _SplitResult,
    config: PreprocessingConfig,
    elapsed: float,
) -> dict[str, object]:
    """Assemble the run manifest summary from the pass-1 and split results."""
    label_distribution = _summarize_label_distribution(
        pass1.rank_label_counts, get_cleaner(params.taxonomy_cleaning).is_unknown
    )
    return {
        "marker": params.marker,
        "refdb_source": params.refdb_source,
        "refdb_snapshot": params.refdb_snapshot,
        "reference_db": str(reference_db),
        "input_records": pass1.input_records,
        "resolved_sources": [s.name for s in sources],
        "excluded_sources": excluded_sources,
        "filter_marker": params.filter_marker,
        "marker_filtered_records": pass1.input_records - pass1.dropped_by_marker,
        "dropped_by_marker": pass1.dropped_by_marker,
        "include_rank": params.include_rank,
        "include_rank_values": list(params.include_rank_values or []),
        "dropped_by_filter": pass1.dropped_by_filter,
        "filter_cascade_corrected": pass1.filter_cascade_corrected,
        "curated_records": pass1.curated_records,
        "records_with_taxonomy": pass1.records_with_taxonomy,
        "dropped_records": pass1.dropped,
        "split_counts": {
            "train": len(split.train_ids),
            "val": len(split.val_ids),
            "test": len(split.test_ids),
        },
        "unique_hashes": split.unique_hashes,
        "dedup": params.dedup,
        "dedup_conflicts": split.dedup_conflicts,
        "conflict_policy": params.conflict_policy,
        "stratify": params.stratify,
        "stratify_rank": params.stratify_rank,
        "subsample": params.subsample,
        "subsample_stratify_rank": params.subsample_stratify_rank,
        "subsampled_train_count": split.subsampled_train_count,
        "full_train_count": len(split.train_ids_full),
        "rare_collapse": params.rare_collapse,
        "rare_collapse_counts": split.rare_collapse_counts,
        "output_format": params.output_format,
        "write_jsonl": params.write_jsonl,
        "max_records": params.max_records,
        "elapsed_seconds": round(elapsed, 2),
        "records_per_second": round(pass1.input_records / elapsed) if pass1.input_records else 0,
        "peak_rss_mb": _peak_rss_mb(),
        "config_hash": config.config_hash(),
        "dataset_params_hash": params.params_hash(),
        "label_distribution": label_distribution,
        "preprocessing_config": config.model_dump(),
    }


def _write_lineage_sidecars(
    curated_dir: Path,
    splits_dir: Path,
    raw: Path,
    reference_db: Path,
    sources: list[Path],
    summary: dict[str, object],
    curated_table_path: Path,
    pass1: _Pass1Result,
    split: _SplitResult,
    config: PreprocessingConfig,
    params: DatasetParams,
) -> None:
    """Write the provenance sidecar to both output dirs so the registered assets self-describe."""
    lineage_inputs: dict[str, object] = {
        "raw": str(raw),
        "reference_db": str(reference_db),
        "resolved_sources": [s.name for s in sources],
    }
    lineage_outputs: dict[str, object] = {
        "curated_table": curated_table_path.name,
        "split_counts": summary["split_counts"],
        "curated_records": pass1.curated_records,
        "unique_hashes": split.unique_hashes,
    }
    lineage_config: dict[str, object] = {
        "marker": params.marker,
        "refdb_source": params.refdb_source,
        "refdb_snapshot": params.refdb_snapshot,
        "dataset_params_hash": params.params_hash(),
        "preprocessing_config_hash": config.config_hash(),
        "output_format": params.output_format,
    }
    for lineage_dir in (curated_dir, splits_dir):
        write_lineage(
            lineage_dir,
            stage="dataset",
            inputs=lineage_inputs,
            outputs=lineage_outputs,
            config=lineage_config,
        )


def run_dataset(
    raw: Path,
    reference_db: Path,
    params: DatasetParams,
    curated_dir: Path,
    splits_dir: Path,
) -> dict[str, object]:
    """Run the dataset stage and write curated records and split manifests.

    Applies the shared preprocessing transform (train-only curation drops records that
    fail validation), then produces a deterministic train/val/test split. Taxonomy
    label cleaning is ground-truth label preparation (Decision D7): the emitted label
    columns are cleaned here, but that step is not part of the shared inference transform.
    """
    sources, excluded_sources = resolve_fasta_sources(Path(raw))
    started = time.monotonic()
    config = _build_preprocessing_config(params)

    curated_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    header = ["ID", *TAXONOMY_RANKS, "sequence"]

    pass1 = _curate_pass1(sources, config, params, curated_dir)

    try:
        split = _compute_splits(pass1.units, params)
        _write_split_files(splits_dir, split, params)
        curated_table_path = _emit_curated_table(
            pass1.temp_path, curated_dir, header, split.rare_collapse, params
        )
    finally:
        pass1.temp_path.unlink(missing_ok=True)

    _write_config_artifacts(curated_dir, config, split.rare_collapse)

    elapsed = max(time.monotonic() - started, 1e-9)
    summary = _build_manifest(
        params, reference_db, sources, excluded_sources, pass1, split, config, elapsed
    )
    (splits_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _write_lineage_sidecars(
        curated_dir,
        splits_dir,
        raw,
        reference_db,
        sources,
        summary,
        curated_table_path,
        pass1,
        split,
        config,
        params,
    )
    return summary


_TABULAR_SUFFIXES = (".tsv", ".csv", ".parquet")


def _load_query_preprocessing_config(params: QueryDatasetParams) -> PreprocessingConfig:
    """Resolve the crop config for query mode.

    Parity by artifact: when ``preprocessing_config_ref`` is set the config is loaded from the
    reference-mode ``preprocessing_config.json`` so query cropping matches training. Otherwise
    the inline crop fields are used (``marker`` is metadata only; queries are not filtered).
    """
    if params.preprocessing_config_ref:
        data = json.loads(Path(params.preprocessing_config_ref).read_text(encoding="utf-8"))
        return PreprocessingConfig(**data)
    return PreprocessingConfig(
        marker=params.marker or "unknown",
        crop_mode=params.crop_mode,
        primer_set=params.primer_set,
        crop_start=params.crop_start,
        crop_end=params.crop_end,
        forward_primer=params.forward_primer,
        reverse_primer=params.reverse_primer,
        primer_max_mismatches=params.primer_max_mismatches,
        max_ambiguous_fraction=params.max_ambiguous_fraction,
    )


def _iter_query_records(raw: Path) -> Iterator[SequenceRecord]:
    """Read query records from a tabular (.tsv/.csv/.parquet) file or FASTA source(s)."""
    if raw.is_file() and raw.suffix.lower() in _TABULAR_SUFFIXES:
        yield from iter_tabular_sequence_records(raw)
        return
    sources, _excluded = resolve_fasta_sources(raw)
    yield from iter_fasta_records(sources)


def _resolve_tabular_input(path: Path) -> Path:
    """Return a tabular file at ``path``, or the single tabular file inside a folder.

    Azure ML binds ``uri_folder`` inputs, so a tabular ground-truth or query file arrives as
    the sole member of a mounted folder; a direct file path is also accepted for local runs.
    """
    if path.is_file():
        return path
    candidates = (
        sorted(p for p in path.iterdir() if p.suffix.lower() in _TABULAR_SUFFIXES)
        if path.is_dir()
        else []
    )
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"expected exactly one tabular (.tsv/.csv/.parquet) file at {path}, found "
        f"{len(candidates)}"
    )


def run_query_dataset(
    raw: Path,
    params: QueryDatasetParams,
    query_dir: Path,
) -> dict[str, object]:
    """Prepare unclassified query sequences: crop and validate only, keeping every record.

    Cropping matches the reference/training transform (parity by artifact) when
    ``params.preprocessing_config_ref`` is set; otherwise the inline crop fields are used.
    Records that fail validation are kept and flagged (``valid=False``) rather than dropped, so
    every query still reaches inference. Writes ``query_sequences.{tsv,parquet}`` (id, cropped
    sequence, sequence hash, valid flag, reason), the resolved ``preprocessing_config.json``,
    ``manifest.json``, and a ``lineage.json`` sidecar.
    """
    started = time.monotonic()
    config = _load_query_preprocessing_config(params)
    query_dir.mkdir(parents=True, exist_ok=True)

    record_stream = _iter_query_records(Path(raw))
    if params.max_records > 0:
        logger.warning(_MAX_RECORDS_WARNING, params.max_records)
        record_stream = islice(record_stream, params.max_records)

    suffix = "parquet" if params.output_format == "parquet" else "tsv"
    table_path = query_dir / f"query_sequences.{suffix}"
    header = ["id", "sequence", "sequence_hash", "valid", "invalid_reason"]

    input_records = 0
    valid_records = 0
    invalid_reasons: dict[str, int] = {}
    with CuratedTableWriter(header, table_path, params.output_format) as writer:
        for record in record_stream:
            input_records += 1
            reason = ""
            try:
                transformed = transform_record(record, config)
                sequence = transformed.sequence
                if transformed.length < params.min_length:
                    reason = "below_min_length"
            except PreprocessingError:
                # Keep-and-flag: a query that fails cropping/validation still reaches inference.
                sequence = record.sequence
                reason = "invalid_sequence"
            is_valid = reason == ""
            if is_valid:
                valid_records += 1
            else:
                invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
            sequence_hash = compute_sequence_hash(sequence)[:_SIDECAR_HASH_CHARS]
            writer.write_row([record.id, sequence, sequence_hash, str(is_valid).lower(), reason])

    (query_dir / "preprocessing_config.json").write_text(
        json.dumps(config.model_dump(), indent=2), encoding="utf-8"
    )

    elapsed = max(time.monotonic() - started, 1e-9)
    summary: dict[str, object] = {
        "mode": "query",
        "input_records": input_records,
        "valid_records": valid_records,
        "invalid_records": input_records - valid_records,
        "invalid_reasons": invalid_reasons,
        "marker": config.marker,
        "output_format": params.output_format,
        "preprocessing_config_ref": params.preprocessing_config_ref,
        "max_records": params.max_records,
        "elapsed_seconds": round(elapsed, 2),
        "records_per_second": round(input_records / elapsed) if input_records else 0,
        "peak_rss_mb": _peak_rss_mb(),
        "config_hash": config.config_hash(),
        "query_params_hash": params.params_hash(),
        "preprocessing_config": config.model_dump(),
    }
    (query_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_lineage(
        query_dir,
        stage="dataset:query",
        inputs={
            "raw": str(raw),
            "preprocessing_config_ref": params.preprocessing_config_ref,
        },
        outputs={
            "query_table": table_path.name,
            "input_records": input_records,
            "valid_records": valid_records,
        },
        config={
            "config_hash": config.config_hash(),
            "query_params_hash": params.params_hash(),
            "output_format": params.output_format,
        },
    )
    return summary


def _load_rare_collapse_artifact(ref: str | None) -> RareCollapse:
    """Load the reference-mode rare-collapse map (empty when no artifact is given)."""
    if not ref:
        return RareCollapse(frozenset(), frozenset())
    data = json.loads(Path(ref).read_text(encoding="utf-8"))
    return RareCollapse(
        frozenset(data.get("rare_genera", [])),
        frozenset(data.get("rare_species", [])),
    )


def _load_reference_keys(path: Path, match_by: str) -> set[str]:
    """Collect the reference dataset's match keys (parsed ids or sequence hashes)."""
    keys: set[str] = set()
    for row in iter_tabular_rows(path):
        low = normalize_tabular_row(row)
        if match_by == "sequence_hash":
            digest = (low.get("sequence_hash") or "").strip()
            if not digest:
                sequence = (low.get("sequence") or "").strip()
                digest = compute_sequence_hash(sequence)[:_SIDECAR_HASH_CHARS] if sequence else ""
            if digest:
                keys.add(digest)
        else:
            raw_id = (low.get("id") or "").strip()
            if raw_id:
                keys.add(parse_record_id(raw_id))
    return keys


def run_ground_truth_dataset(
    ground_truth: Path,
    params: GroundTruthParams,
    output_dir: Path,
) -> dict[str, object]:
    """Prepare evaluation labels and verify they map back to a reference sequence dataset.

    Cleans each row's per-rank labels with the configured taxonomy cleaner and the reference
    rare-collapse artifact (label parity with training), then checks that every ground-truth
    row maps to ``params.reference_dataset`` by id or sequence hash. Writes
    ``ground_truth_labels.{tsv,parquet}``, ``validation_report.json``, ``manifest.json``, and
    ``lineage.json``. The validation report also surfaces duplicate keys (same key on more
    than one row) and conflicting keys (same key with differing cleaned labels) for review;
    these are reported, not treated as errors. Raises when matched coverage (ground truth as a
    subset of the dataset) is below ``params.coverage_threshold`` (the artifacts are still
    written before raising).
    """
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaner = get_cleaner(params.taxonomy_cleaning)
    rare_collapse = _load_rare_collapse_artifact(params.rare_collapse_ref)
    reference_keys = _load_reference_keys(Path(params.reference_dataset), params.match_by)

    suffix = "parquet" if params.output_format == "parquet" else "tsv"
    table_path = output_dir / f"ground_truth_labels.{suffix}"
    header = ["id", *TAXONOMY_RANKS, "sequence_hash", "matched"]

    include_rank = params.include_rank
    include_values = {v.strip().lower() for v in (params.include_rank_values or ()) if v.strip()}
    dropped_by_filter = 0
    total = 0
    matched = 0
    unmatched_samples: list[str] = []
    # Reported (not gated): surface duplicate / conflicting ground-truth rows for review.
    # Keyed by the match key (id or sequence_hash); ground-truth files are small, so the
    # per-key bookkeeping stays cheap.
    key_counts: dict[str, int] = {}
    key_labels: dict[str, tuple[str, ...]] = {}
    conflicting_keys: set[str] = set()
    with CuratedTableWriter(header, table_path, params.output_format) as writer:
        for row in iter_tabular_rows(_resolve_tabular_input(Path(ground_truth))):
            low = normalize_tabular_row(row)
            ordered = [(low.get(rank) or "").strip() for rank in TAXONOMY_RANKS]
            cleaned = dict(zip(TAXONOMY_RANKS, cleaner.cascade(ordered)))
            # Inclusion filter on cascaded labels; a named rank under an unresolved ancestor
            # reads as ``unknown`` and is excluded (shared with reference mode).
            if not _passes_include_filter(cleaned, include_rank, include_values):
                dropped_by_filter += 1
                continue
            total += 1
            raw_id = (low.get("id") or "").strip()
            gt_id = parse_record_id(raw_id) if raw_id else raw_id
            sequence = (low.get("sequence") or "").strip()
            collapsed = rare_collapse.apply(cleaned)
            ranks_out = [collapsed.get(rank, "") for rank in TAXONOMY_RANKS]
            sequence_hash = (
                compute_sequence_hash(sequence)[:_SIDECAR_HASH_CHARS] if sequence else ""
            )
            key = sequence_hash if params.match_by == "sequence_hash" else gt_id
            is_matched = bool(key) and key in reference_keys
            if is_matched:
                matched += 1
            elif len(unmatched_samples) < 20:
                unmatched_samples.append(gt_id or sequence_hash)
            writer.write_row([gt_id, *ranks_out, sequence_hash, str(is_matched).lower()])
            if key:
                key_counts[key] = key_counts.get(key, 0) + 1
                label_tuple = tuple(ranks_out)
                if key_labels.setdefault(key, label_tuple) != label_tuple:
                    conflicting_keys.add(key)

    coverage = matched / total if total else 0.0
    passed = coverage >= params.coverage_threshold
    reference_size = len(reference_keys)
    duplicate_keys = {k: c for k, c in key_counts.items() if c > 1}
    report: dict[str, object] = {
        "mode": "ground_truth",
        "match_by": params.match_by,
        "include_rank": params.include_rank,
        "include_rank_values": list(params.include_rank_values or []),
        "dropped_by_filter": dropped_by_filter,
        "filter_caveat": (
            "Filtering only drops ground-truth rows whose label falls outside the selection; it "
            "does not re-run BLAST/LCA against a smaller reference database. Kept rows keep their "
            "original full-database labels."
            if params.include_rank
            else None
        ),
        "total_ground_truth_before_filter": total + dropped_by_filter,
        "total_ground_truth": total,
        "matched": matched,
        "unmatched": total - matched,
        "coverage": coverage,
        "coverage_threshold": params.coverage_threshold,
        "passed": passed,
        "reference_dataset": params.reference_dataset,
        "reference_size": reference_size,
        # Reported (not gated): approximate fraction of the dataset that carries a label.
        "dataset_labelled_fraction": (matched / reference_size) if reference_size else 0.0,
        "unmatched_samples": unmatched_samples,
        # Reported (not gated): duplicate keys (same key on >1 row) and conflicting keys
        # (same key, differing cleaned labels). Neither fails the job; they surface data
        # issues for review. Keys are ids or sequence hashes per ``match_by``.
        "n_duplicate_keys": len(duplicate_keys),
        "duplicate_rows": sum(count - 1 for count in duplicate_keys.values()),
        "duplicate_key_samples": sorted(duplicate_keys)[:20],
        "n_conflicting_keys": len(conflicting_keys),
        "conflicting_key_samples": sorted(conflicting_keys)[:20],
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    elapsed = max(time.monotonic() - started, 1e-9)
    summary: dict[str, object] = {
        **report,
        "output_format": params.output_format,
        "rare_collapse_ref": params.rare_collapse_ref,
        "taxonomy_cleaning": params.taxonomy_cleaning,
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "ground_truth_params_hash": params.params_hash(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_lineage(
        output_dir,
        stage="dataset:ground_truth",
        inputs={
            "ground_truth": str(ground_truth),
            "reference_dataset": params.reference_dataset,
            "rare_collapse_ref": params.rare_collapse_ref,
        },
        outputs={
            "ground_truth_table": table_path.name,
            "total_ground_truth": total,
            "matched": matched,
            "coverage": coverage,
        },
        config={
            "match_by": params.match_by,
            "coverage_threshold": params.coverage_threshold,
            "taxonomy_cleaning": params.taxonomy_cleaning,
            "ground_truth_params_hash": params.params_hash(),
        },
    )

    if not passed:
        raise ValueError(
            f"ground-truth coverage {coverage:.4f} is below the required "
            f"{params.coverage_threshold:.4f}: {total - matched} of {total} rows do not map "
            f"back to {params.reference_dataset} by {params.match_by}"
        )
    return summary
