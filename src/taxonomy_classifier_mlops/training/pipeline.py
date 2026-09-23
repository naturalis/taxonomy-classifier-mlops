"""Training pipeline stage: OmniDNA multi-head taxonomy fine-tuning (E0).

Ported from the OmniDNA fine-tuning spike
([spikes/omni_finetuning/omni20](../../../../spikes/omni_finetuning/omni20)).

The data-shaping helpers (label encoders, availability weights, resolution level)
are pure stdlib functions so they are unit-testable without heavy dependencies.
The torch model and training loop live in :mod:`._omni_model` and are imported
lazily inside :func:`run_training` so that importing this module stays lightweight
for CI.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from ..pipelines.contracts import E0_TAXONOMIC_LEVELS, TrainingParams
from ..pipelines.lineage import write_lineage
from ..preprocessing.contract import PreprocessingConfig
from ..preprocessing.ids import parse_record_id
from ..preprocessing.taxonomy import DEFAULT_CLEANING, TaxonomyCleaner, get_cleaner

logger = logging.getLogger(__name__)

# Single source of truth for the ranks the E0 model predicts; see
# ``contracts.E0_TAXONOMIC_LEVELS``. Species is out of scope for E0 (E1/E2 work).
RANK_ORDER: tuple[str, ...] = E0_TAXONOMIC_LEVELS
IGNORE_INDEX = -100


def _load_sample_ids(sample_ids_path: Path) -> set[str]:
    """Read a split id file and return the parsed identifiers as a set."""
    wanted: set[str] = set()
    for line in Path(sample_ids_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            wanted.add(parse_record_id(stripped))
    return wanted


def _read_table_rows(data_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Return ``(fieldnames, rows)`` from a taxonomy table (``.tsv`` or ``.parquet``).

    Rows are materialised as string-valued dicts. Parquet uses a lazily imported
    ``pyarrow`` so the training module stays importable without the extra when the
    curated table is TSV.
    """
    path = Path(data_path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq  # lazy: heavy optional dependency

        table = pq.read_table(path)
        fieldnames = list(table.column_names)
        rows = [
            {key: ("" if value is None else str(value)) for key, value in row.items()}
            for row in table.to_pylist()
        ]
        return fieldnames, rows
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(raw) for raw in reader]
    return fieldnames, rows


def read_taxonomy_rows(
    data_path: Path,
    sample_ids_path: Path | None = None,
    cleaner: TaxonomyCleaner | None = None,
    ranks: tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    """Read a taxonomy table into normalized rows, optionally filtered by split ids.

    Accepts a ``.tsv`` or ``.parquet`` curated table. Each row carries ``id``,
    ``parsed_id``, ``sequence``, and one entry per taxonomy rank in ``ranks``
    (defaulting to :data:`RANK_ORDER`). Column names are matched case-insensitively,
    and placeholder/uncertain labels are normalized by the selected ``cleaner``
    (defaulting to
    :data:`taxonomy_classifier_mlops.preprocessing.taxonomy.DEFAULT_CLEANING`) and
    cascaded to finer ranks.
    """
    cleaner = cleaner or get_cleaner(DEFAULT_CLEANING)
    ranks = ranks or RANK_ORDER
    fieldnames, raw_rows = _read_table_rows(Path(data_path))
    rank_cols: dict[str, str] = {}
    id_col: str | None = None
    seq_col: str | None = None
    for name in fieldnames:
        low = name.strip().lower()
        if low in ranks:
            rank_cols.setdefault(low, name)
        elif low == "id" and id_col is None:
            id_col = name
        elif low == "sequence" and seq_col is None:
            seq_col = name
    if id_col is None:
        id_col = fieldnames[0] if fieldnames else "ID"

    rows: list[dict[str, str]] = []
    malformed_count = 0

    for raw in raw_rows:
        record: dict[str, str] = {
            "id": str(raw.get(id_col, "")),
            "sequence": str(raw.get(seq_col, "")) if seq_col else "",
        }

        if not record["id"].strip() or not record["sequence"].strip():
            malformed_count += 1
            continue

        record["parsed_id"] = parse_record_id(record["id"])
        ordered = [
            (raw.get(rank_cols[rank]) or "").strip() if rank in rank_cols else "" for rank in ranks
        ]
        for rank, value in zip(ranks, cleaner.cascade(ordered)):
            record[rank] = value
        rows.append(record)

    if malformed_count > 0:
        logger.warning("Dropped %d malformed rows (missing ID or sequence).", malformed_count)

    if sample_ids_path is not None:
        wanted = _load_sample_ids(sample_ids_path)
        rows = [row for row in rows if row["parsed_id"] in wanted]
    return rows


def resolution_level(
    row: dict[str, str],
    cleaner: TaxonomyCleaner | None = None,
    ranks: tuple[str, ...] | None = None,
) -> str:
    """Return the deepest rank with a valid (non-unknown) label for the row."""
    cleaner = cleaner or get_cleaner(DEFAULT_CLEANING)
    ranks = ranks or RANK_ORDER
    for rank in reversed(ranks):
        if not cleaner.is_unknown(row.get(rank, "")):
            return rank
    return ranks[0]


def build_label_encoders(
    rows: list[dict[str, str]],
    cleaner: TaxonomyCleaner | None = None,
    ranks: tuple[str, ...] | None = None,
) -> dict[str, dict[str, int]]:
    """Build a ``{rank: {label: index}}`` encoder from training rows."""
    cleaner = cleaner or get_cleaner(DEFAULT_CLEANING)
    ranks = ranks or RANK_ORDER
    encoders: dict[str, dict[str, int]] = {}
    for rank in ranks:
        labels = {row[rank].strip() for row in rows if not cleaner.is_unknown(row.get(rank, ""))}
        if labels:
            encoders[rank] = {label: idx for idx, label in enumerate(sorted(labels))}
            logger.info("Encoder for %s: %d classes", rank, len(encoders[rank]))
    return encoders


def availability_weights(
    rows: list[dict[str, str]],
    cleaner: TaxonomyCleaner | None = None,
    ranks: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Compute per-rank label availability (fraction of rows with a valid label)."""
    cleaner = cleaner or get_cleaner(DEFAULT_CLEANING)
    ranks = ranks or RANK_ORDER
    total = len(rows)
    weights: dict[str, float] = {}
    for rank in ranks:
        valid = sum(1 for row in rows if not cleaner.is_unknown(row.get(rank, "")))
        weights[rank] = valid / total if total else 0.0
        logger.info("Availability weight for %s: %.2f%%", rank, 100 * weights[rank])
    return weights


def resolve_cleaner(preprocessing: dict[str, object] | None) -> TaxonomyCleaner:
    """Resolve the taxonomy cleaner named in a loaded preprocessing config.

    Falls back to :data:`DEFAULT_CLEANING` when no config (or no name) is present.
    """
    name = DEFAULT_CLEANING
    if preprocessing is not None:
        config = preprocessing.get("config")
        if isinstance(config, dict):
            name = str(config.get("taxonomy_cleaning", DEFAULT_CLEANING))
    return get_cleaner(name)


def load_preprocessing_config(path: Path | None) -> dict[str, object] | None:
    """Load and validate the dataset stage's preprocessing config for the model artifact.

    Returns a ``{"config": ..., "config_hash": ...}`` dict, or ``None`` if no config was
    provided. Persisting this with the model lets batch inference re-apply the identical
    transform (crop, clean, tokenize) that produced the training data — train/serve parity.
    """
    if path is None:
        logger.warning(
            "No preprocessing_config provided; inference parity cannot be guaranteed. "
            "Pass the dataset stage's preprocessing_config.json."
        )
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    config = PreprocessingConfig(**raw)
    return {"config": config.model_dump(), "config_hash": config.config_hash()}


def run_training(
    *,
    data: Path,
    train_ids: Path,
    val_ids: Path,
    params: TrainingParams,
    output_dir: Path,
    preprocessing_config: Path | None = None,
) -> None:
    """Fine-tune the OmniDNA multi-head taxonomy model and write artifacts.

    Reads the taxonomy TSV (``data``) filtered by ``train_ids``/``val_ids``, derives
    label encoders and availability weights from the training split, then runs the
    torch training loop. Writes ``label_encoders.json``, ``preprocessing_config.json``,
    ``training_history.json``, and ``best_model/`` under ``output_dir``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessing = load_preprocessing_config(preprocessing_config)
    cleaner = resolve_cleaner(preprocessing)
    ranks = tuple(params.taxonomic_levels)

    train_rows = read_taxonomy_rows(data, train_ids, cleaner=cleaner, ranks=ranks)
    if not train_rows:
        raise ValueError(f"No training rows matched the ids in {train_ids}")
    if len(train_rows) < params.batch_size:
        raise ValueError(
            "Training split has fewer rows than batch_size; "
            f"got train_rows={len(train_rows)} and batch_size={params.batch_size}. "
            "Increase training data or lower batch_size."
        )

    val_rows = read_taxonomy_rows(data, val_ids, cleaner=cleaner, ranks=ranks)
    if not val_rows:
        raise ValueError(f"No validation rows matched the ids in {val_ids}")

    logger.info(
        "Training run: model=%s ranks=%s epochs=%d batch_size=%d train_rows=%d output_dir=%s",
        params.model_name,
        ",".join(ranks),
        params.epochs,
        params.batch_size,
        len(train_rows),
        output_dir,
    )

    label_encoders = build_label_encoders(train_rows, cleaner=cleaner, ranks=ranks)
    finest_rank = ranks[-1]
    if finest_rank not in label_encoders:
        raise ValueError(
            "Finest configured rank has no valid training labels after cleaning; "
            f"rank={finest_rank!r}. Adjust taxonomic_levels or training data."
        )
    # Fail fast when the validation split yields no finest-rank labels: otherwise training
    # runs a full epoch before _evaluate omits 'f1_{finest_rank}' and the selection step
    # raises deep in the loop.
    if finest_rank not in build_label_encoders(val_rows, cleaner=cleaner, ranks=ranks):
        raise ValueError(
            "Validation split has no valid labels at the finest configured rank after "
            f"cleaning; rank={finest_rank!r}. The model-selection metric 'f1_{finest_rank}' "
            f"cannot be computed. Provide validation rows with a known {finest_rank} label "
            "or adjust taxonomic_levels."
        )
    rank_weights = availability_weights(train_rows, cleaner=cleaner, ranks=ranks)
    (output_dir / "label_encoders.json").write_text(
        json.dumps(label_encoders, indent=2), encoding="utf-8"
    )

    if preprocessing is not None:
        (output_dir / "preprocessing_config.json").write_text(
            json.dumps(preprocessing["config"], indent=2), encoding="utf-8"
        )

    # Lazy import keeps torch/transformers out of the module import path (CI-light).
    from ._omni_model import train_model

    train_model(
        data=data,
        train_ids=train_ids,
        val_ids=val_ids,
        train_rows=train_rows,
        val_rows=val_rows,
        params=params,
        output_dir=output_dir,
        label_encoders=label_encoders,
        rank_weights=rank_weights,
        preprocessing=preprocessing,
    )

    # Provenance sidecar: stamp the model artifact with its base model, the exact
    # preprocessing hash, and the Azure ML run context so inference (and anyone inspecting
    # the registered model) can trace it back to the dataset via the shared pipeline run.
    write_lineage(
        output_dir,
        stage="training",
        inputs={
            "data": str(data),
            "train_ids": str(train_ids),
            "val_ids": str(val_ids),
            "preprocessing_config": (str(preprocessing_config) if preprocessing_config else None),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
        },
        outputs={"model_dir": "best_model", "ranks": list(ranks)},
        config={
            "base_model": params.model_name,
            "preprocessing_config_hash": (
                preprocessing.get("config_hash") if preprocessing else None
            ),
            "epochs": params.epochs,
            "max_seq_length": params.max_seq_length,
            "taxonomic_levels": list(ranks),
        },
    )
