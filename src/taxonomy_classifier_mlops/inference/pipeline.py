"""Batch inference pipeline stage.

Scores sequences with a trained OmniDNA multi-head taxonomy model and writes one
:class:`~taxonomy_classifier_mlops.pipelines.contracts.PredictionRecord` per line
(``predictions.jsonl``) — the contract consumed by the evaluation stage.

Train/serve parity (Decision D4) is preserved without code duplication: the input
rows are read with the *same* :func:`read_taxonomy_rows` the training stage uses,
and the heavy scorer in :mod:`._omni_infer` reuses the training model, tokenizer,
and dataset. Torch/transformers are imported lazily so this module stays importable
in CI-light.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..pipelines.contracts import SUPPORTED_TAXONOMIC_LEVELS, InferenceParams, PredictionRecord
from ..pipelines.lineage import read_upstream, write_lineage
from ..training.pipeline import read_taxonomy_rows, resolve_cleaner

logger = logging.getLogger(__name__)

_PREDICTIONS_FILENAME = "predictions.jsonl"


def _resolve_model_dir(model: Path) -> Path:
    """Return the directory that holds ``model.pt`` for the selected model artifact.

    Accepts either the artifact folder itself or a parent that contains a
    ``best_model/`` subfolder (the training stage writes ``best_model/model.pt``).
    Also supports the split layout where ``model.pt`` lives under ``best_model/``
    and ``label_encoders.json`` remains at the artifact root.
    """
    model = Path(model)
    # The directory that holds ``model.pt`` is the model dir. ``label_encoders.json`` may sit
    # beside it or one level up (split layout) -- for example when ``best_model/`` is passed
    # directly with the encoders left at the artifact root. Accept either location so callers
    # can pass the artifact root or the ``best_model/`` folder itself.
    for candidate in (model, model / "best_model"):
        if not (candidate / "model.pt").exists():
            continue
        if (candidate / "label_encoders.json").exists() or (
            candidate.parent / "label_encoders.json"
        ).exists():
            return candidate

    raise FileNotFoundError(
        "No model artifact directory found with 'model.pt' plus a co-located or parent "
        f"'label_encoders.json' under {model} or {model / 'best_model'} "
        "(supports the split layout <root>/best_model/model.pt + <root>/label_encoders.json)."
    )


def _resolve_label_encoders_path(model_dir: Path) -> Path:
    """Return label encoder path for colocated or split model artifacts."""
    local = model_dir / "label_encoders.json"
    if local.exists():
        return local
    parent = model_dir.parent / "label_encoders.json"
    if parent.exists():
        return parent
    raise FileNotFoundError(f"No label_encoders.json found under {model_dir} or {model_dir.parent}")


def _ranks_from_encoders(label_encoders: dict[str, dict[str, int]]) -> tuple[str, ...]:
    """Order the model's ranks coarse-to-fine, mirroring the trained head order."""
    ranks = tuple(rank for rank in SUPPORTED_TAXONOMIC_LEVELS if rank in label_encoders)
    if not ranks:
        raise ValueError("label_encoders contains no supported taxonomic ranks")
    return ranks


def _load_model_preprocessing(model_dir: Path) -> dict[str, object] | None:
    """Load the persisted preprocessing config (if any), shaped for ``resolve_cleaner``."""
    config_path = model_dir / "preprocessing_config.json"
    if not config_path.exists():
        # Mirror label-encoder fallback for split artifacts rooted at parent.
        if model_dir.name == "best_model":
            config_path = model_dir.parent / "preprocessing_config.json"
        if not config_path.exists():
            return None
    return {"config": json.loads(config_path.read_text(encoding="utf-8"))}


def _write_predictions(records: list[PredictionRecord], predictions_dir: Path) -> Path:
    """Write prediction records as JSONL and return the output path."""
    predictions_dir = Path(predictions_dir)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    out_path = predictions_dir / _PREDICTIONS_FILENAME
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
    return out_path


def run_inference(
    *,
    model: Path,
    data: Path,
    params: InferenceParams,
    predictions_dir: Path,
) -> None:
    """Score sequences with a trained model and write ``predictions.jsonl``.

    ``data`` is a curated, labelled taxonomy TSV (the dataset stage output, already
    cropped by the shared transform). Each emitted record carries the predicted
    per-rank taxonomy, per-rank confidence, and the model ``source``; the current
    record schema (``TaxonomyRecord``) does not embed the input's ground-truth labels,
    so the evaluation stage joins predictions to a separate truth stream by ``id``.
    When the record contract exposes explicit
    ``predicted_taxonomy``/``ground_truth_taxonomy`` fields, the scorer also emits the
    ground truth (see ``_build_prediction_record``).
    """
    model_dir = _resolve_model_dir(Path(model))
    label_encoders_path = _resolve_label_encoders_path(model_dir)
    label_encoders: dict[str, dict[str, int]] = json.loads(
        label_encoders_path.read_text(encoding="utf-8")
    )
    ranks = _ranks_from_encoders(label_encoders)
    preprocessing = _load_model_preprocessing(model_dir)
    cleaner = resolve_cleaner(preprocessing)

    rows = read_taxonomy_rows(Path(data), cleaner=cleaner, ranks=ranks)
    if not rows:
        raise ValueError(f"No sequences to score in {data}")

    logger.info(
        "Scoring %d sequences with model %s (ranks=%s)",
        len(rows),
        params.model_ref,
        ",".join(ranks),
    )

    # Lazy import keeps torch/transformers off this module's import path (CI-light).
    from ._omni_infer import score_rows

    records = score_rows(
        model_dir=model_dir,
        model_source=params.model_ref,
        rows=rows,
        label_encoders=label_encoders,
        ranks=ranks,
        max_seq_length=params.max_seq_length,
        batch_size=params.batch_size,
    )
    out_path = _write_predictions(records, Path(predictions_dir))
    logger.info("Wrote %d predictions to %s", len(records), out_path)

    # Provenance sidecar: make the registered predictions asset self-describing. It chains
    # the model's lineage (base model + preprocessing hash + producing run), which carries
    # the shared pipeline run id tying the predictions back to the dataset and the model.
    write_lineage(
        Path(predictions_dir),
        stage="inference",
        inputs={"model": str(model), "data": str(data)},
        outputs={
            "predictions_file": out_path.name,
            "prediction_count": len(records),
            "ranks": list(ranks),
        },
        config={"model_ref": params.model_ref, "max_seq_length": params.max_seq_length},
        upstream={"model": read_upstream(Path(model))},
    )
