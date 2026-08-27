"""Heavy (torch) batch scorer for the inference stage.

Imported lazily by :func:`taxonomy_classifier_mlops.inference.pipeline.run_inference`
so the pipeline module stays importable without torch/transformers (CI-light).

Reuses the model, tokenizer, dataset, and collate from the training stage so the
train/serve transform stays identical (Decision D4) with no duplication.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ..pipelines.contracts import PredictionRecord
from ..training._omni_model import (
    MultiHeadTaxonomyModel,
    TaxonomyDataset,
    _collate,
    _pinned_revision,
)

logger = logging.getLogger(__name__)


def _build_prediction_record(
    *,
    record_id: str,
    predicted_taxonomy: dict[str, str],
    ground_truth_taxonomy: dict[str, str],
    confidence_per_level: dict[str, float],
    source: str,
) -> PredictionRecord:
    """Build a prediction record compatible with current contract variants.

    Some branches model inference lines as ``PredictionRecord`` with
    ``predicted_taxonomy`` / ``ground_truth_taxonomy`` fields, while others still
    expose ``TaxonomyRecord``-compatible fields. This adapter keeps the scorer
    typed and avoids a file-wide mypy suppression.
    """
    fields = PredictionRecord.model_fields
    if "predicted_taxonomy" in fields:
        payload: dict[str, object] = {
            "id": record_id,
            "predicted_taxonomy": predicted_taxonomy,
            "ground_truth_taxonomy": ground_truth_taxonomy,
            "confidence_per_level": confidence_per_level,
        }
        if "source" in fields:
            payload["source"] = source
        return cast(
            PredictionRecord,
            PredictionRecord.model_validate(payload),
        )

    return cast(
        PredictionRecord,
        PredictionRecord.model_validate(
            {
                "id": record_id,
                "taxonomy": predicted_taxonomy,
                "confidence_per_level": confidence_per_level,
                "source": source,
            }
        ),
    )


@torch.no_grad()
def score_rows(
    *,
    model_dir: Path,
    model_source: str,
    rows: list[dict[str, str]],
    label_encoders: dict[str, dict[str, int]],
    ranks: tuple[str, ...],
    max_seq_length: int = 512,
    batch_size: int = 64,
) -> list[PredictionRecord]:
    """Score curated rows and return one :class:`PredictionRecord` per input row.

    Rebuilds the trained model from ``model_dir/model.pt``, tokenizes with the same
    :class:`TaxonomyDataset` used in training, and takes the per-rank softmax argmax
    as the predicted label with its probability as the confidence.
    """
    # weights_only=True restricts unpickling to tensors/primitives, closing the pickle-RCE
    # vector even if the artifact were tampered with in storage or the model registry.
    checkpoint = torch.load(
        Path(model_dir) / "model.pt", map_location="cpu", weights_only=True
    )  # nosec B614 - weights_only restricts to safe types; artifact produced by training
    encoder_name = checkpoint["encoder_name"]
    num_classes = checkpoint["num_classes_per_level"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the encoder at the exact Hub revision resolved during training (persisted in the
    # checkpoint), so a model trained under ``allow_unpinned_remote_code=True`` (revision
    # ``None``) loads the same encoder it was trained on. Artifacts predating this field fall
    # back to the pinned revision for the encoder name.
    revision = (
        checkpoint["encoder_revision"]
        if "encoder_revision" in checkpoint
        else _pinned_revision(encoder_name)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        encoder_name, revision=revision, trust_remote_code=True
    )
    model = MultiHeadTaxonomyModel(
        encoder_name=encoder_name,
        num_classes_per_level=num_classes,
        ranks=ranks,
        revision=revision,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Inverse of each label encoder: {rank: {index: label}}.
    inverse: dict[str, dict[int, str]] = {
        rank: {index: label for label, index in encoder.items()}
        for rank, encoder in label_encoders.items()
    }

    dataset = TaxonomyDataset(
        rows,
        tokenizer,
        label_encoders,
        max_seq_length,
        ranks=ranks,
        include_labels=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    records: list[PredictionRecord] = []
    row_index = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids, attention_mask)
        probs = {
            rank: torch.softmax(rank_logits, dim=-1).cpu() for rank, rank_logits in logits.items()
        }
        for i in range(input_ids.shape[0]):
            row = rows[row_index]
            row_index += 1
            predicted: dict[str, str] = {}
            confidence: dict[str, float] = {}
            for rank in ranks:
                if rank not in probs:
                    continue
                rank_probs = probs[rank][i]
                top = int(torch.argmax(rank_probs))
                predicted[rank] = inverse.get(rank, {}).get(top, "unknown")
                confidence[rank] = float(rank_probs[top])
            ground_truth = {rank: row.get(rank, "") for rank in ranks}
            records.append(
                _build_prediction_record(
                    record_id=row.get("parsed_id") or row.get("id", str(row_index)),
                    predicted_taxonomy=predicted,
                    ground_truth_taxonomy=ground_truth,
                    confidence_per_level=confidence,
                    source=model_source,
                )
            )

    logger.info("Scored %d records across ranks %s", len(records), ",".join(ranks))
    return records
