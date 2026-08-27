"""Shared, deterministic preprocessing transform for training and inference.

The ``transform_*`` functions are applied identically in both pipelines to avoid
train/serve skew. :func:`fit` is train-only and produces
:class:`~taxonomy_classifier_mlops.preprocessing.contract.FittedArtifacts` that
are persisted with the model and reloaded at inference time.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .contract import (
    FittedArtifacts,
    PreprocessingConfig,
    SequenceRecord,
    TransformedRecord,
)
from .primer import find_primer, reverse_complement


class PreprocessingError(ValueError):
    """Raised when a record cannot satisfy the preprocessing contract."""


def _normalize(sequence: str, config: PreprocessingConfig) -> str:
    seq = sequence.strip()
    if config.uppercase:
        seq = seq.upper()
    return seq


def _crop_fixed(sequence: str, config: PreprocessingConfig) -> str:
    start = config.crop_start or 0
    end = config.crop_end if config.crop_end is not None else len(sequence)
    if start > end:
        raise PreprocessingError(f"crop_start {start} exceeds crop_end {end}")
    return sequence[start:end]


def _crop_primer(sequence: str, config: PreprocessingConfig) -> str:
    """Trim to the region between the forward primer and the reverse primer's RC.

    A record whose required primer is absent cannot be placed on the locus, so it raises
    :class:`PreprocessingError` (dropped by the dataset stage).
    """
    start = 0
    end = len(sequence)
    mismatches = config.primer_max_mismatches
    if config.forward_primer:
        hit = find_primer(sequence, config.forward_primer, mismatches)
        if hit is None:
            raise PreprocessingError("forward primer not found")
        start = hit + len(config.forward_primer)
    if config.reverse_primer:
        target = reverse_complement(config.reverse_primer)
        hit = find_primer(sequence, target, mismatches, start=start)
        if hit is None:
            raise PreprocessingError("reverse primer not found")
        end = hit
    if start > end:
        raise PreprocessingError("primer crop produced an empty span")
    return sequence[start:end]


def _crop(sequence: str, config: PreprocessingConfig) -> str:
    if config.crop_mode == "primer":
        return _crop_primer(sequence, config)
    return _crop_fixed(sequence, config)


def _ambiguous_fraction(sequence: str, config: PreprocessingConfig) -> float:
    if not sequence:
        return 1.0
    allowed = set(config.allowed_bases)
    ambiguous = sum(1 for base in sequence if base not in allowed)
    return ambiguous / len(sequence)


def validate_sequence(sequence: str, config: PreprocessingConfig) -> None:
    """Validate a normalized, cropped sequence against the contract."""
    if not sequence:
        raise PreprocessingError("empty sequence after preprocessing")
    fraction = _ambiguous_fraction(sequence, config)
    if fraction > config.max_ambiguous_fraction:
        raise PreprocessingError(
            f"ambiguous base fraction {fraction:.3f} exceeds "
            f"{config.max_ambiguous_fraction:.3f}"
        )


def _tokenize(sequence: str, config: PreprocessingConfig) -> list[int] | None:
    # Tokenization is model-specific and finalized once FEAT-1.4 selects the CO1
    # architecture. Until then the transform returns cleaned sequences with
    # tokens unset; downstream components must not assume a tokenizer.
    if config.tokenizer_id is None:
        return None
    raise NotImplementedError(
        f"tokenizer '{config.tokenizer_id}' not implemented; pending FEAT-1.4"
    )


def transform_record(record: SequenceRecord, config: PreprocessingConfig) -> TransformedRecord:
    """Apply the shared transform to a single record (deterministic)."""
    sequence = _normalize(record.sequence, config)
    sequence = _crop(sequence, config)
    validate_sequence(sequence, config)
    tokens = _tokenize(sequence, config)
    return TransformedRecord(id=record.id, sequence=sequence, length=len(sequence), tokens=tokens)


def transform_batch(
    records: Iterable[SequenceRecord], config: PreprocessingConfig
) -> list[TransformedRecord]:
    """Apply the shared transform to a batch of records."""
    return [transform_record(record, config) for record in records]


def fit(
    records: Sequence[SequenceRecord],
    labels: Sequence[str],
    config: PreprocessingConfig,
) -> FittedArtifacts:
    """Train-only: fit artifacts (for example a label vocabulary) reused at inference.

    Must not be called in the inference path; inference reloads the persisted
    :class:`FittedArtifacts` produced here.
    """
    if len(records) != len(labels):
        raise PreprocessingError("records and labels must have equal length")
    label_to_index = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    return FittedArtifacts(
        label_to_index=label_to_index,
        tokenizer_id=config.tokenizer_id,
        tokenizer_version=config.tokenizer_version,
    )
