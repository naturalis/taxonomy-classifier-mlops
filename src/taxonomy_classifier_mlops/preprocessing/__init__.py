"""Shared preprocessing contract for the H3 training and inference pipelines."""

from .contract import (
    FittedArtifacts,
    PreprocessingConfig,
    SequenceRecord,
    TransformedRecord,
)
from .header_taxonomy import TAXONOMY_RANKS, parse_header_taxonomy
from .ids import parse_record_id
from .marker import header_marker, matches_marker, normalize_marker
from .primer_sets import PrimerSet, available_primer_sets, get_primer_set
from .transform import (
    PreprocessingError,
    fit,
    transform_batch,
    transform_record,
    validate_sequence,
)

__all__ = [
    "FittedArtifacts",
    "PreprocessingConfig",
    "PreprocessingError",
    "PrimerSet",
    "SequenceRecord",
    "TAXONOMY_RANKS",
    "TransformedRecord",
    "available_primer_sets",
    "fit",
    "get_primer_set",
    "header_marker",
    "matches_marker",
    "normalize_marker",
    "parse_header_taxonomy",
    "parse_record_id",
    "transform_batch",
    "transform_record",
    "validate_sequence",
]
