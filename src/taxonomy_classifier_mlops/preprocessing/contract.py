"""Typed contract for the shared preprocessing transform.

The same transform is applied during training and batch inference to avoid
train/serve skew. Preprocessing parameters live in :class:`PreprocessingConfig`,
whose hash is recorded in dataset and model lineage (see ADR 003 and ADR 004).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .primer_sets import get_primer_set

DEFAULT_ALLOWED_BASES = "ACGT"
_IUPAC_BASES = set("ACGTRYSWKMBDHVN")


class PreprocessingConfig(BaseModel):
    """Parameters that define the shared preprocessing transform.

    Instances are frozen so a config maps to a stable :meth:`config_hash`.
    """

    model_config = ConfigDict(frozen=True)

    marker: str = Field(description="Target marker, for example 'co1'.")
    crop_mode: Literal["fixed", "primer"] = Field(
        default="fixed",
        description="Cropping strategy: 'fixed' index slice or 'primer'-anchored trim.",
    )
    primer_set: str | None = Field(
        default=None,
        description="Named primer catalog entry (see preprocessing.primer_sets); "
        "fills forward/reverse primers when they are unset.",
    )
    crop_start: int | None = Field(default=None, ge=0, description="Inclusive crop start index.")
    crop_end: int | None = Field(default=None, ge=0, description="Exclusive crop end index.")
    forward_primer: str | None = Field(
        default=None,
        description="5' forward primer (IUPAC); trimmed off, keeps downstream. crop_mode='primer'.",
    )
    reverse_primer: str | None = Field(
        default=None,
        description="Reverse primer 5'->3' (IUPAC); its reverse complement marks the crop end.",
    )
    primer_max_mismatches: int = Field(
        default=0, ge=0, description="Max IUPAC-aware mismatches allowed when matching a primer."
    )
    max_ambiguous_fraction: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of non-standard bases allowed.",
    )
    uppercase: bool = Field(default=True, description="Uppercase sequences before processing.")
    allowed_bases: str = Field(
        default=DEFAULT_ALLOWED_BASES, description="Canonical base alphabet."
    )
    taxonomy_cleaning: str = Field(
        default="default_v1",
        description="Named taxonomy-cleaning strategy (see preprocessing.taxonomy registry).",
    )
    tokenizer_id: str | None = Field(
        default=None,
        description="Tokenizer identifier; set once FEAT-1.4 selects the architecture.",
    )
    tokenizer_version: str | None = Field(default=None, description="Tokenizer version tag.")

    @model_validator(mode="before")
    @classmethod
    def _resolve_primer_set(cls, data: Any) -> Any:
        """Fill forward/reverse primers from a named catalog set when they are unset."""
        if isinstance(data, dict) and data.get("primer_set"):
            selected = get_primer_set(str(data["primer_set"]))
            data = dict(data)
            if not data.get("forward_primer"):
                data["forward_primer"] = selected.forward
            if not data.get("reverse_primer"):
                data["reverse_primer"] = selected.reverse
        return data

    @field_validator("forward_primer", "reverse_primer")
    @classmethod
    def _validate_primer(cls, value: str | None) -> str | None:
        """Normalize primers to upper case and reject non-IUPAC bases."""
        if value is None:
            return None
        upper = value.strip().upper()
        if not upper:
            return None
        invalid = set(upper) - _IUPAC_BASES
        if invalid:
            raise ValueError(f"primer has non-IUPAC bases: {sorted(invalid)}")
        return upper

    def config_hash(self) -> str:
        """Return a deterministic sha256 over the canonicalized config."""
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SequenceRecord(BaseModel):
    """Raw input record for the transform."""

    id: str
    sequence: str
    header: str | None = Field(
        default=None, description="Full FASTA header (after '>'); used for marker filtering."
    )


class TransformedRecord(BaseModel):
    """Output of the shared transform."""

    id: str
    sequence: str
    length: int
    tokens: list[int] | None = None


class FittedArtifacts(BaseModel):
    """Train-only fitted state persisted with the model and reused at inference."""

    label_to_index: dict[str, int] = Field(default_factory=dict)
    tokenizer_id: str | None = None
    tokenizer_version: str | None = None
