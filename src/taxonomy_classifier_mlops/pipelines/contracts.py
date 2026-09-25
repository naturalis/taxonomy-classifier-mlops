"""Canonical pipeline component contracts (US-1.1.1).

Typed input/output ports and parameters for the four H3 pipeline components,
derived from the omni_finetuning and dnabert classification spikes. Parameters
use Pydantic v2 (ADR 004); dataset inputs reference Azure ML data assets
(ADR 003); outputs route to the artifact layout and lineage (ADR 005).

This module defines *contracts* (signatures) only. The executable logic is
ported into the ``datasets``, ``models``, ``training``, ``inference``, and
``evaluation`` packages in Phase 2 of the productionisation plan.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Pipeline = Literal["dataset", "training", "inference", "evaluation"]

# The full taxonomy the model can build classification heads for, ordered coarse to
# fine. ``TrainingParams.taxonomic_levels`` may be configured to any ordered subset of
# these ranks. The E0 default is the 5-rank subset below; ``training.pipeline.RANK_ORDER``
# mirrors that default so helpers called without an explicit rank list stay consistent.
SUPPORTED_TAXONOMIC_LEVELS: tuple[str, ...] = (
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
)
E0_TAXONOMIC_LEVELS: tuple[str, ...] = ("phylum", "class", "order", "family", "genus")


class PortType(str, Enum):
    """Azure ML SDK v2 data input/output types used by the components."""

    URI_FILE = "uri_file"
    URI_FOLDER = "uri_folder"
    MLTABLE = "mltable"


class Port(BaseModel):
    """A typed input or output port on a component."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: PortType
    description: str = ""
    optional: bool = False


def _validate_include_filter(
    include_rank: str | None, include_rank_values: tuple[str, ...] | None
) -> None:
    """Shared check: include_rank and include_rank_values are set together and valid."""
    if (include_rank is None) != (include_rank_values is None):
        raise ValueError(
            "include_rank and include_rank_values must be set together or both left unset"
        )
    if include_rank is not None:
        if include_rank not in SUPPORTED_TAXONOMIC_LEVELS:
            raise ValueError(
                f"include_rank {include_rank!r} is not a supported rank; "
                f"choose from {SUPPORTED_TAXONOMIC_LEVELS}"
            )
        if not include_rank_values:
            raise ValueError("include_rank_values must be non-empty when include_rank is set")
        if not any(v.strip() for v in include_rank_values):
            # Runtime filtering strips/drops blank values, so an all-whitespace tuple would
            # silently become an empty allow-set and drop every row. Reject it up front.
            raise ValueError("include_rank_values must contain at least one non-whitespace value")


class DatasetParams(BaseModel):
    """Parameters for the Dataset component (clean, crop, split, register)."""

    model_config = ConfigDict(frozen=True)

    marker: str = Field(description="Target marker, for example 'co1'.")
    refdb_source: str = Field(description="Reference DB, for example 'BOLD' or 'UNITE'.")
    refdb_snapshot: str = Field(description="Reference-DB lock, for example 'BOLD@2025-06'.")
    crop_mode: Literal["fixed", "primer"] = Field(
        default="fixed", description="Cropping strategy: 'fixed' index slice or 'primer'-anchored."
    )
    primer_set: str | None = Field(
        default=None, description="Named primer catalog entry (see preprocessing.primer_sets)."
    )
    crop_start: int | None = Field(default=None, ge=0)
    crop_end: int | None = Field(default=None, ge=0)
    forward_primer: str | None = Field(default=None, description="5' forward primer (IUPAC).")
    reverse_primer: str | None = Field(default=None, description="Reverse primer 5'->3' (IUPAC).")
    primer_max_mismatches: int = Field(default=0, ge=0)
    max_ambiguous_fraction: float = Field(default=0.05, ge=0.0, le=1.0)
    min_length: int = Field(default=1, ge=1, description="Minimum sequence length after cropping.")
    filter_marker: bool = Field(
        default=True,
        description="Keep only records whose header marker matches 'marker' (drops other loci).",
    )
    include_rank: str | None = Field(
        default=None,
        description="Taxonomic rank to filter on (inclusion); None disables filtering. Records "
        "whose value at this rank is not in include_rank_values are dropped, and empty/unknown "
        "values at the rank are excluded.",
    )
    include_rank_values: tuple[str, ...] | None = Field(
        default=None,
        description="Allowed values at include_rank (case-insensitive); required when "
        "include_rank is set.",
    )
    taxonomy_cleaning: str = Field(
        default="default_v1",
        description="Named taxonomy-cleaning strategy (see preprocessing.taxonomy registry).",
    )
    train_fraction: float = Field(default=0.8, gt=0.0, lt=1.0)
    val_fraction: float = Field(default=0.1, gt=0.0, lt=1.0)
    split_seed: int = Field(default=42, ge=0)
    dedup: bool = Field(
        default=True,
        description="Collapse identical sequences to one hash group so duplicates never "
        "straddle train/val/test. Set false for legacy id-level splitting.",
    )
    conflict_policy: Literal["drop", "lca", "first_sorted"] = Field(
        default="drop",
        description="Resolution when identical sequences carry conflicting taxonomy: drop "
        "the group, keep the per-rank LCA, or keep the smallest-id representative.",
    )
    stratify: bool = Field(
        default=False,
        description="Stratify the split by 'stratify_rank' so every stratum appears in "
        "all three splits.",
    )
    stratify_rank: str = Field(
        default="family",
        description="Taxonomic rank used as the stratification stratum when 'stratify' is set.",
    )
    min_stratum_size: int = Field(
        default=2,
        ge=1,
        description="Strata smaller than this merge into a rare bucket before splitting.",
    )
    subsample: bool = Field(
        default=False,
        description="Family-preserving stratified subsample of the train split toward "
        "'subsample_target'. Full train ids are retained in train_ids_full.txt.",
    )
    subsample_target: int = Field(
        default=125000,
        ge=1,
        description="Approximate number of train ids to keep when 'subsample' is set.",
    )
    subsample_min_per_family: int = Field(
        default=5,
        ge=0,
        description="Minimum train ids kept per family before proportional fill.",
    )
    subsample_max_per_family: int = Field(
        default=2000,
        ge=1,
        description="Maximum train ids kept per family (cap on over-represented families).",
    )
    subsample_stratify_rank: str = Field(
        default="family",
        description="Rank used as the subsample stratum; family-preserving by default.",
    )
    rare_collapse: bool = Field(
        default=False,
        description="Blank genus/species labels rarer than the thresholds, counted on the "
        "train split only; a rare genus cascades to blank its species.",
    )
    rare_min_genus: int = Field(
        default=5,
        ge=1,
        description="Genera with fewer than this many train records are blanked.",
    )
    rare_min_species: int = Field(
        default=10,
        ge=1,
        description="Species with fewer than this many train records are blanked.",
    )
    output_format: Literal["tsv", "parquet"] = Field(
        default="tsv",
        description="Curated taxonomy table format; parquet requires the pyarrow extra.",
    )
    write_jsonl: bool = Field(
        default=True,
        description="Emit curated.jsonl. Disable to skip the large per-record dump at scale.",
    )
    max_records: int = Field(
        default=0,
        ge=0,
        description="Cap the number of input records read from the source (0 = no cap). "
        "Reads the FIRST N records in file order -- a non-random head-of-file prefix, applied "
        "before marker/length/ambiguity filtering, dedup, split, and subsample; the remainder "
        "of the source is discarded. Profiling and smoke-test use only, not production data "
        "selection (a non-zero value silently drops the tail of the reference).",
    )

    @model_validator(mode="after")
    def _check_cross_field_constraints(self) -> "DatasetParams":
        """Enforce constraints that span more than one field.

        ``train_fraction`` and ``val_fraction`` are each validated in isolation, but the
        test split is the remainder ``1 - train - val``; a sum >= 1 would yield an empty
        or overlapping test set silently, so it is rejected here. When both crop bounds
        are given (fixed cropping) the slice must be non-empty and forward. ``stratify_rank``
        must name a supported taxonomic rank.
        """
        fraction_sum = self.train_fraction + self.val_fraction
        if fraction_sum >= 1.0:
            raise ValueError(
                "train_fraction + val_fraction must be < 1.0 to leave a non-empty "
                f"test split, got {self.train_fraction} + {self.val_fraction} = {fraction_sum} "
                f"(implied test_fraction={1.0 - fraction_sum})"
            )
        if (
            self.crop_start is not None
            and self.crop_end is not None
            and self.crop_start >= self.crop_end
        ):
            raise ValueError(
                "crop_start must be < crop_end; got "
                f"crop_start={self.crop_start}, crop_end={self.crop_end}"
            )
        if self.stratify_rank not in SUPPORTED_TAXONOMIC_LEVELS:
            raise ValueError(
                f"stratify_rank {self.stratify_rank!r} is not a supported rank; "
                f"choose from {SUPPORTED_TAXONOMIC_LEVELS}"
            )
        if self.subsample_min_per_family > self.subsample_max_per_family:
            raise ValueError(
                "subsample_min_per_family must be <= subsample_max_per_family; got "
                f"{self.subsample_min_per_family} > {self.subsample_max_per_family}"
            )
        if self.rare_min_genus > self.rare_min_species:
            raise ValueError(
                "rare_min_genus must be <= rare_min_species; got "
                f"{self.rare_min_genus} > {self.rare_min_species}"
            )
        if self.subsample_stratify_rank not in SUPPORTED_TAXONOMIC_LEVELS:
            raise ValueError(
                f"subsample_stratify_rank {self.subsample_stratify_rank!r} is not a supported "
                f"rank; choose from {SUPPORTED_TAXONOMIC_LEVELS}"
            )
        _validate_include_filter(self.include_rank, self.include_rank_values)
        return self

    def params_hash(self) -> str:
        """Return a deterministic sha256 over the canonicalized dataset parameters.

        Mirrors :meth:`PreprocessingConfig.config_hash` so the split, subsample, and
        rare-label settings carry distinct, auditable lineage: the preprocessing hash
        covers only the shared transform fields, not these dataset-stage parameters.
        """
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


DataProcessingMode = Literal["reference", "query", "ground_truth"]
"""Dataset-stage processing mode selected by the ``dataset`` component's ``--mode`` argument.

``reference`` is the default and preserves the current train/validation flow (``DatasetParams``).
``query`` prepares unclassified sequences (``QueryDatasetParams``) and ``ground_truth`` prepares
evaluation labels (``GroundTruthParams``). See MLOps ADR 007.
"""


class QueryDatasetParams(BaseModel):
    """Parameters for the ``query`` dataset mode (crop-and-validate only).

    Prepares unclassified sequences for inference: crop and validate, with no labels, split,
    or dedup. Cropping matches the reference/training transform by default (parity by
    artifact): when ``preprocessing_config_ref`` is set, the crop fields are inherited from
    that reference-mode ``preprocessing_config.json`` and the inline crop fields act only as
    an explicit override. Invalid records are kept and flagged rather than dropped, so every
    query still reaches inference.
    """

    model_config = ConfigDict(frozen=True)

    preprocessing_config_ref: str | None = Field(
        default=None,
        description="Reference-mode preprocessing_config.json to inherit crop settings from "
        "(parity by artifact). When null, the inline crop fields below are used.",
    )
    marker: str | None = Field(
        default=None,
        description="Optional marker recorded for lineage; query records are not marker-filtered.",
    )
    crop_mode: Literal["fixed", "primer"] = Field(
        default="fixed", description="Cropping strategy: 'fixed' index slice or 'primer'-anchored."
    )
    primer_set: str | None = Field(default=None, description="Named primer catalog entry.")
    crop_start: int | None = Field(default=None, ge=0)
    crop_end: int | None = Field(default=None, ge=0)
    forward_primer: str | None = Field(default=None, description="5' forward primer (IUPAC).")
    reverse_primer: str | None = Field(default=None, description="Reverse primer 5'->3' (IUPAC).")
    primer_max_mismatches: int = Field(default=0, ge=0)
    max_ambiguous_fraction: float = Field(default=0.05, ge=0.0, le=1.0)
    min_length: int = Field(default=1, ge=1, description="Minimum sequence length after cropping.")
    output_format: Literal["tsv", "parquet"] = Field(default="tsv")
    max_records: int = Field(
        default=0,
        ge=0,
        description="Cap the number of input records read (0 = no cap). Reads the FIRST N "
        "records in file order -- a non-random head-of-file prefix, not a sample. Profiling "
        "and smoke-test use only.",
    )

    @model_validator(mode="after")
    def _check_crop_bounds(self) -> "QueryDatasetParams":
        """When both fixed-crop bounds are given, the slice must be non-empty and forward."""
        if (
            self.crop_start is not None
            and self.crop_end is not None
            and self.crop_start >= self.crop_end
        ):
            raise ValueError(
                "crop_start must be < crop_end; got "
                f"crop_start={self.crop_start}, crop_end={self.crop_end}"
            )
        return self

    def params_hash(self) -> str:
        """Return a deterministic sha256 over the canonicalized query parameters."""
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class GroundTruthParams(BaseModel):
    """Parameters for the ``ground_truth`` dataset mode (label cleaning + referential check).

    Cleans evaluation labels with the same taxonomy strategy (and, when provided, the same
    training rare-collapse artifact) as the reference flow, then verifies every ground-truth
    row maps back to ``reference_dataset``. Matched coverage below ``coverage_threshold``
    fails the run; the gate is directional (ground truth must be a subset of the dataset).
    """

    model_config = ConfigDict(frozen=True)

    reference_dataset: str = Field(
        description="Sequence dataset the labels are validated against (the query dataset by "
        "default)."
    )
    match_by: Literal["id", "sequence_hash"] = Field(
        default="id",
        description="Referential match key; 'sequence_hash' is the fallback when ids differ "
        "across sources.",
    )
    coverage_threshold: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Minimum matched fraction (ground truth subset of dataset) required to "
        "pass; default 1.0 (100%).",
    )
    taxonomy_cleaning: str = Field(
        default="default_v1", description="Named taxonomy-cleaning strategy."
    )
    rare_collapse_ref: str | None = Field(
        default=None,
        description="Training rare-collapse artifact to reuse so labels match the training "
        "label space; when null, no rare-collapse is applied.",
    )
    include_rank: str | None = Field(
        default=None,
        description="Taxonomic rank to filter ground-truth rows on (inclusion); None disables. "
        "Rows whose value at this rank is not in include_rank_values are dropped.",
    )
    include_rank_values: tuple[str, ...] | None = Field(
        default=None,
        description="Allowed values at include_rank (case-insensitive).",
    )
    output_format: Literal["tsv", "parquet"] = Field(default="tsv")

    @model_validator(mode="after")
    def _check_include_filter(self) -> "GroundTruthParams":
        _validate_include_filter(self.include_rank, self.include_rank_values)
        return self

    def params_hash(self) -> str:
        """Return a deterministic sha256 over the canonicalized ground-truth parameters."""
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TrainingParams(BaseModel):
    """Parameters for the Training component.

    Defaults mirror the OmniDNA-20M starting point (FEAT-1.4). Architecture-agnostic
    fields are stable; ``model_name`` and ``encoder_mode`` select the variant and the
    E0-E3 experiment preset.
    """

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_name: str = Field(default="zehui127/Omni-DNA-20M", description="Base model id.")
    allow_unpinned_remote_code: bool = Field(
        default=False,
        description=(
            "When true, allows trust_remote_code model loading without a pinned Hub revision "
            "for unknown model_name values. Keep false by default for secure/reproducible runs."
        ),
    )
    encoder_mode: Literal["frozen", "finetune", "lora"] = "finetune"
    taxonomic_levels: tuple[str, ...] = Field(
        default=E0_TAXONOMIC_LEVELS,
        description="Ranks the model builds a classification head for; any ordered "
        "(coarse-to-fine) subset of SUPPORTED_TAXONOMIC_LEVELS. Defaults to the 5 E0 ranks.",
    )
    max_seq_length: int = Field(default=512, ge=1)
    epochs: int = Field(default=10, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=5e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    label_smoothing: float = Field(default=0.1, ge=0.0, le=1.0)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"
    num_workers: int = Field(default=2, ge=0)
    seed: int = Field(default=42, ge=0)
    checkpoint_interval_steps: int = Field(
        default=0,
        ge=0,
        description="Step-level (mid-epoch) checkpointing is not implemented; leave 0. "
        "Per-epoch checkpoint/resume is always on. A non-zero value raises NotImplementedError.",
    )
    early_stopping_patience: int = Field(
        default=3,
        ge=0,
        description=(
            "Stop after N epochs without validation F1 gain at the finest configured rank; "
            "0 disables."
        ),
    )

    @model_validator(mode="after")
    def _check_taxonomic_levels(self) -> "TrainingParams":
        """Validate that ``taxonomic_levels`` is a coarse-to-fine subset of supported ranks.

        The pipeline builds one head per configured rank, so the list must contain only
        known ranks, no duplicates, and stay in the canonical coarse-to-fine order (the
        rank cascade and resolution masking both depend on that ordering).
        """
        levels = tuple(self.taxonomic_levels)
        if not levels:
            raise ValueError("taxonomic_levels must not be empty")
        unknown = [rank for rank in levels if rank not in SUPPORTED_TAXONOMIC_LEVELS]
        if unknown:
            raise ValueError(
                f"taxonomic_levels contains unsupported ranks {unknown}; "
                f"choose from {SUPPORTED_TAXONOMIC_LEVELS}"
            )
        if len(set(levels)) != len(levels):
            raise ValueError(f"taxonomic_levels must not repeat ranks; got {levels}")
        order = {rank: i for i, rank in enumerate(SUPPORTED_TAXONOMIC_LEVELS)}
        if [order[rank] for rank in levels] != sorted(order[rank] for rank in levels):
            raise ValueError(
                "taxonomic_levels must be ordered coarse-to-fine, a subsequence of "
                f"{SUPPORTED_TAXONOMIC_LEVELS}; got {levels}"
            )
        return self


class InferenceParams(BaseModel):
    """Parameters for the batch Inference component."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_ref: str = Field(description="Registered model reference, for example 'name:version'.")
    max_seq_length: int = Field(default=512, ge=1)
    batch_size: int = Field(default=64, ge=1)
    output_format: Literal["jsonl"] = Field(
        default="jsonl",
        description="Prediction serialisation; JSONL of PredictionRecord is the pipeline contract.",
    )


class TaxonomyRecord(BaseModel):
    """One sequence's taxonomy from a single source, exchanged as JSONL.

    A record describes *one* per-rank taxonomy assignment for a sequence. Its role
    — model prediction or expected label — is set by the pipeline stream it belongs to
    (the evaluation stage's ``predictions``/``expected_labels`` ports), not by the field
    names. This keeps one schema for both so the inference producer stays label-free and
    evaluation can join streams by ``id`` and compare them symmetrically.

    ``taxonomy`` is keyed by rank name (for example ``genus``, ``species``); the
    active ranks follow whatever produced the record, so the schema stays rank-list
    agnostic and does not enforce a fixed rank vocabulary. ``confidence_per_level``
    is optional (ground truth and some baselines carry no scores). ``source`` records
    provenance, including the model reference for model predictions.

    ``frozen=True`` prevents attribute rebinding (so a record is treated as a value);
    the ``taxonomy``/``confidence_per_level`` mappings themselves are not deep-frozen,
    so callers must not mutate them in place.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Stable record id (parsed sequence id) for lineage/joins.")
    taxonomy: dict[str, str] = Field(description="Label per rank, for example {'genus': 'Aedes'}.")
    confidence_per_level: dict[str, float] = Field(
        default_factory=dict,
        description="Confidence in [0, 1] per rank, aligned with taxonomy (empty if none).",
    )
    source: str | None = Field(
        default=None,
        description=(
            "Provenance of this taxonomy: the registered model reference "
            "('name:version') for model predictions, 'blast'/'lca' for baselines, "
            "or 'truth' for ground truth. None when unspecified."
        ),
    )

    @model_validator(mode="after")
    def _check_confidence_per_level(self) -> "TaxonomyRecord":
        """Confidences must be in [0, 1] and keyed by ranks present in ``taxonomy``."""
        for rank, score in self.confidence_per_level.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"confidence for rank {rank!r} must be in [0, 1], got {score}")
            if rank not in self.taxonomy:
                raise ValueError(f"confidence rank {rank!r} is not present in taxonomy")
        return self


# Backward-compatible alias: inference producers/consumers use PredictionRecord
# naming, while existing evaluation paths still reference TaxonomyRecord.
PredictionRecord = TaxonomyRecord


SUPPORTED_EVALUATION_METRICS: tuple[str, ...] = (
    "f1",
    "hierarchical_f1",
    "biological_consistency",
    "confidence_binning",
    "over_classification",
)


class EvaluationParams(BaseModel):
    """Parameters for the Evaluation component.

    ``acceptance_thresholds`` stays unset until the Open Decision is resolved.
    """

    model_config = ConfigDict(frozen=True)

    metrics: tuple[str, ...] = Field(
        default=(
            "f1",
            "hierarchical_f1",
            "biological_consistency",
            "confidence_binning",
            "over_classification",
        )
    )
    taxonomic_levels: tuple[str, ...] = Field(default=("species", "genus", "family"))
    acceptance_thresholds: dict[str, float] | None = Field(
        default=None, description="Per-level thresholds; unset pending the Open Decision."
    )

    @model_validator(mode="after")
    def _check_taxonomic_levels(self) -> "EvaluationParams":
        """taxonomic_levels must be a subset of SUPPORTED_TAXONOMIC_LEVELS."""
        unsupported = set(self.taxonomic_levels) - set(SUPPORTED_TAXONOMIC_LEVELS)
        if unsupported:
            raise ValueError(f"Unsupported taxonomic levels: {unsupported}")
        unsupported_metrics = set(self.metrics) - set(SUPPORTED_EVALUATION_METRICS)
        if unsupported_metrics:
            raise ValueError(f"Unsupported metrics: {unsupported_metrics}")
        return self


class ComponentContract(BaseModel):
    """The typed signature of a pipeline component: ports plus a parameter model."""

    model_config = ConfigDict(frozen=True)

    name: str
    pipeline: Pipeline
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    params_schema: str = Field(description="Name of the Pydantic params model for this component.")


DATASET_CONTRACT = ComponentContract(
    name="h3-dataset",
    pipeline="dataset",
    inputs=(
        Port(name="raw", type=PortType.URI_FOLDER, description="Raw FASTA/FASTQ input."),
        Port(name="reference_db", type=PortType.URI_FILE, description="Reference DB snapshot."),
    ),
    outputs=(
        Port(name="curated", type=PortType.URI_FOLDER, description="Cleaned, cropped records."),
        Port(name="splits", type=PortType.URI_FOLDER, description="Train/val/test id manifests."),
    ),
    params_schema="DatasetParams",
)

TRAINING_CONTRACT = ComponentContract(
    name="h3-training",
    pipeline="training",
    inputs=(
        Port(name="data", type=PortType.URI_FILE, description="Curated, labelled sequences."),
        Port(name="train_ids", type=PortType.URI_FILE, description="Training split ids."),
        Port(name="val_ids", type=PortType.URI_FILE, description="Validation split ids."),
    ),
    outputs=(
        Port(name="model_output", type=PortType.URI_FOLDER, description="Trained model artifact."),
    ),
    params_schema="TrainingParams",
)

INFERENCE_CONTRACT = ComponentContract(
    name="h3-inference",
    pipeline="inference",
    inputs=(
        Port(name="model", type=PortType.URI_FOLDER, description="Registered model artifact."),
        Port(name="data", type=PortType.URI_FILE, description="Sequences to score."),
    ),
    outputs=(
        Port(name="predictions", type=PortType.URI_FOLDER, description="Predictions with scores."),
    ),
    params_schema="InferenceParams",
)

EVALUATION_CONTRACT = ComponentContract(
    name="h3-evaluation",
    pipeline="evaluation",
    inputs=(
        Port(name="predictions", type=PortType.URI_FOLDER, description="Model predictions."),
        Port(
            name="expected_labels",
            type=PortType.URI_FILE,
            description="Reference labels to score against (any labelled dataset).",
        ),
    ),
    outputs=(
        Port(name="report", type=PortType.URI_FOLDER, description="Metrics and comparison report."),
    ),
    params_schema="EvaluationParams",
)

CONTRACTS: tuple[ComponentContract, ...] = (
    DATASET_CONTRACT,
    TRAINING_CONTRACT,
    INFERENCE_CONTRACT,
    EVALUATION_CONTRACT,
)


def get_contract(name: str) -> ComponentContract:
    """Return the contract with the given component name."""
    for contract in CONTRACTS:
        if contract.name == name:
            return contract
    raise KeyError(f"no component contract named {name!r}")
