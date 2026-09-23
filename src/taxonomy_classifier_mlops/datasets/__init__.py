"""Dataset pipeline stage for taxonomy-classification experiments."""

from .labels import RareCollapse, build_rare_collapse
from .pipeline import (
    read_fasta,
    run_dataset,
    run_ground_truth_dataset,
    run_query_dataset,
    split_ids,
)
from .readers import (
    FastaSource,
    iter_fasta_records,
    iter_tabular_rows,
    iter_tabular_sequence_records,
    open_text_stream,
    resolve_fasta_sources,
)
from .reference_validation import (
    ReferenceValidationReport,
    ReferenceValidationThresholds,
    validate_reference_table,
    write_reference_validation_report,
)
from .splitting import (
    HashGroup,
    LabelledUnit,
    collapse_duplicates,
    compute_sequence_hash,
    split_hash_groups,
    subsample_train,
)
from .writers import write_curated_table

__all__ = [
    "read_fasta",
    "run_dataset",
    "run_ground_truth_dataset",
    "run_query_dataset",
    "split_ids",
    "FastaSource",
    "iter_fasta_records",
    "iter_tabular_rows",
    "iter_tabular_sequence_records",
    "open_text_stream",
    "resolve_fasta_sources",
    "RareCollapse",
    "build_rare_collapse",
    "HashGroup",
    "LabelledUnit",
    "collapse_duplicates",
    "compute_sequence_hash",
    "split_hash_groups",
    "subsample_train",
    "write_curated_table",
    "ReferenceValidationReport",
    "ReferenceValidationThresholds",
    "validate_reference_table",
    "write_reference_validation_report",
]
