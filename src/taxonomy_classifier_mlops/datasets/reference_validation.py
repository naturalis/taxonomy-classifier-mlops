"""Pre-flight validation for a consumer-supplied reference database (see ADR 009).

Reads a tabular reference table and produces a report of structural and quality checks. Hard
checks (required columns, minimum record count, id/sequence coverage) gate the run; the rest
(label completeness, duplication, ambiguity, short sequences) are reported for review. The
reader, taxonomy cleaner, and sequence hashing are reused from the dataset stage so validation
stays consistent with how the pipeline later processes the same data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..preprocessing import TAXONOMY_RANKS
from ..preprocessing.taxonomy import is_unknown
from .readers import iter_tabular_rows, normalize_tabular_row
from .splitting import compute_sequence_hash

_UNAMBIGUOUS_BASES = frozenset("ACGT")


@dataclass(frozen=True)
class ReferenceValidationThresholds:
    """Gate thresholds and reporting parameters for reference validation."""

    min_records: int = 1
    min_id_fraction: float = 1.0
    min_sequence_fraction: float = 1.0
    required_ranks: tuple[str, ...] = ("kingdom",)
    max_ambiguous_fraction: float = 0.05
    min_length: int = 1


@dataclass
class ReferenceValidationReport:
    """Outcome of validating a reference table."""

    total_records: int = 0
    with_id: int = 0
    with_sequence: int = 0
    id_fraction: float = 0.0
    sequence_fraction: float = 0.0
    duplicate_sequence_hashes: int = 0
    duplicate_rate: float = 0.0
    rank_completeness: dict[str, float] = field(default_factory=dict)
    sequences_exceeding_ambiguous_fraction: int = 0
    short_sequences: int = 0
    columns_seen: list[str] = field(default_factory=list)
    passed: bool = False
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_records": self.total_records,
            "with_id": self.with_id,
            "with_sequence": self.with_sequence,
            "id_fraction": self.id_fraction,
            "sequence_fraction": self.sequence_fraction,
            "duplicate_sequence_hashes": self.duplicate_sequence_hashes,
            "duplicate_rate": self.duplicate_rate,
            "rank_completeness": self.rank_completeness,
            "sequences_exceeding_ambiguous_fraction": self.sequences_exceeding_ambiguous_fraction,
            "short_sequences": self.short_sequences,
            "columns_seen": self.columns_seen,
            "passed": self.passed,
            "failures": self.failures,
        }


def _ambiguous_fraction(sequence: str) -> float:
    """Return the fraction of non-ACGT characters in an uppercased sequence."""
    upper = sequence.upper()
    non_acgt = sum(1 for base in upper if base not in _UNAMBIGUOUS_BASES)
    return non_acgt / len(upper)


def validate_reference_table(
    path: str | Path, thresholds: ReferenceValidationThresholds | None = None
) -> ReferenceValidationReport:
    """Validate a tabular reference database and return a report (streaming, bounded memory)."""
    thresholds = thresholds or ReferenceValidationThresholds()
    report = ReferenceValidationReport()

    rank_resolved = {rank: 0 for rank in TAXONOMY_RANKS}
    hash_counts: dict[str, int] = {}
    columns_seen: set[str] = set()

    for row in iter_tabular_rows(Path(path)):
        low = normalize_tabular_row(row)
        columns_seen.update(low)
        report.total_records += 1

        record_id = (low.get("id") or "").strip()
        sequence = (low.get("sequence") or "").strip()
        if record_id:
            report.with_id += 1
        if sequence:
            report.with_sequence += 1
            digest = compute_sequence_hash(sequence.upper())
            hash_counts[digest] = hash_counts.get(digest, 0) + 1
            if len(sequence) < thresholds.min_length:
                report.short_sequences += 1
            if _ambiguous_fraction(sequence) > thresholds.max_ambiguous_fraction:
                report.sequences_exceeding_ambiguous_fraction += 1
        for rank in TAXONOMY_RANKS:
            value = (low.get(rank) or "").strip()
            if value and not is_unknown(value):
                rank_resolved[rank] += 1

    total = report.total_records
    report.columns_seen = sorted(columns_seen)
    report.id_fraction = report.with_id / total if total else 0.0
    report.sequence_fraction = report.with_sequence / total if total else 0.0
    report.duplicate_sequence_hashes = sum(1 for count in hash_counts.values() if count > 1)
    duplicate_rows = sum(count - 1 for count in hash_counts.values() if count > 1)
    report.duplicate_rate = duplicate_rows / report.with_sequence if report.with_sequence else 0.0
    report.rank_completeness = {
        rank: (resolved / total if total else 0.0) for rank, resolved in rank_resolved.items()
    }

    # Hard checks: gate the run.
    failures: list[str] = []
    if "id" not in columns_seen:
        failures.append("missing required column: id")
    if "sequence" not in columns_seen:
        failures.append("missing required column: sequence")
    for rank in thresholds.required_ranks:
        if rank not in columns_seen:
            failures.append(f"missing required taxonomy column: {rank}")
    if total < thresholds.min_records:
        failures.append(f"too few records: {total} < {thresholds.min_records}")
    if report.id_fraction < thresholds.min_id_fraction:
        failures.append(
            f"id coverage {report.id_fraction:.4f} below {thresholds.min_id_fraction:.4f}"
        )
    if report.sequence_fraction < thresholds.min_sequence_fraction:
        failures.append(
            f"sequence coverage {report.sequence_fraction:.4f} below "
            f"{thresholds.min_sequence_fraction:.4f}"
        )

    report.failures = failures
    report.passed = not failures
    return report


def write_reference_validation_report(report: ReferenceValidationReport, output_dir: Path) -> Path:
    """Write ``reference_validation_report.json`` into ``output_dir`` and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "reference_validation_report.json"
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path
