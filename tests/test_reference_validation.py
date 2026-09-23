"""Tests for consumer reference-database validation (ADR 009)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from taxonomy_classifier_mlops.datasets.reference_validation import (
    ReferenceValidationThresholds,
    validate_reference_table,
    write_reference_validation_report,
)
from taxonomy_classifier_mlops.pipelines.entrypoints import validate_reference

pytestmark = pytest.mark.unit


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_reference_passes(tmp_path: Path) -> None:
    ref = _write(
        tmp_path / "ref.tsv",
        "id\tsequence\tkingdom\tgenus\n"
        "r1\tACGTACGT\tFungi\tAspergillus\n"
        "r2\tACGTTTGG\tFungi\tPenicillium\n",
    )
    report = validate_reference_table(ref)
    assert report.passed is True
    assert report.total_records == 2
    assert report.id_fraction == 1.0 and report.sequence_fraction == 1.0
    assert report.rank_completeness["kingdom"] == 1.0
    assert report.rank_completeness["genus"] == 1.0


def test_missing_columns_fail(tmp_path: Path) -> None:
    ref = _write(tmp_path / "ref.tsv", "id\tkingdom\nr1\tFungi\n")
    report = validate_reference_table(ref)
    assert report.passed is False
    assert any("sequence" in f for f in report.failures)


def test_low_coverage_fails(tmp_path: Path) -> None:
    ref = _write(
        tmp_path / "ref.tsv",
        "id\tsequence\tkingdom\nr1\tACGT\tFungi\n\tACGT\tFungi\n",
    )
    report = validate_reference_table(ref)
    assert report.passed is False
    assert any("id coverage" in f for f in report.failures)


def test_duplicates_and_completeness_reported(tmp_path: Path) -> None:
    ref = _write(
        tmp_path / "ref.tsv",
        "id\tsequence\tkingdom\tgenus\n"
        "r1\tACGTACGT\tFungi\tAspergillus\n"
        "r2\tACGTACGT\tFungi\tunknown\n",  # duplicate sequence; genus unresolved
    )
    report = validate_reference_table(ref)
    assert report.passed is True
    assert report.duplicate_sequence_hashes == 1
    assert report.rank_completeness["genus"] == 0.5


def test_ambiguous_and_short_reported(tmp_path: Path) -> None:
    ref = _write(
        tmp_path / "ref.tsv",
        "id\tsequence\tkingdom\nr1\tNNNNACGT\tFungi\nr2\tAC\tFungi\n",
    )
    report = validate_reference_table(
        ref, ReferenceValidationThresholds(max_ambiguous_fraction=0.05, min_length=4)
    )
    assert report.sequences_exceeding_ambiguous_fraction == 1
    assert report.short_sequences == 1


def test_report_is_written(tmp_path: Path) -> None:
    ref = _write(tmp_path / "ref.tsv", "id\tsequence\tkingdom\nr1\tACGT\tFungi\n")
    report = validate_reference_table(ref)
    path = write_reference_validation_report(report, tmp_path / "out")
    assert path.name == "reference_validation_report.json"
    data = json.loads(path.read_text())
    assert data["passed"] is True and data["total_records"] == 1


def test_cli_raises_on_failure(tmp_path: Path) -> None:
    ref = _write(tmp_path / "ref.tsv", "id\tkingdom\nr1\tFungi\n")  # no sequence column
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        validate_reference.main(["--reference", str(ref), "--output", str(out)])
    # The report is written before the CLI exits non-zero.
    assert (out / "reference_validation_report.json").exists()
