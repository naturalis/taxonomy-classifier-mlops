"""Golden-path test: the synthetic sample generator produces a valid reference dataset."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from taxonomy_classifier_mlops.datasets.reference_validation import validate_reference_table

pytestmark = pytest.mark.unit

_GENERATOR = Path(__file__).resolve().parents[1] / "scripts" / "generate_sample_data.py"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("generate_sample_data", _GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_sample_reference_passes_validation(tmp_path: Path) -> None:
    generator = _load_generator()
    generator.generate(tmp_path, reference_size=20, query_size=6, seed=1, length=120)

    report = validate_reference_table(tmp_path / "reference" / "reference.tsv")
    assert report.passed is True
    assert report.total_records == 20
    assert report.rank_completeness["species"] == 1.0

    # The reference and query FASTAs are emitted for the dataset reference/query modes.
    assert (tmp_path / "reference" / "reference.fasta").exists()
    assert (tmp_path / "query" / "query.fasta").exists()

    # Query and ground truth align on ids (header + 6 rows each).
    query_lines = (tmp_path / "query" / "query.tsv").read_text(encoding="utf-8").splitlines()
    truth_lines = (
        (tmp_path / "ground_truth" / "ground_truth.tsv").read_text(encoding="utf-8").splitlines()
    )
    assert len(query_lines) == len(truth_lines) == 7


def test_generation_is_deterministic(tmp_path: Path) -> None:
    generator = _load_generator()
    a, b = tmp_path / "a", tmp_path / "b"
    generator.generate(a, reference_size=10, query_size=4, seed=7, length=80)
    generator.generate(b, reference_size=10, query_size=4, seed=7, length=80)
    assert (a / "reference" / "reference.tsv").read_text() == (
        b / "reference" / "reference.tsv"
    ).read_text()
