"""Unit tests for IUPAC-aware primer matching."""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.preprocessing.primer import find_primer, reverse_complement

pytestmark = pytest.mark.unit


def test_reverse_complement_palindrome() -> None:
    assert reverse_complement("GGATCC") == "GGATCC"


def test_reverse_complement_with_iupac() -> None:
    assert reverse_complement("GGWAC") == "GTWCC"


def test_find_primer_exact_match() -> None:
    assert find_primer("AAAGGGTTT", "GGG") == 3


def test_find_primer_is_iupac_degenerate() -> None:
    # G R T with R = A/G matches "GAT" at index 3.
    assert find_primer("AAAGATTT", "GRT") == 3


def test_find_primer_tolerates_mismatches() -> None:
    # ACGA is one mismatch from ACGT at index 0.
    assert find_primer("ACGTACGT", "ACGA", max_mismatches=1) == 0
    assert find_primer("ACGTACGT", "ACGA", max_mismatches=0) is None


def test_find_primer_honours_start_offset() -> None:
    assert find_primer("GGGAAAGGG", "GGG", start=1) == 6


def test_find_primer_absent_returns_none() -> None:
    assert find_primer("AAAA", "GG") is None


def test_find_primer_rejects_non_iupac() -> None:
    with pytest.raises(ValueError, match="non-IUPAC"):
        find_primer("AAA", "GZ")
