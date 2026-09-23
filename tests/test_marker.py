"""Unit tests for marker identification and filtering."""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.preprocessing.marker import (
    header_marker,
    matches_marker,
    normalize_marker,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("co1", "co1"),
        ("CO1", "co1"),
        ("COI-5P", "co1"),
        ("its", "its"),
        ("ITS2", "its"),
        ("18S", "18s"),
        ("unmapped", "unmapped"),
    ],
)
def test_normalize_marker_resolves_aliases(raw: str, expected: str) -> None:
    assert normalize_marker(raw) == expected


def test_header_marker_reads_bold_locus() -> None:
    assert header_marker("GBMIN123-13|Insecta|COI-5P|KX000000") == "co1"


def test_header_marker_indeterminate_for_unite() -> None:
    # UNITE headers omit the locus (ITS by construction) -> indeterminate.
    assert header_marker("UNITE|MF579428|SH1117283.10FU k__Metazoa;p__Nematoda") is None


def test_matches_marker_keeps_indeterminate_by_default() -> None:
    assert matches_marker("UNITE|MF579428|SH1117283.10FU", "its") is True


def test_matches_marker_keeps_matching_locus() -> None:
    assert matches_marker("proc|Insecta|COI-5P|acc", "co1") is True


def test_matches_marker_drops_other_locus() -> None:
    # Header names a different known locus -> dropped for the target marker.
    assert matches_marker("proc|Plantae|18S rRNA gene", "co1") is False
    assert matches_marker("proc|Insecta|COI-5P|acc", "its") is False


def test_matches_marker_can_drop_indeterminate() -> None:
    assert matches_marker("no-locus-here", "co1", keep_indeterminate=False) is False
