"""Tests for the named primer catalog and its integration with the config."""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.preprocessing import PreprocessingConfig
from taxonomy_classifier_mlops.preprocessing.marker import normalize_marker
from taxonomy_classifier_mlops.preprocessing.primer import reverse_complement
from taxonomy_classifier_mlops.preprocessing.primer_sets import (
    available_primer_sets,
    get_primer_set,
)

pytestmark = pytest.mark.unit

_IUPAC = set("ACGTRYSWKMBDHVN")


def test_catalog_lists_expected_sets() -> None:
    assert available_primer_sets() == [
        "folmer_coi",
        "its2_fits7_fwd",
        "its2_fits7_its4",
        "its2_its3_its4",
        "leray_coi",
        "leray_coi_fwd",
    ]


def test_get_primer_set_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown primer set"):
        get_primer_set("no_such_primer")


@pytest.mark.parametrize("name", available_primer_sets())
def test_every_set_is_iupac_and_marker_known(name: str) -> None:
    primer_set = get_primer_set(name)
    assert normalize_marker(primer_set.marker) in {"co1", "its"}
    assert set(primer_set.forward) <= _IUPAC
    assert set(primer_set.reverse) <= _IUPAC
    # Reverse complement is well-defined for every base (no non-IUPAC symbols).
    assert len(reverse_complement(primer_set.reverse)) == len(primer_set.reverse)
    assert primer_set.reference


def test_its2_fits7_its4_sequences() -> None:
    primer_set = get_primer_set("its2_fits7_its4")
    assert primer_set.forward == "GTGARTCATCGAATCTTTG"
    assert primer_set.reverse == "TCCTCCGCTTATTGATATGC"


def test_config_fills_primers_from_named_set() -> None:
    config = PreprocessingConfig(marker="its", crop_mode="primer", primer_set="its2_fits7_its4")
    assert config.forward_primer == "GTGARTCATCGAATCTTTG"
    assert config.reverse_primer == "TCCTCCGCTTATTGATATGC"


def test_explicit_primer_overrides_named_set_per_side() -> None:
    config = PreprocessingConfig(
        marker="its",
        crop_mode="primer",
        primer_set="its2_fits7_its4",
        forward_primer="ACGTACGT",
    )
    assert config.forward_primer == "ACGTACGT"  # explicit wins
    assert config.reverse_primer == "TCCTCCGCTTATTGATATGC"  # filled from the set


def test_named_set_is_part_of_config_hash() -> None:
    fits7 = PreprocessingConfig(marker="its", crop_mode="primer", primer_set="its2_fits7_its4")
    its3 = PreprocessingConfig(marker="its", crop_mode="primer", primer_set="its2_its3_its4")
    assert fits7.config_hash() != its3.config_hash()


def test_leray_coi_fwd_is_forward_only() -> None:
    primer_set = get_primer_set("leray_coi_fwd")
    assert primer_set.forward == "GGWACWGGWTGAACWGTWTAYCCYCC"
    assert primer_set.reverse == ""
    # Empty reverse resolves to None, so primer cropping trims to the sequence end.
    config = PreprocessingConfig(marker="co1", crop_mode="primer", primer_set="leray_coi_fwd")
    assert config.forward_primer == "GGWACWGGWTGAACWGTWTAYCCYCC"
    assert config.reverse_primer is None


def test_its2_fits7_fwd_is_forward_only() -> None:
    primer_set = get_primer_set("its2_fits7_fwd")
    assert primer_set.forward == "GTGARTCATCGAATCTTTG"
    assert primer_set.reverse == ""
    # Empty reverse resolves to None, so primer cropping trims to the sequence end.
    config = PreprocessingConfig(marker="its", crop_mode="primer", primer_set="its2_fits7_fwd")
    assert config.forward_primer == "GTGARTCATCGAATCTTTG"
    assert config.reverse_primer is None
