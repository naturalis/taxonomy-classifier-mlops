"""Unit tests for taxonomy placeholder normalization and unknown cascade."""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.preprocessing.taxonomy import (
    UNKNOWN,
    available_cleaners,
    cascade_unknowns,
    get_cleaner,
    is_unknown,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "value",
    [
        "",
        "  ",
        "nan",
        "None",
        "unknown",
        "unidentified",
        "Cortinarius sp.",
        "Aedes sp",
        "Fungi_gen_Incertae_sedis",
        "incertae sedis",
        "Fungi incertae",
        "unclassified_Fungi",
        "metagenome",
        "uncultured fungus",
        "environmental sample",
        "Genus cf. species",
        "Genus aff. species",
    ],
)
def test_is_unknown_true_for_placeholders(value: str) -> None:
    assert is_unknown(value) is True


@pytest.mark.parametrize("value", ["Arthropoda", "Insecta", "Aedes", "Culicidae"])
def test_is_unknown_false_for_real_labels(value: str) -> None:
    assert is_unknown(value) is False


def test_cascade_from_middle_rank() -> None:
    taxonomy = ["Arthropoda", "incertae sedis", "Diptera", "Culicidae", "Aedes"]
    assert cascade_unknowns(taxonomy) == [
        "Arthropoda",
        UNKNOWN,
        UNKNOWN,
        UNKNOWN,
        UNKNOWN,
    ]


def test_cascade_normalizes_species_suffix_only() -> None:
    taxonomy = ["Arthropoda", "Insecta", "Diptera", "Culicidae", "Aedes sp."]
    assert cascade_unknowns(taxonomy) == [
        "Arthropoda",
        "Insecta",
        "Diptera",
        "Culicidae",
        UNKNOWN,
    ]


def test_cascade_all_known_is_unchanged() -> None:
    taxonomy = ["Arthropoda", "Insecta", "Diptera", "Culicidae", "Aedes"]
    assert cascade_unknowns(taxonomy) == taxonomy


# --- First-party taxonomy-cleaning invariants ---
#
# These pin the intended behaviour of the package's taxonomy cleaner (the standalone source of
# truth in this blueprint): a shared placeholder vocabulary must be classified as unknown, real
# labels as known, and the cleaner additionally normalizes pandas string-nulls and a few extra
# placeholder tokens.

# Placeholders that must be classified as unknown.
_SHARED_PLACEHOLDERS = [
    "unknown",
    "unidentified",
    "no identification",
    "incertae sedis",
    "Fungi_gen_Incertae_sedis",
    "uncultured fungus",
    "Cortinarius sp.",
    "Aedes sp",
    "Genus cf. species",
    "Genus aff. species",
]

# Real labels that must be classified as known.
_SHARED_KNOWN = ["Arthropoda", "Insecta", "Diptera", "Culicidae", "Aedes"]

# Additional tokens the cleaner normalizes to unknown (pandas string-nulls and placeholders).
_EXTRA_UNKNOWN = [
    "nan",
    "none",
    "null",
    "na",
    "environmental sample",
    "unclassified_Fungi",
    "metagenome",
    "Fungi incertae",
]


@pytest.mark.parametrize("value", _SHARED_PLACEHOLDERS)
def test_placeholders_classified_unknown(value: str) -> None:
    assert is_unknown(value) is True


@pytest.mark.parametrize("value", _SHARED_KNOWN)
def test_known_labels_classified_known(value: str) -> None:
    assert is_unknown(value) is False


@pytest.mark.parametrize("value", _EXTRA_UNKNOWN)
def test_extra_placeholder_tokens_unknown(value: str) -> None:
    assert is_unknown(value) is True


# --- Versioned cleaning strategy registry ---


def test_registry_lists_builtin_strategies() -> None:
    assert available_cleaners() == ["default_v1", "none", "unite_legacy_v1"]


def test_get_cleaner_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown taxonomy cleaner"):
        get_cleaner("does_not_exist")


def test_default_v1_is_strict() -> None:
    cleaner = get_cleaner("default_v1")
    assert cleaner.is_unknown("environmental sample") is True
    assert cleaner.is_unknown("nan") is True
    assert cleaner.is_unknown("Aedes") is False


def test_unite_legacy_v1_is_looser() -> None:
    cleaner = get_cleaner("unite_legacy_v1")
    # Looser than default: environmental / pandas string-nulls are treated as real labels.
    assert cleaner.is_unknown("environmental sample") is False
    assert cleaner.is_unknown("nan") is False
    # But it still collapses the shared placeholder vocabulary.
    assert cleaner.is_unknown("Cortinarius sp.") is True
    assert cleaner.is_unknown("no identification") is True
    assert cleaner.cascade(["Arthropoda", "incertae sedis", "Diptera"]) == [
        "Arthropoda",
        UNKNOWN,
        UNKNOWN,
    ]


def test_none_keeps_placeholder_labels_verbatim() -> None:
    cleaner = get_cleaner("none")
    assert cleaner.is_unknown("Aedes sp.") is False
    assert cleaner.is_unknown("  ") is True
    assert cleaner.cascade(["Arthropoda", "Aedes sp.", ""]) == ["Arthropoda", "Aedes sp.", ""]
