"""Unit tests for FASTA header taxonomy parsing."""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.preprocessing.header_taxonomy import parse_header_taxonomy

pytestmark = pytest.mark.unit

_UNITE = (
    "UNITE|MF579428|SH1117283.10FU "
    "k__Fungi;p__Ascomycota;c__Eurotiomycetes;o__Eurotiales;"
    "f__Aspergillaceae;g__Aspergillus;s__Aspergillus_niger"
)

_BOLD = (
    "BOLD|AANIC003-10|COI-5P "
    "k__Animalia;skg__None;p__Arthropoda;sp__None;c__Insecta;o__Lepidoptera;"
    "f__Geometridae;sf__Oenochrominae;t__None;g__Arhodia;s__Arhodia lasiocamparia;ss__None"
)


def test_parses_full_unite_lineage() -> None:
    assert parse_header_taxonomy(_UNITE) == {
        "kingdom": "Fungi",
        "phylum": "Ascomycota",
        "class": "Eurotiomycetes",
        "order": "Eurotiales",
        "family": "Aspergillaceae",
        "genus": "Aspergillus",
        "species": "Aspergillus_niger",
    }


def test_parses_bold_reference_lineage_with_binomial_species() -> None:
    # BOLD binomial species carries a space and must be kept whole; the extra BOLD ranks
    # (skg__/sp__/sf__/t__/ss__) must be ignored.
    assert parse_header_taxonomy(_BOLD) == {
        "kingdom": "Animalia",
        "phylum": "Arthropoda",
        "class": "Insecta",
        "order": "Lepidoptera",
        "family": "Geometridae",
        "genus": "Arhodia",
        "species": "Arhodia lasiocamparia",
    }


def test_partial_lineage_yields_present_ranks_only() -> None:
    assert parse_header_taxonomy("id k__Metazoa;p__Nematoda") == {
        "kingdom": "Metazoa",
        "phylum": "Nematoda",
    }


def test_header_without_rank_prefixes_is_empty() -> None:
    assert parse_header_taxonomy("GBMIN123-13|Insecta|COI-5P|KX000000") == {}


def test_first_occurrence_wins() -> None:
    assert parse_header_taxonomy("g__Aspergillus;g__Penicillium")["genus"] == "Aspergillus"
