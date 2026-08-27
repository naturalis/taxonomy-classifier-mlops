"""Parse taxonomy encoded in FASTA headers into per-rank labels.

Some reference databases carry the full lineage inline in the header using the
``rank__value`` convention. Both UNITE and BOLD reference FASTAs use it, for example:

- UNITE: ``>UNITE|MF579428|SH1.10FU k__Fungi;p__Ascomycota;...;g__Aspergillus;s__A_niger``
- BOLD:  ``>BOLD|AANIC003-10|COI-5P k__Animalia;...;g__Arhodia;s__Arhodia lasiocamparia``

Only the seven canonical ranks (``k p c o f g s``) are extracted; extra BOLD ranks such as
``skg__`` (subkingdom), ``sf__`` (subfamily), ``t__`` (tribe), or ``ss__`` (subspecies) are
ignored. Headers that do not use the convention (for example unlabelled query reads) yield
an empty mapping.
"""

from __future__ import annotations

import re

# Single-letter rank prefix -> canonical rank name.
_RANK_PREFIX: dict[str, str] = {
    "k": "kingdom",
    "p": "phylum",
    "c": "class",
    "o": "order",
    "f": "family",
    "g": "genus",
    "s": "species",
}

# Ranks emitted by the dataset stage, coarse-to-fine.
TAXONOMY_RANKS: tuple[str, ...] = (
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
)

# ``x__value`` tokens. The value runs until the next ';' or '|' so binomial species with a
# space (BOLD, ``s__Arhodia lasiocamparia``) are kept whole; a lone rank letter must be
# directly followed by ``__`` so compound BOLD ranks (skg__, sf__, ss__) do not match.
_TAX_TOKEN_RE = re.compile(r"(?i)\b([kpcofgs])__([^;|]+)")


def parse_header_taxonomy(header: str) -> dict[str, str]:
    """Return ``{rank: value}`` parsed from a ``rank__value`` header, or ``{}`` if none.

    The first occurrence of each rank wins. Values keep their original text (for example
    ``Subanguina_sp``); placeholder normalization is applied later by the taxonomy cleaner.
    """
    result: dict[str, str] = {}
    for prefix, value in _TAX_TOKEN_RE.findall(header or ""):
        rank = _RANK_PREFIX[prefix.lower()]
        if rank not in result:
            result[rank] = value.strip()
    return result
