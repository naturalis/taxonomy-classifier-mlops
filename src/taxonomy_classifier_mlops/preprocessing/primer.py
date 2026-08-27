"""Primer matching for alignment-/primer-aware cropping.

Amplicon reads begin with a forward primer and end with the reverse complement of the
reverse primer. Primer-aware cropping locates those anchors and trims to the region
between them, so the retained span is the same biological locus across reads (unlike a
fixed index slice). Matching is IUPAC-degenerate (``W`` matches ``A``/``T``, ``N`` matches
any base) and tolerates a bounded number of mismatches.
"""

from __future__ import annotations

# IUPAC code -> the concrete read bases it matches.
_IUPAC: dict[str, frozenset[str]] = {
    "A": frozenset("A"),
    "C": frozenset("C"),
    "G": frozenset("G"),
    "T": frozenset("T"),
    "R": frozenset("AG"),
    "Y": frozenset("CT"),
    "S": frozenset("GC"),
    "W": frozenset("AT"),
    "K": frozenset("GT"),
    "M": frozenset("AC"),
    "B": frozenset("CGT"),
    "D": frozenset("AGT"),
    "H": frozenset("ACT"),
    "V": frozenset("ACG"),
    "N": frozenset("ACGT"),
}

# IUPAC complement (for reverse-complementing the reverse primer).
_COMPLEMENT: dict[str, str] = {
    "A": "T",
    "T": "A",
    "G": "C",
    "C": "G",
    "R": "Y",
    "Y": "R",
    "S": "S",
    "W": "W",
    "K": "M",
    "M": "K",
    "B": "V",
    "V": "B",
    "D": "H",
    "H": "D",
    "N": "N",
}


def reverse_complement(primer: str) -> str:
    """Return the reverse complement of an IUPAC primer (upper-cased)."""
    upper = primer.strip().upper()
    try:
        return "".join(_COMPLEMENT[base] for base in reversed(upper))
    except KeyError as exc:  # pragma: no cover - guarded by the config validator
        raise ValueError(f"primer has non-IUPAC base: {exc.args[0]!r}") from None


def find_primer(sequence: str, primer: str, max_mismatches: int = 0, start: int = 0) -> int | None:
    """Return the start index of the first primer match at or after ``start``, else ``None``.

    A window matches when at most ``max_mismatches`` positions disagree, where agreement is
    IUPAC-degenerate (the read base must be in the primer code's allowed set).
    """
    codes = [_IUPAC.get(base) for base in primer.strip().upper()]
    if not codes:
        return None
    if any(code is None for code in codes):
        raise ValueError(f"primer has non-IUPAC base: {primer!r}")
    plen = len(codes)
    last = len(sequence) - plen
    for offset in range(max(start, 0), last + 1):
        mismatches = 0
        for pos, code in enumerate(codes):
            if sequence[offset + pos] not in code:  # type: ignore[operator]
                mismatches += 1
                if mismatches > max_mismatches:
                    break
        else:
            return offset
    return None
