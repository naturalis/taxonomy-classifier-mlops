"""Marker identification and filtering for the dataset stage.

Reference and query FASTA files can mix loci. The dataset stage filters records to a
single target marker (for example ``co1`` for BOLD, ``its`` for UNITE) so a run trains on
one locus. A record's marker is read from its FASTA header when present; headers that do
not name a marker (for example UNITE, which is ITS by construction) are treated as
indeterminate and kept.
"""

from __future__ import annotations

import re

# Normalized marker -> header tokens (lower-case, split on non-alphanumerics) that name it.
_MARKER_TOKENS: dict[str, frozenset[str]] = {
    "co1": frozenset({"co1", "coi", "cox1", "coi5p"}),
    "its": frozenset({"its", "its1", "its2"}),
    "16s": frozenset({"16s"}),
    "18s": frozenset({"18s"}),
}
_TOKEN_TO_MARKER = {token: marker for marker, tokens in _MARKER_TOKENS.items() for token in tokens}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_marker(marker: str) -> str:
    """Return the canonical marker key, resolving aliases (``COI-5P`` -> ``co1``).

    Unknown markers are returned lower-cased and stripped so callers can still compare them.
    """
    raw = (marker or "").strip().lower()
    for token in _TOKEN_RE.findall(raw):
        canonical = _TOKEN_TO_MARKER.get(token)
        if canonical is not None:
            return canonical
    return raw


def header_marker(header: str) -> str | None:
    """Return the normalized marker named in a FASTA header, or ``None`` if indeterminate."""
    for token in _TOKEN_RE.findall((header or "").lower()):
        marker = _TOKEN_TO_MARKER.get(token)
        if marker is not None:
            return marker
    return None


def matches_marker(header: str, marker: str, keep_indeterminate: bool = True) -> bool:
    """Return ``True`` if a record's header marker matches ``marker``.

    Headers that do not name any known marker are indeterminate; they are kept when
    ``keep_indeterminate`` is ``True`` (the default), which single-marker sources such as
    UNITE require because their headers omit the locus. A header that positively names a
    different marker is dropped.
    """
    found = header_marker(header)
    if found is None:
        return keep_indeterminate
    return found == normalize_marker(marker)
