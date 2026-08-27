"""Canonical sequence-record id parsing shared across pipeline stages.

Sequence headers arrive in several shapes: a bare id (``rec1``), a whitespace-annotated
FASTA header (``rec1 marker=CO1``), or a database-compound id (``BOLD|rec1|COI-5P``). The
dataset, training, and inference stages must all derive the *same* stable id so that
curated records, split id files, and taxonomy rows join correctly. That single definition
lives here so the stages cannot drift apart.
"""

from __future__ import annotations


def parse_record_id(raw: str) -> str:
    """Return the stable record id from a raw header or compound id.

    Takes the first whitespace-delimited token, then, for pipe-compound ids of the form
    ``prefix|id|...``, returns the middle ``id`` field; otherwise the token is returned
    unchanged. The function is idempotent: re-parsing an already-parsed id is a no-op.
    """
    stripped = str(raw).strip()
    if not stripped:
        return ""
    token = stripped.split(maxsplit=1)[0]
    parts = token.split("|")
    return parts[1] if len(parts) >= 2 else token
