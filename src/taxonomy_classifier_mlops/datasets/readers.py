"""Streaming FASTA readers and deterministic source resolution for the dataset stage.

Replaces the previous whole-file ``read_text()`` reader (which cannot handle a
reference-scale FASTA) with a line-by-line streaming iterator, and resolves the
``raw`` input into concrete FASTA sources with a strict, non-recursive precedence:

1. ``raw`` is a file: that file.
2. ``raw`` is a directory with top-level FASTA files: those files, sorted by name.
3. ``raw`` is a directory with a top-level ``.zip``: FASTA members of the archive,
   sorted by member name.

``.fasta``/``.fa`` and their ``.gz`` variants are supported. macOS AppleDouble junk
(``__MACOSX/`` paths and ``._``-prefixed basenames) and FASTA files nested in
subdirectories are excluded and returned separately so a run can record in its
manifest exactly what was and was not ingested (P0 of the CO1 scale-up plan).
"""

from __future__ import annotations

import csv
import gzip
import io
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from ..preprocessing import SequenceRecord, parse_record_id

_FASTA_SUFFIXES = (".fasta", ".fa")


def _basename(name: str) -> str:
    """Return the final path component of a slash-delimited name (zip members use '/')."""
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def _is_appledouble(name: str) -> bool:
    """Return ``True`` for macOS AppleDouble resource-fork entries."""
    return "__MACOSX/" in name.replace("\\", "/") or _basename(name).startswith("._")


def _is_gzip_name(name: str) -> bool:
    return name.lower().endswith(".gz")


def _is_fasta_name(name: str) -> bool:
    """Return ``True`` for FASTA (or gzipped FASTA) names, excluding AppleDouble junk."""
    if _is_appledouble(name):
        return False
    low = _basename(name).lower()
    if low.endswith(".fasta.gz") or low.endswith(".fa.gz"):
        return True
    return low.endswith(_FASTA_SUFFIXES)


@dataclass(frozen=True)
class FastaSource:
    """A resolved FASTA source: a filesystem file or a member inside a zip archive."""

    name: str
    kind: str  # "file" | "zip-member"
    path: Path
    member: str | None = None
    gzipped: bool = False


def _file_source(path: Path) -> FastaSource:
    return FastaSource(name=path.name, kind="file", path=path, gzipped=_is_gzip_name(path.name))


@contextmanager
def open_text_stream(source: FastaSource) -> Iterator[TextIO]:
    """Yield a decoded text stream for a resolved source without extracting to disk."""
    if source.kind == "file":
        if source.gzipped:
            with gzip.open(source.path, "rt", encoding="utf-8", errors="replace") as handle:
                yield handle
        else:
            with source.path.open("r", encoding="utf-8", errors="replace") as handle:
                yield handle
    elif source.kind == "zip-member":
        assert source.member is not None
        with zipfile.ZipFile(source.path) as archive, archive.open(source.member) as raw:
            if source.gzipped:
                with gzip.open(raw, "rt", encoding="utf-8", errors="replace") as handle:
                    yield handle
            else:
                with io.TextIOWrapper(raw, encoding="utf-8", errors="replace") as handle:
                    yield handle
    else:  # pragma: no cover - guarded by construction
        raise ValueError(f"unknown FASTA source kind: {source.kind!r}")


def resolve_fasta_sources(raw: Path) -> tuple[list[FastaSource], list[str]]:
    """Resolve ``raw`` to ordered FASTA sources plus a list of excluded candidates.

    Returns ``(sources, excluded)``. ``excluded`` lists FASTA-looking entries that were
    deliberately skipped (subdirectory members, AppleDouble junk) so the caller can record
    them in the manifest. Raises ``FileNotFoundError`` when nothing matches.
    """
    raw = Path(raw)
    if raw.is_file():
        return [_file_source(raw)], []
    if not raw.is_dir():
        raise FileNotFoundError(f"raw path does not exist: {raw}")

    excluded: list[str] = []

    # Subdirectory FASTAs are out of scope (non-recursive); record the immediate children for
    # audit. We deliberately scan one level only -- a recursive walk would sort and materialise
    # entire subtrees just to populate an audit-only list.
    for sub in sorted(p for p in raw.iterdir() if p.is_dir()):
        for nested in sorted(p for p in sub.iterdir() if p.is_file()):
            if _is_fasta_name(nested.name):
                excluded.append(str(nested.relative_to(raw)).replace("\\", "/"))

    # 1. Top-level FASTA files, sorted deterministically.
    top_files = sorted(p for p in raw.iterdir() if p.is_file() and _is_fasta_name(p.name))
    if top_files:
        return [_file_source(p) for p in top_files], excluded

    # 2. Top-level zip archives; take FASTA members that live at the archive root.
    for archive_path in sorted(
        p for p in raw.iterdir() if p.is_file() and p.suffix.lower() == ".zip"
    ):
        with zipfile.ZipFile(archive_path) as archive:
            members = sorted(archive.namelist())
        sources: list[FastaSource] = []
        for member in members:
            if _is_appledouble(member):
                if (
                    _basename(member)
                    .lower()
                    .replace("._", "", 1)
                    .endswith((".fasta", ".fa", ".fasta.gz", ".fa.gz"))
                ):
                    excluded.append(f"{archive_path.name}:{member}")
                continue
            if "/" in member.strip("/"):
                if _is_fasta_name(member):
                    excluded.append(f"{archive_path.name}:{member}")
                continue
            if _is_fasta_name(member):
                sources.append(
                    FastaSource(
                        name=f"{archive_path.name}:{member}",
                        kind="zip-member",
                        path=archive_path,
                        member=member,
                        gzipped=_is_gzip_name(member),
                    )
                )
        if sources:
            return sources, excluded

    raise FileNotFoundError(
        f"no FASTA source found under {raw}: expected a top-level *.fasta/*.fa "
        "file or a *.zip containing FASTA members at its root"
    )


def _iter_stream(handle: TextIO) -> Iterator[SequenceRecord]:
    record_id: str | None = None
    header: str | None = None
    seq_parts: list[str] = []
    for raw_line in handle:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if record_id is not None:
                yield SequenceRecord(id=record_id, sequence="".join(seq_parts), header=header)
            header = line[1:]
            record_id = parse_record_id(header)
            seq_parts = []
        else:
            seq_parts.append(line)
    if record_id is not None:
        yield SequenceRecord(id=record_id, sequence="".join(seq_parts), header=header)


def iter_fasta_records(sources: Iterable[FastaSource]) -> Iterator[SequenceRecord]:
    """Stream ``SequenceRecord`` objects across resolved sources, one at a time.

    Memory use is O(1) in the number of records: each source is read line by line and
    records are yielded as their headers close, never accumulated into a list.
    """
    for source in sources:
        with open_text_stream(source) as handle:
            yield from _iter_stream(handle)


def iter_tabular_rows(path: Path) -> Iterator[dict[str, str]]:
    """Stream rows of a delimited (``.tsv``/``.csv``) or ``.parquet`` table as string dicts.

    Delimited files are read line by line (bounded memory); ``.parquet`` is materialised via
    pandas, imported lazily so the dependency is only required for that format.
    """
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pandas as pd

        frame = pd.read_parquet(path).astype("string").fillna("")
        for row in frame.to_dict(orient="records"):
            yield {str(key): str(value) for key, value in row.items()}
        return
    delimiter = "," if suffix == ".csv" else "\t"
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            yield {key: (value or "") for key, value in row.items() if key is not None}


# Tabular id-column aliases. Ground-truth LCA tables carry a ``#Query`` header (normalised to
# ``query``); curated and query tables use ``id``. Canonicalising here lets every tabular mode
# agree on where the id lives instead of each caller re-implementing header handling.
_ID_ALIASES: tuple[str, ...] = ("id", "query")


def normalize_header_key(key: str) -> str:
    """Canonicalise a tabular column name: lowercased, without a leading ``#`` or spaces."""
    return key.lower().lstrip("#").strip()


def normalize_tabular_row(row: Mapping[str, str]) -> dict[str, str]:
    """Re-key ``row`` to canonical column names and unify the id column under ``"id"``.

    Keys are canonicalised with :func:`normalize_header_key`; when no ``id`` column is present
    the value is taken from the first matching alias (``query``), so a ``#Query`` table reads
    the same as an ``id`` table.
    """
    normalized = {normalize_header_key(key): value for key, value in row.items()}
    if not normalized.get("id"):
        for alias in _ID_ALIASES:
            if normalized.get(alias):
                normalized["id"] = normalized[alias]
                break
    return normalized


def iter_tabular_sequence_records(
    path: str | Path, *, id_col: str = "id", sequence_col: str = "sequence"
) -> Iterator[SequenceRecord]:
    """Yield ``SequenceRecord`` from a tabular ``id``/``sequence`` file (query-mode input).

    Headers are normalised with :func:`normalize_tabular_row` first, so a ``#Query`` column
    (LCA-style tables) resolves to ``id``. The id column is normalised with ``parse_record_id``
    so ids line up with the FASTA-derived reference ids; ``header`` stays unset because query
    records are not marker-filtered.
    """
    for row in iter_tabular_rows(Path(path)):
        normalized = normalize_tabular_row(row)
        raw_id = (normalized.get(id_col) or "").strip()
        sequence = (normalized.get(sequence_col) or "").strip()
        yield SequenceRecord(id=parse_record_id(raw_id) if raw_id else raw_id, sequence=sequence)
