"""Curated-table writers (TSV and Parquet) for the dataset stage.

Both formats support a bounded-memory *streaming* write via :class:`CuratedTableWriter`,
so a full BOLD-scale build never holds the whole table in memory (CO1 scale-up plan,
two-pass architecture). Parquet support uses a lazily imported ``pyarrow`` so the dataset
package stays importable without heavy optional dependencies when only TSV is requested;
Parquet rows are buffered into row-group batches and flushed through a single
``pyarrow.parquet.ParquetWriter``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

# Parquet row-group batch size: rows are buffered up to this count, flushed as one row
# group, then released, so peak writer memory is O(batch) rather than O(table).
DEFAULT_PARQUET_BATCH_ROWS = 50_000


class CuratedTableWriter:
    """Streaming curated-table writer (TSV via stdlib, Parquet via batched pyarrow).

    Use as a context manager and call :meth:`write_row` per record. The header line (TSV)
    or Parquet schema is written on ``__enter__`` so an empty input still yields a valid
    file. Row cells must not contain tab or newline characters (the dataset stage supplies
    normalized sequences and header-derived labels, which satisfy this).
    """

    def __init__(
        self,
        header: Sequence[str],
        path: Path,
        output_format: str,
        batch_rows: int = DEFAULT_PARQUET_BATCH_ROWS,
    ) -> None:
        if output_format not in ("tsv", "parquet"):  # pragma: no cover - contract-guarded
            raise ValueError(f"unknown output_format: {output_format!r}")
        self._header = list(header)
        self._path = Path(path)
        self._format = output_format
        self._batch_rows = batch_rows
        self._tsv_handle: Any = None
        self._pq_writer: Any = None
        self._pa: Any = None
        self._schema: Any = None
        self._batch: list[list[str]] = []

    def __enter__(self) -> CuratedTableWriter:
        if self._format == "tsv":
            self._tsv_handle = self._path.open("w", encoding="utf-8")
            self._tsv_handle.write("\t".join(self._header) + "\n")
        else:
            import pyarrow as pa  # lazy: heavy optional dependency
            import pyarrow.parquet as pq

            self._pa = pa
            self._schema = pa.schema([(name, pa.string()) for name in self._header])
            self._pq_writer = pq.ParquetWriter(str(self._path), self._schema)
        return self

    def write_row(self, row: Sequence[str]) -> None:
        """Write one row (one string cell per header column)."""
        if self._format == "tsv":
            assert self._tsv_handle is not None
            self._tsv_handle.write("\t".join(row) + "\n")
        else:
            self._batch.append(list(row))
            if len(self._batch) >= self._batch_rows:
                self._flush_batch()

    def _flush_batch(self) -> None:
        if not self._batch or self._pa is None:
            return
        pa = self._pa
        columns = [
            pa.array([row[index] for row in self._batch], type=pa.string())
            for index in range(len(self._header))
        ]
        table = pa.Table.from_arrays(columns, schema=self._schema)
        assert self._pq_writer is not None
        self._pq_writer.write_table(table)
        self._batch.clear()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._format == "tsv":
            if self._tsv_handle is not None:
                self._tsv_handle.close()
        else:
            self._flush_batch()
            if self._pq_writer is not None:
                self._pq_writer.close()


def write_curated_table(
    header: Sequence[str],
    rows: list[list[str]],
    path: Path,
    output_format: str,
) -> None:
    """Write already-materialized ``rows`` with ``header`` to ``path`` in ``output_format``.

    Thin convenience wrapper over :class:`CuratedTableWriter` for callers that already hold
    the full table in memory; large runs should stream rows through the writer instead.
    """
    with CuratedTableWriter(header, path, output_format) as writer:
        for row in rows:
            writer.write_row(row)
