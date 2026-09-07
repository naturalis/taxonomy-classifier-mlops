"""Record-level comparison analyses over ``model_evaluation_records.jsonl``.

Phase 3 of ``docs/design/model_data_comparison_report.md``: the per-record evaluation stream
(one object per matched prediction, ``{"id", "levels": {rank: {"correct", "known", ...}}}``)
enables auditable, per-rank analyses that the aggregate report cannot express — notably
known-masked accuracy and per-id change between two model versions on their shared cohort.

Records are held as ``id -> rank -> Cell`` (known, correct, confidence). At very large scale this
is memory-bound in the number of matched records; the comparison view targets a handful of runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

RECORD_FILE_DEFAULT = "model_evaluation_records.jsonl"

# Reliability-diagram bin edges (deciles), matching the confidence-binning metric's default.
CALIBRATION_EDGES = [i / 10 for i in range(11)]


class Cell(NamedTuple):
    """One record's outcome at one rank."""

    known: bool
    correct: bool
    confidence: float | None


# id -> rank -> Cell
RunRecords = dict[str, dict[str, Cell]]


def _as_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def load_run_records(path: Path) -> RunRecords:
    """Read a ``model_evaluation_records.jsonl`` into ``id -> rank -> Cell``."""
    records: RunRecords = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            levels = row.get("levels", {})
            records[row["id"]] = {
                rank: Cell(
                    bool(cell.get("known")),
                    bool(cell.get("correct")),
                    _as_float(cell.get("confidence")),
                )
                for rank, cell in levels.items()
            }
    return records


def per_rank_known_accuracy(records: RunRecords, ranks: list[str]) -> dict[str, dict[str, float]]:
    """Known-masked accuracy per rank: correct / known, over records where the rank is known.

    Ranks with no known truths are omitted (their accuracy is undefined, not zero).
    """
    result: dict[str, dict[str, float]] = {}
    for rank in ranks:
        n_known = 0
        n_correct = 0
        for levels in records.values():
            cell = levels.get(rank)
            if cell is None or not cell.known:
                continue
            n_known += 1
            if cell.correct:
                n_correct += 1
        if n_known:
            result[rank] = {
                "n_known": n_known,
                "n_correct": n_correct,
                "accuracy": n_correct / n_known,
            }
    return result


def pairwise_change(
    base: RunRecords, other: RunRecords, ranks: list[str]
) -> dict[str, dict[str, int]]:
    """Per-rank change between two runs on ids known in both.

    ``fixed`` = base wrong, other correct; ``regressed`` = base correct, other wrong. Ranks with
    no shared known ids are omitted.
    """
    result: dict[str, dict[str, int]] = {}
    shared = set(base) & set(other)
    for rank in ranks:
        counts = {"n_shared": 0, "fixed": 0, "regressed": 0, "both_correct": 0, "both_wrong": 0}
        for record_id in shared:
            base_cell = base[record_id].get(rank)
            other_cell = other[record_id].get(rank)
            if base_cell is None or other_cell is None:
                continue
            base_cell = base[record_id].get(rank)
            other_cell = other[record_id].get(rank)
            if base_cell is None or other_cell is None:
                continue
            if not (base_cell.known and other_cell.known):
                continue
            counts["n_shared"] += 1
            if base_cell.correct and other_cell.correct:
                counts["both_correct"] += 1
            elif not base_cell.correct and other_cell.correct:
                counts["fixed"] += 1
            elif base_cell.correct and not other_cell.correct:
                counts["regressed"] += 1
            else:
                counts["both_wrong"] += 1
        if counts["n_shared"]:
            result[rank] = counts
    return result


def calibration_curve(
    records: RunRecords, rank: str, bin_edges: list[float]
) -> list[dict[str, float | int | None]]:
    """Reliability diagram at ``rank``: per confidence bin, accuracy over known predictions.

    Only known records with a confidence value contribute. A bin's ``accuracy`` is ``None`` when it
    holds no such records. The top edge is inclusive so confidence 1.0 lands in the last bin.
    """
    points = [
        (cell.confidence, cell.correct)
        for levels in records.values()
        if (cell := levels.get(rank)) is not None and cell.known and cell.confidence is not None
    ]
    bins: list[dict[str, float | int | None]] = []
    n_edges = len(bin_edges)
    for i in range(n_edges - 1):
        lo = bin_edges[i]
        hi = bin_edges[i + 1]
        is_last = i == n_edges - 2
        selected = [
            correct for conf, correct in points if (lo <= conf < hi) or (is_last and conf == hi)
        ]
        n = len(selected)
        bins.append(
            {
                "lo": lo,
                "hi": hi,
                "mid": (lo + hi) / 2,
                "n": n,
                "accuracy": (sum(1 for c in selected if c) / n) if n else None,
            }
        )
    return bins
