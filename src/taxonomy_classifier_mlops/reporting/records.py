"""Record-level comparison analyses over ``model_evaluation_records.jsonl``.

Phase 3 of ``docs/design/model_data_comparison_report.md``: the per-record evaluation stream
(one object per matched prediction, ``{"id", "levels": {rank: {"correct", "known", ...}}}``)
enables auditable, per-rank analyses that the aggregate report cannot express — notably
known-masked accuracy and per-id change between two model versions on their shared cohort.

Records are held in a compact ``id -> rank -> (known, correct)`` form. At very large scale this
is memory-bound in the number of matched records; the comparison view targets a handful of runs.
"""

from __future__ import annotations

import json
from pathlib import Path

RECORD_FILE_DEFAULT = "model_evaluation_records.jsonl"

# id -> rank -> (known, correct)
RunRecords = dict[str, dict[str, tuple[bool, bool]]]


def load_run_records(path: Path) -> RunRecords:
    """Read a ``model_evaluation_records.jsonl`` into ``id -> rank -> (known, correct)``."""
    records: RunRecords = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            levels = row.get("levels", {})
            records[row["id"]] = {
                rank: (bool(cell.get("known")), bool(cell.get("correct")))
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
            if cell is None:
                continue
            known, correct = cell
            if known:
                n_known += 1
                if correct:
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
            base_known, base_correct = base_cell
            other_known, other_correct = other_cell
            if not (base_known and other_known):
                continue
            counts["n_shared"] += 1
            if base_correct and other_correct:
                counts["both_correct"] += 1
            elif not base_correct and other_correct:
                counts["fixed"] += 1
            elif base_correct and not other_correct:
                counts["regressed"] += 1
            else:
                counts["both_wrong"] += 1
        if counts["n_shared"]:
            result[rank] = counts
    return result
