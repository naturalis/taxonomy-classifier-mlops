"""Leakage-safe hash grouping and stratified splitting for the dataset stage (P1).

Pure standard library (no ``pandas`` or ``sklearn``) so importing the dataset package
stays cheap. The stage deduplicates records by normalized-sequence hash, resolves
taxonomy conflicts among identical sequences by a configured policy, and partitions the
resulting hash groups into train/val/test, optionally stratified by a taxonomic rank.

Splitting on hash *groups* (rather than record ids) is the leakage fix: identical
sequences can never straddle two splits. See the CO1 dataset scale-up plan (P1).
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass

UNKNOWN_STRATUM = "__UNKNOWN__"
RARE_STRATUM = "__RARE__"

ConflictPolicy = str  # "drop" | "lca" | "first_sorted"


def compute_sequence_hash(sequence: str) -> str:
    """Return the SHA-256 hex digest of a sequence (already normalized by the transform)."""
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class LabelledUnit:
    """One curated record reduced to what splitting needs: id, hash, coarse-to-fine labels.

    ``slots=True`` keeps the compact sidecar small: at BOLD CO1 scale (~19M records) the
    per-instance ``__dict__`` overhead would otherwise dominate memory.
    """

    id: str
    sequence_hash: str
    taxonomy: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HashGroup:
    """A deduplicated group: one representative id and resolved taxonomy for a unique hash."""

    sequence_hash: str
    representative_id: str
    taxonomy: tuple[str, ...]


def _lca(taxonomies: list[tuple[str, ...]]) -> tuple[str, ...]:
    """Per-rank lowest common ancestor: keep a rank while all agree and are set, else blank."""
    if not taxonomies:
        return ()
    width = len(taxonomies[0])
    out: list[str] = []
    diverged = False
    for i in range(width):
        values = {t[i] for t in taxonomies}
        if diverged or len(values) != 1 or "" in values:
            out.append("")
            diverged = True
        else:
            out.append(next(iter(values)))
    return tuple(out)


def collapse_duplicates(
    units: list[LabelledUnit], conflict_policy: ConflictPolicy = "drop"
) -> tuple[list[HashGroup], int]:
    """Collapse units sharing a sequence hash to one representative; return (groups, conflicts).

    The representative id is the lexicographically smallest id in the group. Conflicts
    (same hash, differing taxonomy) are resolved per ``conflict_policy``: ``drop`` removes
    the whole group, ``lca`` keeps the per-rank common ancestor, ``first_sorted`` keeps the
    representative's own taxonomy. Groups are returned sorted by hash for determinism.
    """
    by_hash: dict[str, list[LabelledUnit]] = defaultdict(list)
    for unit in units:
        by_hash[unit.sequence_hash].append(unit)

    groups: list[HashGroup] = []
    conflicts = 0
    for digest in sorted(by_hash):
        members = sorted(by_hash[digest], key=lambda u: u.id)
        representative = members[0]
        distinct_taxa = {member.taxonomy for member in members}
        if len(distinct_taxa) == 1:
            groups.append(HashGroup(digest, representative.id, representative.taxonomy))
            continue
        conflicts += 1
        if conflict_policy == "drop":
            continue
        if conflict_policy == "lca":
            resolved = _lca([member.taxonomy for member in members])
            groups.append(HashGroup(digest, representative.id, resolved))
        elif conflict_policy == "first_sorted":
            groups.append(HashGroup(digest, representative.id, representative.taxonomy))
        else:  # pragma: no cover - guarded by the contract validator
            raise ValueError(f"unknown conflict_policy: {conflict_policy!r}")
    return groups, conflicts


def _stratum(group: HashGroup, rank_index: int) -> str:
    value = group.taxonomy[rank_index] if 0 <= rank_index < len(group.taxonomy) else ""
    return value if value else UNKNOWN_STRATUM


def split_hash_groups(
    groups: list[HashGroup],
    *,
    train_fraction: float,
    val_fraction: float,
    seed: int,
    stratify: bool = False,
    stratify_rank_index: int = -1,
    min_stratum_size: int = 2,
) -> tuple[list[str], list[str], list[str]]:
    """Partition hash groups into train/val/test id lists.

    When ``stratify`` is false the representative ids are shuffled and sliced by the
    fractions. When true, groups are bucketed by the stratification rank (empty label ->
    ``__UNKNOWN__``; buckets below ``min_stratum_size`` -> ``__RARE__``) and each bucket is
    split by the same fractions, so every stratum appears proportionally in all splits.
    Deterministic under a fixed ``seed``.
    """
    rng = random.Random(seed)  # nosec B311 - deterministic partition, not security-sensitive

    def _slice(ids: list[str]) -> tuple[list[str], list[str], list[str]]:
        shuffled = sorted(ids)
        rng.shuffle(shuffled)
        total = len(shuffled)
        n_train = int(total * train_fraction)
        n_val = int(total * val_fraction)
        return (
            shuffled[:n_train],
            shuffled[n_train : n_train + n_val],
            shuffled[n_train + n_val :],
        )

    if not stratify:
        return _slice([group.representative_id for group in groups])

    buckets: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        buckets[_stratum(group, stratify_rank_index)].append(group.representative_id)

    merged: dict[str, list[str]] = defaultdict(list)
    for stratum, ids in buckets.items():
        key = stratum if len(ids) >= min_stratum_size else RARE_STRATUM
        merged[key].extend(ids)

    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for stratum in sorted(merged):
        split_train, split_val, split_test = _slice(merged[stratum])
        train.extend(split_train)
        val.extend(split_val)
        test.extend(split_test)
    return train, val, test


def subsample_train(
    train_ids: list[str],
    id_to_stratum: dict[str, str],
    *,
    target: int,
    min_per_family: int,
    max_per_family: int,
    seed: int,
) -> list[str]:
    """Stratum-preserving stratified subsample of ``train_ids`` toward ``target``.

    Strata are defined by ``id_to_stratum`` (the caller's ``subsample_stratify_rank``,
    ``family`` by default). The ``min_per_family`` / ``max_per_family`` arguments are
    per-stratum floors and caps; the ``family`` names are legacy and apply to whatever
    rank is stratified on. Phase 1 guarantees up to ``min_per_family`` ids per stratum;
    phase 2 fills the remaining budget proportionally with a ``max_per_family`` cap. Ids
    with no stratum label are grouped under ``__UNKNOWN__``. Deterministic under ``seed``;
    returns a sorted id list. A ``target`` at or above the input size returns all ids.
    """
    if target >= len(train_ids):
        return sorted(train_ids)

    rng = random.Random(seed)  # nosec B311 - deterministic subsample, not security-sensitive
    by_family: dict[str, list[str]] = defaultdict(list)
    for train_id in train_ids:
        by_family[id_to_stratum.get(train_id) or UNKNOWN_STRATUM].append(train_id)

    selected: set[str] = set()
    for ids in by_family.values():
        pool = sorted(ids)
        rng.shuffle(pool)
        selected.update(pool[: min(len(pool), min_per_family)])

    budget = target - len(selected)
    if budget > 0:
        available: dict[str, list[str]] = {}
        for family, ids in by_family.items():
            already = sum(1 for train_id in ids if train_id in selected)
            remaining = [train_id for train_id in sorted(ids) if train_id not in selected]
            cap_room = max(0, max_per_family - already)
            available[family] = remaining[:cap_room]
        total_available = sum(len(ids) for ids in available.values())
        if total_available <= budget:
            for ids in available.values():
                selected.update(ids)
        else:
            for family in sorted(available):
                ids = available[family]
                if not ids:
                    continue
                n_take = min(int(round(len(ids) / total_available * budget)), len(ids))
                if n_take > 0:
                    pool = list(ids)
                    rng.shuffle(pool)
                    selected.update(pool[:n_take])
    return sorted(selected)
