"""Split-planning invariants for the dataset stage.

Targets the membership rules in isolation (per Lidia's PR #1 review): the leakage-safe split
primitives in :mod:`.datasets.splitting` and the ``_compute_splits`` orchestration in
:mod:`.datasets.pipeline`, without running the full pipeline or writing files.
"""

from __future__ import annotations

import pytest

from taxonomy_classifier_mlops.datasets.pipeline import _compute_splits
from taxonomy_classifier_mlops.datasets.splitting import (
    HashGroup,
    LabelledUnit,
    collapse_duplicates,
    split_hash_groups,
    subsample_train,
)
from taxonomy_classifier_mlops.pipelines.contracts import DatasetParams


def _tax(family: str = "Culicidae", genus: str = "Aedes", species: str = "Aedes aegypti"):
    """A full 7-rank taxonomy tuple (kingdom..species) as splitting expects."""
    return ("Animalia", "Arthropoda", "Insecta", "Diptera", family, genus, species)


def _params(**overrides) -> DatasetParams:
    base: dict[str, object] = {
        "marker": "co1",
        "refdb_source": "BOLD",
        "refdb_snapshot": "BOLD@2025-06",
    }
    base.update(overrides)
    return DatasetParams(**base)


# -- collapse_duplicates: duplicate and empty ids -------------------------------


@pytest.mark.unit
def test_collapse_duplicates_collapses_identical_sequences_to_smallest_id() -> None:
    units = [
        LabelledUnit("a2", "hashX", _tax()),
        LabelledUnit("a1", "hashX", _tax()),  # same hash + taxonomy as a2
        LabelledUnit("b1", "hashY", _tax()),
    ]
    groups, conflicts = collapse_duplicates(units, conflict_policy="drop")

    assert conflicts == 0
    by_hash = {g.sequence_hash: g for g in groups}
    assert set(by_hash) == {"hashX", "hashY"}
    assert by_hash["hashX"].representative_id == "a1"  # lexicographically smallest


@pytest.mark.unit
def test_collapse_duplicates_handles_empty_id() -> None:
    units = [
        LabelledUnit("a", "hashX", _tax()),
        LabelledUnit("", "hashX", _tax()),
    ]
    groups, conflicts = collapse_duplicates(units, conflict_policy="drop")

    assert conflicts == 0
    assert len(groups) == 1
    assert groups[0].representative_id == ""  # empty id sorts first, becomes representative


@pytest.mark.unit
def test_collapse_duplicates_counts_and_drops_conflicts() -> None:
    units = [
        LabelledUnit("a1", "hashX", _tax(species="Aedes aegypti")),
        LabelledUnit("a2", "hashX", _tax(species="Aedes albopictus")),
    ]
    groups, conflicts = collapse_duplicates(units, conflict_policy="drop")

    assert conflicts == 1
    assert groups == []  # drop removes the whole conflicting group


@pytest.mark.unit
def test_collapse_duplicates_lca_policy_keeps_common_ancestor() -> None:
    units = [
        LabelledUnit("a1", "hashX", _tax(species="Aedes aegypti")),
        LabelledUnit("a2", "hashX", _tax(species="Aedes albopictus")),
    ]
    groups, conflicts = collapse_duplicates(units, conflict_policy="lca")

    assert conflicts == 1
    assert len(groups) == 1
    # Agreement kept through genus; the divergent species rank is blanked.
    assert groups[0].taxonomy == (
        "Animalia",
        "Arthropoda",
        "Insecta",
        "Diptera",
        "Culicidae",
        "Aedes",
        "",
    )


# -- split_hash_groups: disjointness, completeness, determinism -----------------


def _groups(n: int) -> list[HashGroup]:
    return [HashGroup(f"hash{i:03d}", f"id{i:03d}", _tax()) for i in range(n)]


@pytest.mark.unit
def test_split_hash_groups_disjoint_and_complete() -> None:
    groups = _groups(10)
    train, val, test = split_hash_groups(groups, train_fraction=0.8, val_fraction=0.1, seed=42)

    all_ids = [g.representative_id for g in groups]
    assert set(train) | set(val) | set(test) == set(all_ids)  # complete
    assert len(train) + len(val) + len(test) == len(all_ids)  # no id in two splits
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)


@pytest.mark.unit
def test_split_hash_groups_fraction_cardinality() -> None:
    train, val, test = split_hash_groups(_groups(10), train_fraction=0.8, val_fraction=0.1, seed=7)
    assert (len(train), len(val), len(test)) == (8, 1, 1)


@pytest.mark.unit
def test_split_hash_groups_deterministic_for_fixed_seed() -> None:
    groups = _groups(20)
    first = split_hash_groups(groups, train_fraction=0.7, val_fraction=0.15, seed=123)
    second = split_hash_groups(groups, train_fraction=0.7, val_fraction=0.15, seed=123)
    assert first == second


# -- subsample_train: cardinality and impossible constraints --------------------


@pytest.mark.unit
def test_subsample_train_returns_all_when_target_exceeds_input() -> None:
    ids = [f"id{i}" for i in range(10)]
    strata = {i: "F1" for i in ids}
    assert subsample_train(
        ids, strata, target=100, min_per_family=1, max_per_family=2000, seed=1
    ) == sorted(ids)


@pytest.mark.unit
def test_subsample_train_exact_cardinality_when_constraints_permit() -> None:
    ids = [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)]
    strata = {**{f"a{i}": "F_A" for i in range(5)}, **{f"b{i}": "F_B" for i in range(5)}}
    selected = subsample_train(
        ids, strata, target=6, min_per_family=1, max_per_family=2000, seed=42
    )
    assert len(selected) == 6


@pytest.mark.unit
def test_subsample_train_min_per_family_forces_more_than_target() -> None:
    # Three families of 5; min 3 each guarantees 9 ids, exceeding a target of 4.
    ids = [f"{fam}{i}" for fam in ("a", "b", "c") for i in range(5)]
    strata = {i: i[0] for i in ids}
    selected = subsample_train(
        ids, strata, target=4, min_per_family=3, max_per_family=2000, seed=42
    )
    assert len(selected) == 9
    for fam in ("a", "b", "c"):
        assert sum(1 for s in selected if s.startswith(fam)) == 3


@pytest.mark.unit
def test_subsample_train_max_per_family_makes_target_unreachable() -> None:
    # Two families of 5; a cap of 2 each allows at most 4, below a target of 9.
    ids = [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)]
    strata = {**{f"a{i}": "F_A" for i in range(5)}, **{f"b{i}": "F_B" for i in range(5)}}
    selected = subsample_train(ids, strata, target=9, min_per_family=0, max_per_family=2, seed=42)
    assert len(selected) == 4
    for fam in ("a", "b"):
        assert sum(1 for s in selected if s.startswith(fam)) == 2


@pytest.mark.unit
def test_subsample_train_deterministic_for_fixed_seed() -> None:
    ids = [f"a{i}" for i in range(20)] + [f"b{i}" for i in range(20)]
    strata = {**{f"a{i}": "F_A" for i in range(20)}, **{f"b{i}": "F_B" for i in range(20)}}
    kwargs = dict(target=15, min_per_family=2, max_per_family=10, seed=99)
    assert subsample_train(ids, strata, **kwargs) == subsample_train(ids, strata, **kwargs)


# -- _compute_splits: end-to-end membership invariants --------------------------


def _units_with_one_duplicate_sequence() -> list[LabelledUnit]:
    # a1/a2 share a sequence hash (a duplicate); the rest are unique.
    return [
        LabelledUnit("a1", "hashA", _tax()),
        LabelledUnit("a2", "hashA", _tax()),
        LabelledUnit("b1", "hashB", _tax()),
        LabelledUnit("c1", "hashC", _tax()),
        LabelledUnit("d1", "hashD", _tax()),
        LabelledUnit("e1", "hashE", _tax()),
    ]


@pytest.mark.unit
def test_compute_splits_disjoint_and_complete_assignment() -> None:
    units = _units_with_one_duplicate_sequence()
    result = _compute_splits(units, _params())

    assigned = result.train_ids + result.val_ids + result.test_ids
    all_ids = {u.id for u in units}
    assert set(assigned) == all_ids  # every eligible record assigned
    assert len(assigned) == len(all_ids)  # exactly once (disjoint splits)
    assert result.unique_hashes == 5


@pytest.mark.unit
def test_compute_splits_duplicate_sequence_members_stay_in_one_split() -> None:
    units = _units_with_one_duplicate_sequence()
    result = _compute_splits(units, _params())

    splits = {
        "train": set(result.train_ids),
        "val": set(result.val_ids),
        "test": set(result.test_ids),
    }
    holding_a1 = [name for name, ids in splits.items() if "a1" in ids]
    assert len(holding_a1) == 1  # a1 lives in exactly one split
    assert "a2" in splits[holding_a1[0]]  # its duplicate rides along, never straddles


@pytest.mark.unit
def test_compute_splits_deterministic_for_fixed_seed() -> None:
    units = _units_with_one_duplicate_sequence()
    first = _compute_splits(units, _params(split_seed=7))
    second = _compute_splits(units, _params(split_seed=7))
    assert (first.train_ids, first.val_ids, first.test_ids) == (
        second.train_ids,
        second.val_ids,
        second.test_ids,
    )
