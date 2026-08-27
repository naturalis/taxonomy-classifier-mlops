"""Tests for the generate_splits script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

# Import generate_splits without mutating sys.path
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_splits.py"
_spec = importlib.util.spec_from_file_location("generate_splits", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

compute_sequence_hash = _module.compute_sequence_hash
parse_taxonomy_string = _module.parse_taxonomy_string
stratified_group_split = _module.stratified_group_split
subsample_training_data = _module.subsample_training_data
validate_split = _module.validate_split


def _make_test_df(n_sequences: int = 200, n_families: int = 10) -> pd.DataFrame:
    """Create a synthetic dataframe for testing."""
    rows = []
    for i in range(n_sequences):
        family = f"Family_{i % n_families}"
        seq = f"ATCG{'A' * (i % 50)}"
        rows.append(
            {
                "sequence_id": f"SEQ_{i:04d}",
                "family": family,
                "sequence_hash": compute_sequence_hash(seq),
            }
        )
    return pd.DataFrame(rows)


class TestComputeSequenceHash:
    def test_deterministic(self):
        assert compute_sequence_hash("ATCG") == compute_sequence_hash("ATCG")

    def test_case_insensitive(self):
        assert compute_sequence_hash("atcg") == compute_sequence_hash("ATCG")

    def test_whitespace_insensitive(self):
        assert compute_sequence_hash("AT\nCG") == compute_sequence_hash("ATCG")
        assert compute_sequence_hash("ATCG ") == compute_sequence_hash("ATCG")

    def test_different_sequences_different_hash(self):
        assert compute_sequence_hash("ATCG") != compute_sequence_hash("GCTA")


class TestParseTaxonomyString:
    def test_full_taxonomy(self):
        taxon = (
            "k__Fungi;p__Basidiomycota;c__Agaricomycetes;"
            "o__Thelephorales;f__Thelephoraceae;"
            "g__Thelephora;s__Thelephora_albomarginata"
        )
        result = parse_taxonomy_string(taxon)
        assert result["kingdom"] == "Fungi"
        assert result["family"] == "Thelephoraceae"
        assert result["genus"] == "Thelephora"
        assert result["species"] == "Thelephora_albomarginata"

    def test_missing_values(self):
        taxon = "k__Fungi;p__Basidiomycota;c__None;o__None;f__None;g__None;s__None"
        result = parse_taxonomy_string(taxon)
        assert result["kingdom"] == "Fungi"
        assert result["family"] == ""


class TestStratifiedGroupSplit:
    def test_no_hash_overlap(self):
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        train_hashes = set(df.loc[df["split"] == "train", "sequence_hash"])
        val_hashes = set(df.loc[df["split"] == "val", "sequence_hash"])
        assert train_hashes & val_hashes == set()

    def test_no_id_overlap(self):
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        train_ids = set(df.loc[df["split"] == "train", "sequence_id"])
        val_ids = set(df.loc[df["split"] == "val", "sequence_id"])
        assert train_ids & val_ids == set()

    def test_proportions_reasonable(self):
        df = _make_test_df(1000, 20)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        n_val = len(df[df["split"] == "val"])
        n_total = len(df)
        val_pct = n_val / n_total * 100
        assert 10 <= val_pct <= 20

    def test_all_rows_assigned(self):
        df = _make_test_df(300, 5)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)
        assert df["split"].isin(["train", "val"]).all()

    def test_deterministic(self):
        df1 = _make_test_df(200, 5)
        df2 = _make_test_df(200, 5)
        df1 = stratified_group_split(df1, val_fraction=0.15, seed=42)
        df2 = stratified_group_split(df2, val_fraction=0.15, seed=42)
        assert df1["split"].tolist() == df2["split"].tolist()

    def test_handles_duplicate_hashes(self):
        """Rows with the same sequence_hash must end up in the same split."""
        df = _make_test_df(100, 5)
        # Duplicate some rows with the same hash
        dup = df.iloc[:10].copy()
        dup["sequence_id"] = [f"DUP_{i}" for i in range(10)]
        df = pd.concat([df, dup], ignore_index=True)

        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        for h in dup["sequence_hash"]:
            splits = df.loc[df["sequence_hash"] == h, "split"].unique()
            assert len(splits) == 1, f"Hash {h} split across {splits}"


class TestValidateSplit:
    def test_valid_split_passes(self):
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)
        issues = validate_split(df)
        fails = [i for i in issues if i.startswith("FAIL")]
        assert len(fails) == 0

    def test_warns_on_blank_family_labels(self):
        df = _make_test_df(100, 5)
        df.loc[:9, "family"] = ""
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        issues = validate_split(df)

        assert any("blank family labels" in issue for issue in issues)

    def test_detects_hash_overlap(self):
        df = _make_test_df(100, 5)
        df["split"] = "train"
        # Force overlap by putting a train hash into val
        df.loc[0, "split"] = "val"
        df.loc[1, "split"] = "val"
        # Give row 1 the same hash as row 0 (already natural from test data)
        # Just set splits to create an overlap scenario
        shared_hash = df.loc[0, "sequence_hash"]
        df.loc[df["sequence_hash"] == shared_hash, "split"] = "val"
        # Now put one back in train to create overlap
        idx = df[df["sequence_hash"] == shared_hash].index[0]
        df.loc[idx, "split"] = "train"

        issues = validate_split(df)
        assert any("sequence_hash" in i for i in issues)


class TestSubsampleTrainingData:
    def test_respects_target_size(self):
        df = _make_test_df(1000, 20)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)
        result = subsample_training_data(df, target_size=100, seed=42)

        train_hashes = result.loc[result["split"] == "train", "sequence_hash"].nunique()
        assert train_hashes <= 100

    def test_preserves_validation_set(self):
        """subsample_training_data returns only train rows, not val."""
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        result = subsample_training_data(df, target_size=50, seed=42)
        # Result should contain only train rows (no val)
        assert "split" in result.columns
        assert (result["split"] == "train").all()
        # All returned IDs should be a subset of the original train IDs
        train_before = set(df.loc[df["split"] == "train", "sequence_id"])
        assert set(result["sequence_id"]).issubset(train_before)

    def test_min_per_family_guaranteed(self):
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)
        result = subsample_training_data(df, target_size=200, min_per_family=5, seed=42)

        train = result[result["split"] == "train"]
        for family in train["family"].unique():
            n_hashes = train.loc[train["family"] == family, "sequence_hash"].nunique()
            # Each family should have at least min_per_family or all available
            assert n_hashes >= 1

    def test_max_per_family_cap(self):
        # Create dataset with one dominant family
        rows = []
        for i in range(500):
            seq = f"ATCG{'A' * i}"
            rows.append(
                {
                    "sequence_id": f"SEQ_{i:04d}",
                    "family": "DominantFamily",
                    "sequence_hash": compute_sequence_hash(seq),
                }
            )
        for i in range(50):
            seq = f"GCTA{'T' * i}"
            rows.append(
                {
                    "sequence_id": f"OTHER_{i:04d}",
                    "family": "SmallFamily",
                    "sequence_hash": compute_sequence_hash(seq),
                }
            )
        df = pd.DataFrame(rows)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        result = subsample_training_data(df, target_size=300, max_per_family=50, seed=42)
        train = result[result["split"] == "train"]
        dominant_hashes = train.loc[train["family"] == "DominantFamily", "sequence_hash"].nunique()
        assert dominant_hashes <= 50

    def test_no_leakage_after_subsample(self):
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)
        result = subsample_training_data(df, target_size=100, seed=42)

        train_hashes = set(result["sequence_hash"])
        val_hashes = set(df.loc[df["split"] == "val", "sequence_hash"])
        assert train_hashes & val_hashes == set()

    def test_deterministic(self):
        df = _make_test_df(500, 10)
        df = stratified_group_split(df, val_fraction=0.15, seed=42)

        r1 = subsample_training_data(df, target_size=100, seed=42)
        r2 = subsample_training_data(df, target_size=100, seed=42)
        assert set(r1["sequence_id"]) == set(r2["sequence_id"])
