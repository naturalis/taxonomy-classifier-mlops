"""Tests for the Dataset pipeline stage."""

import gzip
import json
import types
import zipfile
from pathlib import Path

import pytest

from taxonomy_classifier_mlops.datasets import (
    iter_fasta_records,
    iter_tabular_sequence_records,
    read_fasta,
    resolve_fasta_sources,
    run_dataset,
    run_ground_truth_dataset,
    run_query_dataset,
    split_ids,
)
from taxonomy_classifier_mlops.datasets.labels import RareCollapse, build_rare_collapse
from taxonomy_classifier_mlops.datasets.splitting import (
    HashGroup,
    LabelledUnit,
    collapse_duplicates,
    split_hash_groups,
    subsample_train,
)
from taxonomy_classifier_mlops.pipelines import (
    DatasetParams,
    GroundTruthParams,
    QueryDatasetParams,
)

FASTA = """>seq1 co1
ACGTACGTACGTACGT
>seq2 co1
ACGTACGTACGTACGA
>seq3 co1
ACGTACGTACGTACGC
>seq4 co1
ACGTACGTACGTACGG
>seq5 co1
NNNNNNNNNNNNNNNN
"""


def _write_fixture(tmp_path: Path) -> Path:
    fasta = tmp_path / "co1.fasta"
    fasta.write_text(FASTA)
    return fasta


@pytest.mark.data
def test_read_fasta_parses_records(tmp_path: Path) -> None:
    records = read_fasta(_write_fixture(tmp_path))
    assert len(records) == 5
    assert records[0].id == "seq1"
    assert records[0].sequence == "ACGTACGTACGTACGT"


@pytest.mark.integration
def test_run_dataset_drops_invalid_and_splits(tmp_path: Path) -> None:
    fasta = _write_fixture(tmp_path)
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="BOLD@2025-06",
        max_ambiguous_fraction=0.1,
        train_fraction=0.5,
        val_fraction=0.25,
    )
    curated_dir = tmp_path / "curated"
    splits_dir = tmp_path / "splits"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, splits_dir)

    # The all-N record is dropped by the ambiguous-base threshold.
    assert summary["input_records"] == 5
    assert summary["curated_records"] == 4
    assert summary["dropped_records"] == 1
    assert (curated_dir / "curated.jsonl").exists()
    assert (splits_dir / "train_ids.txt").exists()
    assert (splits_dir / "manifest.json").exists()
    # The resolved preprocessing config is emitted for train/inference parity.
    assert (curated_dir / "preprocessing_config.json").exists()
    assert summary["preprocessing_config"]["marker"] == "co1"


@pytest.mark.integration
def test_run_dataset_filters_to_target_marker(tmp_path: Path) -> None:
    fasta = tmp_path / "mixed.fasta"
    fasta.write_text(
        ">rec1|Insecta|COI-5P|acc\nACGTACGTACGTACGT\n"
        ">rec2|Plantae|18S rRNA gene\nACGTACGTACGTACGA\n"  # different locus -> dropped
        ">UNITE|MF1|SH1.10FU k__Fungi\nACGTACGTACGTACGC\n"  # indeterminate -> kept
    )
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="BOLD@2025-06",
        train_fraction=0.5,
        val_fraction=0.25,
    )
    summary = run_dataset(
        fasta, tmp_path / "ref.txt", params, tmp_path / "curated", tmp_path / "splits"
    )
    assert summary["input_records"] == 3
    assert summary["dropped_by_marker"] == 1
    assert summary["marker_filtered_records"] == 2
    assert summary["filter_marker"] is True


@pytest.mark.integration
def test_run_dataset_filter_marker_disabled_keeps_all(tmp_path: Path) -> None:
    fasta = tmp_path / "mixed.fasta"
    fasta.write_text(
        ">rec1|Insecta|COI-5P|acc\nACGTACGTACGTACGT\n"
        ">rec2|Plantae|18S rRNA gene\nACGTACGTACGTACGA\n"
    )
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="BOLD@2025-06",
        filter_marker=False,
        train_fraction=0.5,
        val_fraction=0.25,
    )
    summary = run_dataset(
        fasta, tmp_path / "ref.txt", params, tmp_path / "curated", tmp_path / "splits"
    )
    assert summary["dropped_by_marker"] == 0
    assert summary["marker_filtered_records"] == 2


def test_run_dataset_include_rank_filter_keeps_only_selected(tmp_path: Path) -> None:
    fasta = tmp_path / "unite.fasta"
    fasta.write_text(
        ">UNITE|MF1|SH1 k__Fungi;p__Ascomycota;g__Aspergillus;s__Aspergillus_niger\n"
        "ACGTACGTACGTACGT\n"
        ">UNITE|MF2|SH2 k__Animalia;p__Arthropoda;g__Aedes;s__Aedes_aegypti\n"
        "ACGTACGTACGTACGA\n"
        ">UNITE|MF3|SH3 k__Fungi;p__Basidiomycota;g__Amanita;s__Amanita_muscaria\n"
        "ACGTACGTACGTACGC\n"
    )
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="UNITE@2025-02-19",
        filter_marker=False,
        include_rank="kingdom",
        include_rank_values=("fungi",),  # case-insensitive
        train_fraction=0.5,
        val_fraction=0.25,
    )
    curated_dir = tmp_path / "curated"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, tmp_path / "splits")

    assert summary["include_rank"] == "kingdom"
    assert summary["include_rank_values"] == ["fungi"]
    assert summary["dropped_by_filter"] == 1  # the Animalia record
    assert summary["curated_records"] == 2
    kingdoms = {
        line.split("\t")[1]
        for line in (curated_dir / "curated_taxonomy.tsv").read_text().splitlines()[1:]
    }
    assert kingdoms == {"Fungi"}


def test_include_filter_parity_reference_and_ground_truth_on_unknown_parent(tmp_path: Path) -> None:
    # A named child under an unresolved ancestor (class=Insecta beneath phylum=unclassified) must
    # be dropped by BOTH the reference (curated) and ground-truth filters when filtering on class:
    # the cascade collapses the child to ``unknown`` in both paths, so the keep/drop decision is
    # identical. R1/R2 are fully resolved Insecta (kept); R3 has an unresolved phylum (dropped).
    fasta = tmp_path / "ref.fasta"
    fasta.write_text(
        ">DB|R1|H1 k__Animalia;p__Arthropoda;c__Insecta;o__Diptera;f__Culicidae;g__Aedes\n"
        "ACGTACGTACGTAAAA\n"
        ">DB|R2|H2 k__Animalia;p__Arthropoda;c__Insecta;o__Coleoptera;f__Carabidae;g__Cercyon\n"
        "ACGTACGTACGTAAAC\n"
        ">DB|R3|H3 k__Animalia;p__unclassified;c__Insecta;o__Diptera;f__Culicidae;g__Aedes\n"
        "ACGTACGTACGTAAAG\n"
    )
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="BOLD@2026-03",
        filter_marker=False,
        include_rank="class",
        include_rank_values=("insecta",),
        train_fraction=0.5,
        val_fraction=0.25,
    )
    ref_summary = run_dataset(
        fasta, tmp_path / "refdb.txt", params, tmp_path / "curated", tmp_path / "splits"
    )
    assert ref_summary["dropped_by_filter"] == 1  # R3: named class under an unresolved phylum
    assert ref_summary["filter_cascade_corrected"] == 1  # dropped only because of the cascade
    assert ref_summary["curated_records"] == 2

    ref_tsv = tmp_path / "keys.tsv"
    ref_tsv.write_text("id\tsequence\nR1\tACGT\nR2\tACGT\nR3\tACGT\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "id\tkingdom\tphylum\tclass\torder\tfamily\tgenus\tspecies\n"
        "R1\tAnimalia\tArthropoda\tInsecta\tDiptera\tCulicidae\tAedes\t\n"
        "R2\tAnimalia\tArthropoda\tInsecta\tColeoptera\tCarabidae\tCercyon\t\n"
        "R3\tAnimalia\tunclassified\tInsecta\tDiptera\tCulicidae\tAedes\t\n",
        encoding="utf-8",
    )
    gt_summary = run_ground_truth_dataset(
        gt,
        GroundTruthParams(
            reference_dataset=str(ref_tsv),
            include_rank="class",
            include_rank_values=("insecta",),
        ),
        tmp_path / "gt_out",
    )
    # Parity: the ground-truth filter drops exactly the same record (R3).
    assert gt_summary["dropped_by_filter"] == 1
    assert gt_summary["total_ground_truth"] == 2
    kept = {r["id"] for r in _read_query_rows(tmp_path / "gt_out" / "ground_truth_labels.tsv")}
    assert kept == {"R1", "R2"}


def test_run_dataset_subsample_stratify_rank_threaded(tmp_path: Path) -> None:
    fasta = tmp_path / "unite.fasta"
    fasta.write_text(
        ">UNITE|MF1|SH1 k__Fungi;p__Ascomycota;g__Aspergillus;s__A_niger\nACGTACGTACGTAAAA\n"
        ">UNITE|MF2|SH2 k__Fungi;p__Ascomycota;g__Aspergillus;s__A_flavus\nACGTACGTACGTAAAC\n"
        ">UNITE|MF3|SH3 k__Fungi;p__Basidiomycota;g__Amanita;s__A_muscaria\nACGTACGTACGTAAAG\n"
        ">UNITE|MF4|SH4 k__Fungi;p__Basidiomycota;g__Amanita;s__A_phalloides\nACGTACGTACGTAAAT\n"
    )
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="UNITE@2025-02-19",
        filter_marker=False,
        train_fraction=0.5,
        val_fraction=0.25,
        subsample=True,
        subsample_target=1000,  # >= train size -> keep all, exercises the stratum wiring
        subsample_min_per_family=1,
        subsample_stratify_rank="genus",
    )
    summary = run_dataset(
        fasta, tmp_path / "ref.txt", params, tmp_path / "curated", tmp_path / "splits"
    )
    assert summary["subsample_stratify_rank"] == "genus"
    assert summary["subsample"] is True


@pytest.mark.integration
def test_run_dataset_emits_labelled_taxonomy_table(tmp_path: Path) -> None:
    from taxonomy_classifier_mlops.training.pipeline import read_taxonomy_rows

    fasta = tmp_path / "unite.fasta"
    fasta.write_text(
        ">UNITE|MF1|SH1.10FU k__Fungi;p__Ascomycota;c__Eurotiomycetes;"
        "o__Eurotiales;f__Aspergillaceae;g__Aspergillus;s__Aspergillus_niger\n"
        "ACGTACGTACGTACGT\n"
        ">UNITE|MF2|SH2.10FU k__Fungi;p__Basidiomycota;c__Agaricomycetes;"
        "o__Agaricales;f__Amanitaceae;g__Amanita;s__Amanita_muscaria\n"
        "ACGTACGTACGTACGA\n"
    )
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="UNITE@2025-02-19",
        train_fraction=0.5,
        val_fraction=0.25,
    )
    curated_dir = tmp_path / "curated"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, tmp_path / "splits")

    assert summary["records_with_taxonomy"] == 2
    tsv = curated_dir / "curated_taxonomy.tsv"
    assert tsv.exists()

    # The emitted table is consumable by the training reader.
    rows = read_taxonomy_rows(tsv)
    genera = sorted(row["genus"] for row in rows)
    assert genera == ["Amanita", "Aspergillus"]
    assert all(row["phylum"] in {"Ascomycota", "Basidiomycota"} for row in rows)


def test_run_dataset_manifest_reports_label_distribution(tmp_path: Path) -> None:
    fasta = tmp_path / "unite.fasta"
    fasta.write_text(
        ">UNITE|MF1|SH1.10FU k__Fungi;p__Ascomycota;c__Eurotiomycetes;"
        "o__Eurotiales;f__Aspergillaceae;g__Aspergillus;s__Aspergillus_niger\n"
        "ACGTACGTACGTACGT\n"
        ">UNITE|MF2|SH2.10FU k__Fungi;p__Basidiomycota;c__Agaricomycetes;"
        "o__Agaricales;f__Amanitaceae;g__Amanita;s__Amanita_muscaria\n"
        "ACGTACGTACGTACGA\n"
    )
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="UNITE@2025-02-19",
        train_fraction=0.5,
        val_fraction=0.25,
    )
    summary = run_dataset(
        fasta, tmp_path / "ref.txt", params, tmp_path / "curated", tmp_path / "splits"
    )

    dist = summary["label_distribution"]
    assert set(dist) >= {"kingdom", "phylum", "genus"}
    # Both records are Fungi: one kingdom class, no unknowns, two rows.
    assert dist["kingdom"] == {"total": 2, "distinct": 1, "unknown": 0, "top": [["Fungi", 2]]}
    # Two distinct genera, each once; top is [label, count] pairs sorted by frequency then name.
    assert dist["genus"]["distinct"] == 2
    assert dist["genus"]["unknown"] == 0
    assert sorted(dist["genus"]["top"]) == [["Amanita", 1], ["Aspergillus", 1]]


@pytest.mark.unit
def test_split_ids_is_deterministic() -> None:
    params = DatasetParams(
        marker="co1", refdb_source="BOLD", refdb_snapshot="BOLD@2025-06", split_seed=7
    )
    ids = [f"s{i}" for i in range(10)]
    first = split_ids(ids, params)
    second = split_ids(ids, params)
    assert first == second
    train, val, test = first
    assert len(train) + len(val) + len(test) == 10


@pytest.mark.unit
def test_stream_parses_bold_process_id(tmp_path: Path) -> None:
    fasta = tmp_path / "bold.fasta"
    fasta.write_text(">BOLD|AANIC003-10|COI-5P k__Animalia;p__Arthropoda\nACGTACGT\n")
    records = read_fasta(fasta)
    assert records[0].id == "AANIC003-10"
    assert records[0].header is not None
    assert records[0].header.startswith("BOLD|AANIC003-10|COI-5P")


@pytest.mark.unit
def test_iter_fasta_records_is_lazy_generator(tmp_path: Path) -> None:
    sources, _ = resolve_fasta_sources(_write_fixture(tmp_path))
    gen = iter_fasta_records(sources)
    assert isinstance(gen, types.GeneratorType)
    assert sum(1 for _ in gen) == 5


@pytest.mark.unit
def test_resolve_sorts_top_level_fastas(tmp_path: Path) -> None:
    (tmp_path / "b.fasta").write_text(">b\nACGT\n")
    (tmp_path / "a.fasta").write_text(">a\nACGT\n")
    sources, excluded = resolve_fasta_sources(tmp_path)
    assert [s.path.name for s in sources] == ["a.fasta", "b.fasta"]
    assert excluded == []


@pytest.mark.unit
def test_resolve_dir_prefers_top_level_and_records_subdir(tmp_path: Path) -> None:
    (tmp_path / "a.fasta").write_text(FASTA)
    sub = tmp_path / "COI-5P"
    sub.mkdir()
    (sub / "big.fasta").write_text(FASTA)
    sources, excluded = resolve_fasta_sources(tmp_path)
    assert [s.path.name for s in sources] == ["a.fasta"]
    assert excluded == ["COI-5P/big.fasta"]


@pytest.mark.unit
def test_resolve_raises_when_no_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_fasta_sources(tmp_path)


@pytest.mark.unit
def test_resolve_zip_selects_root_fasta_and_excludes_junk(tmp_path: Path) -> None:
    zpath = tmp_path / "bold.zip"
    with zipfile.ZipFile(zpath, "w") as archive:
        archive.writestr("BOLD.fasta", FASTA)
        archive.writestr("__MACOSX/._BOLD.fasta", "junk")
        archive.writestr("COI-5P/sub.fasta", FASTA)
        archive.writestr("BOLD.fasta.nhr", "blast-index")
    sources, excluded = resolve_fasta_sources(tmp_path)
    assert [s.member for s in sources] == ["BOLD.fasta"]
    assert any("__MACOSX/._BOLD.fasta" in entry for entry in excluded)
    assert any("COI-5P/sub.fasta" in entry for entry in excluded)
    assert len(list(iter_fasta_records(sources))) == 5


@pytest.mark.unit
def test_resolve_reads_gzipped_zip_member(tmp_path: Path) -> None:
    zpath = tmp_path / "arch.zip"
    with zipfile.ZipFile(zpath, "w") as archive:
        archive.writestr("bold.fasta.gz", gzip.compress(FASTA.encode("utf-8")))
    sources, _ = resolve_fasta_sources(tmp_path)
    assert len(sources) == 1 and sources[0].gzipped
    assert len(list(iter_fasta_records(sources))) == 5


@pytest.mark.unit
def test_collapse_duplicates_representative_and_conflict_policies() -> None:
    agree = [
        LabelledUnit("b", "h1", ("Animalia", "Arthropoda")),
        LabelledUnit("a", "h1", ("Animalia", "Arthropoda")),
        LabelledUnit("c", "h2", ("Animalia", "Chordata")),
    ]
    groups, conflicts = collapse_duplicates(agree, "drop")
    assert conflicts == 0
    assert {g.sequence_hash: g.representative_id for g in groups} == {"h1": "a", "h2": "c"}

    conflict = [
        LabelledUnit("a", "h1", ("Animalia", "Arthropoda")),
        LabelledUnit("b", "h1", ("Animalia", "Chordata")),
    ]
    dropped, n_drop = collapse_duplicates(conflict, "drop")
    assert n_drop == 1 and dropped == []
    lca_groups, n_lca = collapse_duplicates(conflict, "lca")
    assert n_lca == 1 and lca_groups[0].taxonomy == ("Animalia", "")
    first_groups, n_first = collapse_duplicates(conflict, "first_sorted")
    assert n_first == 1 and first_groups[0].taxonomy == ("Animalia", "Arthropoda")


@pytest.mark.unit
def test_split_hash_groups_stratified_no_leakage_and_deterministic() -> None:
    groups = [
        HashGroup(f"h{i}", f"id{i}", ("Animalia", "Arthropoda" if i % 2 else "Chordata"))
        for i in range(20)
    ]
    args = dict(
        train_fraction=0.6,
        val_fraction=0.2,
        seed=1,
        stratify=True,
        stratify_rank_index=1,
        min_stratum_size=2,
    )
    train, val, test = split_hash_groups(groups, **args)
    combined = train + val + test
    assert len(combined) == len(set(combined)) == 20
    assert not (set(train) & set(val)) and not (set(train) & set(test))
    assert (train, val, test) == split_hash_groups(groups, **args)


@pytest.mark.unit
def test_group_split_matches_legacy_split_ids_on_unique_ids() -> None:
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="x",
        split_seed=5,
        train_fraction=0.7,
        val_fraction=0.2,
    )
    ids = [f"id{i}" for i in range(13)]
    legacy = split_ids(ids, params)
    groups = [HashGroup(f"h{i}", ids[i], ("", "")) for i in range(13)]
    grouped = split_hash_groups(
        groups, train_fraction=0.7, val_fraction=0.2, seed=5, stratify=False
    )
    assert grouped == legacy


@pytest.mark.unit
def test_invalid_stratify_rank_rejected() -> None:
    with pytest.raises(ValueError):
        DatasetParams(
            marker="co1", refdb_source="BOLD", refdb_snapshot="x", stratify_rank="nonsense"
        )


@pytest.mark.integration
def test_run_dataset_dedup_prevents_leakage(tmp_path: Path) -> None:
    fasta = tmp_path / "dup.fasta"
    fasta.write_text(
        ">a co1\nACGTACGTACGTACGT\n"
        ">b co1\nACGTACGTACGTACGT\n"  # identical sequence -> collapses with 'a'
        ">c co1\nACGTACGTACGTACGA\n"
    )
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="x",
        max_ambiguous_fraction=0.1,
        train_fraction=0.5,
        val_fraction=0.25,
    )
    splits = tmp_path / "splits"
    run_dataset(fasta, tmp_path / "ref.txt", params, tmp_path / "curated", splits)
    manifest = json.loads((splits / "manifest.json").read_text())
    assert manifest["unique_hashes"] == 2
    assert manifest["dedup"] is True
    train = set((splits / "train_ids.txt").read_text().split())
    val = set((splits / "val_ids.txt").read_text().split())
    test = set((splits / "test_ids.txt").read_text().split())
    # Whole-cluster assignment: every curated row is placed (no orphaned duplicates), and the
    # collapsed duplicate 'b' rides into the same split as its representative 'a'.
    assert (train | val | test) == {"a", "b", "c"}
    assert not (train & val) and not (train & test) and not (val & test)
    a_split = next(s for s in (train, val, test) if "a" in s)
    assert "b" in a_split  # identical sequences never straddle splits


@pytest.mark.unit
def test_subsample_train_is_family_preserving_capped_and_deterministic() -> None:
    train_ids = [f"a{i}" for i in range(50)] + [f"b{i}" for i in range(10)] + ["c0"]
    id_to_family = {}
    id_to_family.update({f"a{i}": "Aidae" for i in range(50)})
    id_to_family.update({f"b{i}": "Bidae" for i in range(10)})
    id_to_family["c0"] = "Cidae"
    kwargs = dict(target=20, min_per_family=2, max_per_family=8, seed=7)

    picked = subsample_train(train_ids, id_to_family, **kwargs)
    assert picked == subsample_train(train_ids, id_to_family, **kwargs)  # deterministic
    by_family: dict[str, int] = {}
    for pid in picked:
        by_family[id_to_family[pid]] = by_family.get(id_to_family[pid], 0) + 1
    assert by_family["Aidae"] <= 8  # per-family cap honoured
    assert by_family.get("Bidae", 0) >= 2  # minimum per family honoured
    assert "c0" in picked  # singleton family retained


@pytest.mark.unit
def test_subsample_train_target_at_or_above_size_returns_all() -> None:
    ids = ["b", "a", "c"]
    result = subsample_train(
        ids, {"a": "F", "b": "F", "c": "F"}, target=10, min_per_family=1, max_per_family=5, seed=1
    )
    assert result == ["a", "b", "c"]


@pytest.mark.unit
def test_rare_collapse_build_and_apply_cascade() -> None:
    train = [
        {"genus": "Common", "species": "Common_sp1"},
        {"genus": "Common", "species": "Common_sp1"},
        {"genus": "Common", "species": "Common_sp2"},
        {"genus": "Rare", "species": "Rare_sp"},
    ]
    collapse = build_rare_collapse(train, min_genus=2, min_species=2)
    assert collapse.rare_genera == frozenset({"Rare"})
    # Rare genus cascades to blank species.
    assert collapse.apply({"genus": "Rare", "species": "Rare_sp"}) == {"genus": "", "species": ""}
    # Common genus but rare species blanks only species.
    assert collapse.apply({"genus": "Common", "species": "Common_sp2"}) == {
        "genus": "Common",
        "species": "",
    }
    # Frequent-enough labels untouched.
    assert collapse.apply({"genus": "Common", "species": "Common_sp1"}) == {
        "genus": "Common",
        "species": "Common_sp1",
    }


@pytest.mark.unit
def test_rare_collapse_disabled_is_identity() -> None:
    collapse = RareCollapse(frozenset(), frozenset())
    tax = {"genus": "G", "species": "S"}
    assert collapse.apply(tax) == tax


@pytest.mark.unit
def test_subsample_bounds_and_rare_thresholds_rejected() -> None:
    with pytest.raises(ValueError):
        DatasetParams(
            marker="co1",
            refdb_source="BOLD",
            refdb_snapshot="x",
            subsample_min_per_family=10,
            subsample_max_per_family=5,
        )
    with pytest.raises(ValueError):
        DatasetParams(
            marker="co1",
            refdb_source="BOLD",
            refdb_snapshot="x",
            rare_min_genus=20,
            rare_min_species=10,
        )


def test_iter_tabular_sequence_records_reads_tsv_and_csv(tmp_path: Path) -> None:
    from taxonomy_classifier_mlops.preprocessing import parse_record_id

    tsv = tmp_path / "q.tsv"
    tsv.write_text("id\tsequence\nabc.1\tACGT\nxyz\tTTTT\n", encoding="utf-8")
    recs = list(iter_tabular_sequence_records(tsv))
    assert [r.sequence for r in recs] == ["ACGT", "TTTT"]
    # header stays unset (queries are not marker-filtered) and ids are parse_record_id-normalised
    assert all(r.header is None for r in recs)
    assert [r.id for r in recs] == [parse_record_id("abc.1"), parse_record_id("xyz")]

    csv_path = tmp_path / "q.csv"
    csv_path.write_text("id,sequence\nid1,ACGT\n", encoding="utf-8")
    csv_recs = list(iter_tabular_sequence_records(csv_path))
    assert len(csv_recs) == 1 and csv_recs[0].sequence == "ACGT"


def test_run_dataset_persists_rare_collapse_map(tmp_path: Path) -> None:
    # Ground-truth label parity (ADR 007) reuses this artifact; it must always be written.
    fasta = tmp_path / "co1.fasta"
    fasta.write_text(FASTA)
    params = DatasetParams(marker="co1", refdb_source="BOLD", refdb_snapshot="BOLD@2025-06")
    curated_dir = tmp_path / "curated"
    run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, tmp_path / "splits")
    rare_collapse_map = curated_dir / "rare_collapse.json"
    assert rare_collapse_map.exists()
    data = json.loads(rare_collapse_map.read_text())
    assert set(data) == {"rare_genera", "rare_species"}
    assert isinstance(data["rare_genera"], list) and isinstance(data["rare_species"], list)


def _read_query_rows(table: Path) -> list[dict[str, str]]:
    import csv

    with open(table, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_run_query_dataset_keeps_all_and_flags_invalid(tmp_path: Path) -> None:
    query = tmp_path / "q.tsv"
    query.write_text(
        "id\tsequence\nq1\tACGTACGTACGT\nq2\tACGTACGTACGA\nqbad\tNNNNNNNNNNNN\n",
        encoding="utf-8",
    )
    out = tmp_path / "query_out"
    summary = run_query_dataset(query, QueryDatasetParams(), out)

    table = out / "query_sequences.tsv"
    assert table.exists()
    assert (out / "preprocessing_config.json").exists()
    assert (out / "manifest.json").exists()
    assert (out / "lineage.json").exists()

    rows = _read_query_rows(table)
    # Every input is kept (keep-and-flag), including the all-N record.
    assert len(rows) == 3
    by_id = {r["id"]: r for r in rows}
    assert by_id["q1"]["valid"] == "true"
    assert by_id["qbad"]["valid"] == "false"
    assert by_id["qbad"]["invalid_reason"] == "invalid_sequence"
    assert summary["input_records"] == 3
    assert summary["valid_records"] == 2
    assert summary["invalid_records"] == 1


def test_run_query_dataset_inherits_reference_crop_for_parity(tmp_path: Path) -> None:
    # Produce a reference preprocessing_config.json with a fixed crop, then confirm query
    # cropping matches it (parity by artifact).
    fasta = tmp_path / "co1.fasta"
    fasta.write_text(FASTA)
    ref_params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="BOLD@2025-06",
        crop_mode="fixed",
        crop_start=0,
        crop_end=8,
    )
    curated_dir = tmp_path / "curated"
    run_dataset(fasta, tmp_path / "ref.txt", ref_params, curated_dir, tmp_path / "splits")
    ref_config = curated_dir / "preprocessing_config.json"

    query = tmp_path / "q.tsv"
    query.write_text("id\tsequence\nq1\tACGTACGTACGTACGT\n", encoding="utf-8")
    out = tmp_path / "query_out"
    run_query_dataset(query, QueryDatasetParams(preprocessing_config_ref=str(ref_config)), out)

    rows = _read_query_rows(out / "query_sequences.tsv")
    assert rows[0]["sequence"] == "ACGTACGT"  # cropped to [0:8] like the reference config


def test_run_ground_truth_dataset_passes_and_cleans_labels(tmp_path: Path) -> None:
    from taxonomy_classifier_mlops.preprocessing.taxonomy import UNKNOWN

    ref = tmp_path / "ref.tsv"
    ref.write_text("id\tsequence\ngtA\tACGT\ngtB\tACGT\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "id\tkingdom\tphylum\tclass\torder\tfamily\tgenus\tspecies\n"
        "gtA\tFungi\tAscomycota\tEurotiomycetes\tEurotiales\tAspergillaceae\tAspergillus\tA niger\n"
        "gtB\tFungi\tAscomycota\tunknown\tEurotiales\tAspergillaceae\tAspergillus\tsp.\n",
        encoding="utf-8",
    )
    out = tmp_path / "gt_out"
    summary = run_ground_truth_dataset(gt, GroundTruthParams(reference_dataset=str(ref)), out)

    assert (out / "ground_truth_labels.tsv").exists()
    assert (out / "validation_report.json").exists()
    assert (out / "manifest.json").exists()
    assert (out / "lineage.json").exists()
    assert summary["coverage"] == 1.0 and summary["passed"] is True

    rows = {r["id"]: r for r in _read_query_rows(out / "ground_truth_labels.tsv")}
    assert rows["gtA"]["genus"] == "Aspergillus"
    # gtB's unknown class cascades: every finer rank is blanked to UNKNOWN.
    assert rows["gtB"]["genus"] == UNKNOWN
    assert rows["gtB"]["matched"] == "true"


def test_run_ground_truth_dataset_include_rank_filters_rows(tmp_path: Path) -> None:
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\tsequence\ngtA\tACGT\ngtB\tACGT\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "id\tkingdom\tphylum\tclass\torder\tfamily\tgenus\tspecies\n"
        "gtA\tFungi\tAscomycota\tEurotiomycetes\tEurotiales\tAspergillaceae\tAspergillus\tA niger\n"
        "gtB\tAnimalia\tArthropoda\tInsecta\tDiptera\tCulicidae\tAedes\tA aegypti\n",
        encoding="utf-8",
    )
    out = tmp_path / "gt_out"
    summary = run_ground_truth_dataset(
        gt,
        GroundTruthParams(
            reference_dataset=str(ref),
            include_rank="kingdom",
            include_rank_values=("fungi",),
        ),
        out,
    )
    assert summary["dropped_by_filter"] == 1  # the Animalia row
    assert summary["total_ground_truth"] == 1
    assert summary["filter_caveat"]  # caveat surfaced when filtering is active
    rows = {r["id"]: r for r in _read_query_rows(out / "ground_truth_labels.tsv")}
    assert set(rows) == {"gtA"}


def test_run_ground_truth_dataset_fails_below_coverage(tmp_path: Path) -> None:
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\ngtA\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "id\tgenus\tspecies\ngtA\tAspergillus\tA niger\ngtX\tFoo\tBar\n", encoding="utf-8"
    )
    out = tmp_path / "gt_out"
    with pytest.raises(ValueError, match="coverage"):
        run_ground_truth_dataset(gt, GroundTruthParams(reference_dataset=str(ref)), out)
    # The validation report is written before the gate raises.
    report = json.loads((out / "validation_report.json").read_text())
    assert report["passed"] is False
    assert report["matched"] == 1 and report["total_ground_truth"] == 2


def test_run_ground_truth_dataset_matches_query_header(tmp_path: Path) -> None:
    # LCA-style ground truth uses a ``#Query`` id column; it must resolve to ``id``.
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\ngtA\ngtB\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "#Query\tkingdom\tgenus\n" "gtA\tFungi\tAspergillus\n" "gtB\tFungi\tPenicillium\n",
        encoding="utf-8",
    )
    out = tmp_path / "gt_out"
    summary = run_ground_truth_dataset(gt, GroundTruthParams(reference_dataset=str(ref)), out)
    assert summary["coverage"] == 1.0 and summary["passed"] is True
    rows = {r["id"]: r for r in _read_query_rows(out / "ground_truth_labels.tsv")}
    assert rows["gtA"]["matched"] == "true" and rows["gtB"]["matched"] == "true"


def test_run_ground_truth_dataset_match_by_sequence_hash(tmp_path: Path) -> None:
    # Ids differ across sources, so matching falls back to the sequence hash.
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\tsequence\nr1\tACGTACGT\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "id\tsequence\tgenus\tspecies\nother_id\tACGTACGT\tAspergillus\tA niger\n",
        encoding="utf-8",
    )
    out = tmp_path / "gt_out"
    summary = run_ground_truth_dataset(
        gt, GroundTruthParams(reference_dataset=str(ref), match_by="sequence_hash"), out
    )
    assert summary["coverage"] == 1.0


def test_run_ground_truth_dataset_reports_duplicates_and_conflicts(tmp_path: Path) -> None:
    # Duplicates and label conflicts are reported (not gated): the job still passes.
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\ngtA\ngtB\n", encoding="utf-8")
    lineage = "Fungi\tAscomycota\tEurotiomycetes\tEurotiales\tAspergillaceae"
    gt = tmp_path / "gt.tsv"
    gt.write_text(
        "id\tkingdom\tphylum\tclass\torder\tfamily\tgenus\n"
        f"gtA\t{lineage}\tAspergillus\n"
        f"gtA\t{lineage}\tPenicillium\n"  # same id, differing genus -> conflict
        f"gtB\t{lineage}\tAspergillus\n"
        f"gtB\t{lineage}\tAspergillus\n",  # same id, same labels -> duplicate only
        encoding="utf-8",
    )
    out = tmp_path / "gt_out"
    summary = run_ground_truth_dataset(gt, GroundTruthParams(reference_dataset=str(ref)), out)

    report = json.loads((out / "validation_report.json").read_text())
    assert summary["passed"] is True and report["total_ground_truth"] == 4
    assert report["n_duplicate_keys"] == 2  # gtA and gtB each appear twice
    assert report["duplicate_rows"] == 2  # one extra row each
    assert report["n_conflicting_keys"] == 1  # only gtA has differing labels
    assert report["conflicting_key_samples"] == ["gtA"]
    assert sorted(report["duplicate_key_samples"]) == ["gtA", "gtB"]


def test_run_ground_truth_dataset_accepts_folder_input(tmp_path: Path) -> None:
    # Azure ML binds uri_folder inputs, so a single tabular labels file arrives inside a folder.
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\ng1\n", encoding="utf-8")
    gt_dir = tmp_path / "gt_folder"
    gt_dir.mkdir()
    (gt_dir / "labels.tsv").write_text(
        "id\tgenus\tspecies\ng1\tAspergillus\tA niger\n", encoding="utf-8"
    )
    out = tmp_path / "gt_out"
    summary = run_ground_truth_dataset(gt_dir, GroundTruthParams(reference_dataset=str(ref)), out)
    assert summary["coverage"] == 1.0


def _write_unite_pair(tmp_path: Path) -> Path:
    fasta = tmp_path / "unite.fasta"
    fasta.write_text(
        ">UNITE|MF1|SH1.10FU k__Fungi;p__Ascomycota;c__Eurotiomycetes;"
        "o__Eurotiales;f__Aspergillaceae;g__Aspergillus;s__Aspergillus_niger\n"
        "ACGTACGTACGTACGT\n"
        ">UNITE|MF2|SH2.10FU k__Fungi;p__Basidiomycota;c__Agaricomycetes;"
        "o__Agaricales;f__Amanitaceae;g__Amanita;s__Amanita_muscaria\n"
        "ACGTACGTACGTACGA\n"
    )
    return fasta


@pytest.mark.integration
def test_run_dataset_rare_collapse_blanks_low_frequency_labels(tmp_path: Path) -> None:
    # Both records share genus/species (distinct sequences) so the label is counted in
    # whichever split holds the train representative and is therefore blanked everywhere.
    fasta = tmp_path / "shared.fasta"
    fasta.write_text(
        ">UNITE|MF1|SH1 k__Fungi;p__Ascomycota;c__C;o__O;f__Aspergillaceae;"
        "g__Aspergillus;s__Aspergillus_niger\nACGTACGTACGTACGT\n"
        ">UNITE|MF2|SH2 k__Fungi;p__Ascomycota;c__C;o__O;f__Aspergillaceae;"
        "g__Aspergillus;s__Aspergillus_niger\nACGTACGTACGTACGA\n"
    )
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="x",
        max_ambiguous_fraction=0.1,
        train_fraction=0.5,
        val_fraction=0.25,
        rare_collapse=True,
        rare_min_genus=1000,  # force the genus rare
        rare_min_species=1000,
    )
    curated_dir = tmp_path / "curated"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, tmp_path / "splits")
    assert summary["rare_collapse"] is True
    text = (curated_dir / "curated_taxonomy.tsv").read_text()
    assert "Aspergillus" not in text  # genus (and cascaded species) blanked
    assert "Ascomycota" in text  # coarser ranks preserved


@pytest.mark.integration
def test_run_dataset_subsample_writes_full_train_ids(tmp_path: Path) -> None:
    fasta = tmp_path / "many.fasta"
    lines = []
    for i in range(12):
        seq = "ACGTACGTACGTACG" + "ACGT"[i % 4]
        header = f">UNITE|MF{i}|SH{i} k__Fungi;p__Ascomycota;c__C;o__O;f__F{i % 3};g__G{i};s__S{i}"
        lines.append(f"{header}\n{seq}\n")
    fasta.write_text("".join(lines))
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="x",
        max_ambiguous_fraction=0.1,
        train_fraction=0.7,
        val_fraction=0.15,
        subsample=True,
        subsample_target=3,
        subsample_min_per_family=1,
        subsample_max_per_family=2,
    )
    splits = tmp_path / "splits"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, tmp_path / "curated", splits)
    assert (splits / "train_ids_full.txt").exists()
    subsampled = (splits / "train_ids.txt").read_text().split()
    full = (splits / "train_ids_full.txt").read_text().split()
    assert len(subsampled) <= len(full)
    assert set(subsampled).issubset(set(full))
    assert summary["subsample"] is True
    assert summary["subsampled_train_count"] == len(subsampled)


@pytest.mark.integration
def test_run_dataset_parquet_output_is_readable(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from taxonomy_classifier_mlops.training.pipeline import read_taxonomy_rows

    fasta = _write_unite_pair(tmp_path)
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="x",
        train_fraction=0.5,
        val_fraction=0.25,
        output_format="parquet",
        write_jsonl=False,
    )
    curated_dir = tmp_path / "curated"
    run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, tmp_path / "splits")
    parquet = curated_dir / "curated_taxonomy.parquet"
    assert parquet.exists()
    assert not (curated_dir / "curated.jsonl").exists()  # write_jsonl disabled
    rows = read_taxonomy_rows(parquet)
    assert sorted(row["genus"] for row in rows) == ["Amanita", "Aspergillus"]


@pytest.mark.integration
def test_run_dataset_max_records_caps_input_and_reports_metrics(tmp_path: Path) -> None:
    fasta = tmp_path / "many.fasta"
    lines = []
    for i in range(20):
        seq = "ACGTACGTACGTACG" + "ACGT"[i % 4]
        lines.append(f">UNITE|MF{i}|SH{i} k__Fungi;p__Ascomycota;g__G{i};s__S{i}\n{seq}\n")
    fasta.write_text("".join(lines))
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="x",
        max_ambiguous_fraction=0.1,
        train_fraction=0.5,
        val_fraction=0.25,
        max_records=5,
    )
    splits = tmp_path / "splits"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, tmp_path / "curated", splits)
    assert summary["input_records"] == 5  # capped despite 20 records on disk
    assert summary["max_records"] == 5
    manifest = json.loads((splits / "manifest.json").read_text())
    assert "elapsed_seconds" in manifest and "records_per_second" in manifest
    assert "peak_rss_mb" in manifest  # None on unsupported platforms, present otherwise


@pytest.mark.integration
def test_run_dataset_max_records_keeps_head_of_file_records(tmp_path: Path) -> None:
    from taxonomy_classifier_mlops.training.pipeline import read_taxonomy_rows

    fasta = tmp_path / "many.fasta"
    lines = []
    for i in range(20):
        seq = "ACGTACGTACGTACGTACGT" + "ACGT"[i % 4]
        lineage = f"k__Fungi;p__Ascomycota;c__C;o__O;f__F;g__G{i};s__S{i}"
        lines.append(f">UNITE|MF{i}|SH{i} {lineage}\n{seq}\n")
    fasta.write_text("".join(lines))
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="x",
        filter_marker=False,
        max_ambiguous_fraction=0.1,
        min_length=1,
        train_fraction=0.5,
        val_fraction=0.25,
        max_records=5,
        dedup=False,  # isolate the head-of-file cap: some head sequences collide (i%4)
    )
    curated = tmp_path / "curated"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated, tmp_path / "splits")
    assert summary["input_records"] == 5
    genera = {row["genus"] for row in read_taxonomy_rows(curated / "curated_taxonomy.tsv")}
    # islice keeps the FIRST 5 records in file order, not an arbitrary sample of 5.
    assert genera == {"G0", "G1", "G2", "G3", "G4"}


@pytest.mark.integration
def test_run_dataset_max_records_caps_before_filtering(tmp_path: Path) -> None:
    from taxonomy_classifier_mlops.training.pipeline import read_taxonomy_rows

    fasta = tmp_path / "mixed.fasta"
    short, long = "ACGTACGT", "ACGTACGTACGTACGTACGTACGT"
    lines = []
    # Records 0-2 fail the min-length filter; the valid records 3-5 come after them.
    for i in range(3):
        lineage = f"k__Fungi;p__Ascomycota;c__C;o__O;f__F;g__Gshort{i};s__S"
        lines.append(f">UNITE|S{i}|X {lineage}\n{short}\n")
    for i in range(3):
        lineage = f"k__Fungi;p__Ascomycota;c__C;o__O;f__F;g__Glong{i};s__S"
        lines.append(f">UNITE|L{i}|X {lineage}\n{long}\n")
    fasta.write_text("".join(lines))
    params = DatasetParams(
        marker="its",
        refdb_source="UNITE",
        refdb_snapshot="x",
        filter_marker=False,
        max_ambiguous_fraction=0.1,
        min_length=20,
        train_fraction=0.5,
        val_fraction=0.25,
        max_records=4,
    )
    curated = tmp_path / "curated"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated, tmp_path / "splits")
    # The cap precedes filtering: exactly the first 4 records are read (three dropped by
    # min-length, the fourth kept), and records 5-6 past the cut are never seen.
    assert summary["input_records"] == 4
    genera = {row["genus"] for row in read_taxonomy_rows(curated / "curated_taxonomy.tsv")}
    assert genera == {"Glong0"}


@pytest.mark.integration
def test_run_dataset_two_pass_emits_every_curated_row(tmp_path: Path) -> None:
    # The two-pass streaming build emits one curated-table row per curated record,
    # including sequence-duplicates (dedup only affects split id assignment). The temporary
    # store is streamed out and must not leak into the curated directory.
    fasta = tmp_path / "dup.fasta"
    fasta.write_text(
        ">a co1\nACGTACGTACGTACGT\n"
        ">b co1\nACGTACGTACGTACGT\n"  # identical sequence -> same hash group as 'a'
        ">c co1\nACGTACGTACGTACGA\n"
    )
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="x",
        max_ambiguous_fraction=0.1,
        train_fraction=0.5,
        val_fraction=0.25,
    )
    curated_dir = tmp_path / "curated"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, tmp_path / "splits")

    table_ids = [
        line.split("\t", 1)[0]
        for line in (curated_dir / "curated_taxonomy.tsv").read_text().splitlines()[1:]
    ]
    assert sorted(table_ids) == ["a", "b", "c"]  # duplicate 'b' retained in the table
    assert len(table_ids) == summary["curated_records"]
    assert summary["unique_hashes"] == 2  # a and b collapse to one hash group


@pytest.mark.integration
def test_run_dataset_writes_lineage_sidecars(tmp_path: Path) -> None:
    # The dataset stage stamps a provenance sidecar into both curated/ and splits/ so the
    # registered assets are self-describing, and records dataset_params_hash for audit.
    fasta = _write_fixture(tmp_path)
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="2026-03-27",
        max_ambiguous_fraction=0.1,
        train_fraction=0.5,
        val_fraction=0.25,
    )
    curated_dir = tmp_path / "curated"
    splits_dir = tmp_path / "splits"
    summary = run_dataset(fasta, tmp_path / "ref.txt", params, curated_dir, splits_dir)

    assert summary["dataset_params_hash"] == params.params_hash()
    for lineage_dir in (curated_dir, splits_dir):
        lineage = json.loads((lineage_dir / "lineage.json").read_text())
        assert lineage["stage"] == "dataset"
        assert lineage["config"]["refdb_snapshot"] == "2026-03-27"
        assert lineage["config"]["dataset_params_hash"] == params.params_hash()
        assert lineage["outputs"]["curated_table"] == "curated_taxonomy.tsv"
