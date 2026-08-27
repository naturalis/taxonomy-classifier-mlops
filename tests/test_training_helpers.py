"""Unit tests for the pure data-shaping helpers in the training stage."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from taxonomy_classifier_mlops.pipelines.contracts import TrainingParams
from taxonomy_classifier_mlops.preprocessing.contract import PreprocessingConfig
from taxonomy_classifier_mlops.preprocessing.ids import parse_record_id
from taxonomy_classifier_mlops.training.pipeline import (
    RANK_ORDER,
    availability_weights,
    build_label_encoders,
    load_preprocessing_config,
    read_taxonomy_rows,
    resolution_level,
    run_training,
)

pytestmark = pytest.mark.unit

_TSV = (
    "ID\tphylum\tclass\torder\tfamily\tgenus\tsequence\n"
    "BOLD|rec1|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tAedes\tACGT\n"
    "BOLD|rec2|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tunknown\tTTAA\n"
    "BOLD|rec3|x\tChordata\tAves\t\t\t\tGGCC\n"
)


def _write_tsv(tmp_path: Path) -> Path:
    path = tmp_path / "co1_taxonomy.tsv"
    path.write_text(_TSV, encoding="utf-8")
    return path


def test_parse_record_id_uses_middle_token() -> None:
    assert parse_record_id("BOLD|rec1|x") == "rec1"
    assert parse_record_id("plainid") == "plainid"
    assert parse_record_id("seq1 marker=CO1") == "seq1"


def test_read_taxonomy_rows_normalizes_and_filters(tmp_path: Path) -> None:
    data = _write_tsv(tmp_path)
    ids = tmp_path / "train_ids.txt"
    ids.write_text("BOLD|rec1|x\nBOLD|rec3|x\n", encoding="utf-8")

    rows = read_taxonomy_rows(data, ids)

    assert [row["parsed_id"] for row in rows] == ["rec1", "rec3"]
    assert rows[0]["sequence"] == "ACGT"
    assert rows[0]["genus"] == "Aedes"
    # rec3 has empty deeper ranks; the cascade normalizes them to 'unknown'.
    assert rows[1]["order"] == "unknown"


def test_placeholder_and_suffix_labels_normalized_and_cascaded(tmp_path: Path) -> None:
    data = tmp_path / "co1_placeholders.tsv"
    data.write_text(
        "ID\tphylum\tclass\torder\tfamily\tgenus\tsequence\n"
        "BOLD|a|x\tArthropoda\tincertae sedis\tDiptera\tCulicidae\tAedes\tAC\n"
        "BOLD|b|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tAedes sp.\tAC\n",
        encoding="utf-8",
    )
    rows = read_taxonomy_rows(data)

    # Row a: 'incertae sedis' at class cascades to every finer rank.
    assert rows[0]["class"] == "unknown"
    assert rows[0]["order"] == "unknown"
    assert rows[0]["genus"] == "unknown"
    assert resolution_level(rows[0]) == "phylum"

    # Row b: the 'sp.' suffix marks genus unknown but keeps the resolved family.
    assert rows[1]["genus"] == "unknown"
    assert rows[1]["family"] == "Culicidae"
    assert resolution_level(rows[1]) == "family"

    encoders = build_label_encoders(rows)
    assert "genus" not in encoders  # both genus labels were normalized to unknown
    assert encoders["family"] == {"Culicidae": 0}


def test_read_taxonomy_rows_honors_selected_cleaner(tmp_path: Path) -> None:
    data = tmp_path / "co1_cleaner.tsv"
    data.write_text(
        "ID\tphylum\tclass\torder\tfamily\tgenus\tsequence\n"
        "BOLD|a|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tAedes sp.\tAC\n",
        encoding="utf-8",
    )
    from taxonomy_classifier_mlops.preprocessing.taxonomy import get_cleaner

    # default_v1 collapses the 'sp.' placeholder; 'none' keeps it verbatim.
    default_rows = read_taxonomy_rows(data, cleaner=get_cleaner("default_v1"))
    none_rows = read_taxonomy_rows(data, cleaner=get_cleaner("none"))
    assert default_rows[0]["genus"] == "unknown"
    assert none_rows[0]["genus"] == "Aedes sp."


def test_resolution_level_picks_deepest_valid_rank(tmp_path: Path) -> None:
    rows = read_taxonomy_rows(_write_tsv(tmp_path))
    assert resolution_level(rows[0]) == "genus"
    assert resolution_level(rows[1]) == "family"  # genus is 'unknown'
    assert resolution_level(rows[2]) == "class"  # order/family/genus empty


def test_build_label_encoders_excludes_unknown(tmp_path: Path) -> None:
    rows = read_taxonomy_rows(_write_tsv(tmp_path))
    encoders = build_label_encoders(rows)

    assert encoders["phylum"] == {"Arthropoda": 0, "Chordata": 1}
    assert encoders["genus"] == {"Aedes": 0}  # 'unknown' and '' dropped
    assert set(encoders).issubset(set(RANK_ORDER))


def test_availability_weights_are_fractions(tmp_path: Path) -> None:
    rows = read_taxonomy_rows(_write_tsv(tmp_path))
    weights = availability_weights(rows)

    assert weights["phylum"] == pytest.approx(1.0)
    assert weights["genus"] == pytest.approx(1 / 3)
    assert weights["order"] == pytest.approx(2 / 3)


def test_helpers_honor_a_custom_rank_subset(tmp_path: Path) -> None:
    # A configured coarse-to-fine subset limits which heads/encoders are built.
    ranks = ("family", "genus")
    rows = read_taxonomy_rows(_write_tsv(tmp_path), ranks=ranks)

    assert set(rows[0]) == {"id", "parsed_id", "sequence", "family", "genus"}
    assert "phylum" not in rows[0]
    assert resolution_level(rows[0], ranks=ranks) == "genus"
    assert resolution_level(rows[1], ranks=ranks) == "family"  # genus is 'unknown'

    encoders = build_label_encoders(rows, ranks=ranks)
    assert set(encoders).issubset(set(ranks))
    assert "phylum" not in encoders
    weights = availability_weights(rows, ranks=ranks)
    assert set(weights) == set(ranks)


def test_load_preprocessing_config_none_returns_none() -> None:
    assert load_preprocessing_config(None) is None


def test_load_preprocessing_config_reads_and_hashes(tmp_path: Path) -> None:
    config = PreprocessingConfig(marker="co1", crop_start=26, crop_end=681)
    path = tmp_path / "preprocessing_config.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")

    loaded = load_preprocessing_config(path)

    assert loaded is not None
    assert loaded["config"]["marker"] == "co1"
    assert loaded["config"]["crop_start"] == 26
    assert loaded["config_hash"] == config.config_hash()


def test_run_training_raises_when_no_ids_match(tmp_path: Path) -> None:
    data = _write_tsv(tmp_path)
    ids = tmp_path / "empty_ids.txt"
    ids.write_text("BOLD|absent|x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No training rows"):
        run_training(
            data=data,
            train_ids=ids,
            val_ids=ids,
            params=TrainingParams(),
            output_dir=tmp_path / "out",
        )


def test_run_training_raises_when_validation_rows_missing(tmp_path: Path) -> None:
    data = _write_tsv(tmp_path)
    train_ids = tmp_path / "train_ids.txt"
    train_ids.write_text("BOLD|rec1|x\n", encoding="utf-8")
    val_ids = tmp_path / "val_ids.txt"
    val_ids.write_text("BOLD|absent|x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No validation rows"):
        run_training(
            data=data,
            train_ids=train_ids,
            val_ids=val_ids,
            params=TrainingParams(batch_size=1),
            output_dir=tmp_path / "out",
        )


def test_run_training_raises_when_train_rows_smaller_than_batch_size(tmp_path: Path) -> None:
    data = _write_tsv(tmp_path)
    train_ids = tmp_path / "train_ids.txt"
    train_ids.write_text("BOLD|rec1|x\n", encoding="utf-8")
    val_ids = tmp_path / "val_ids.txt"
    val_ids.write_text("BOLD|rec2|x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="fewer rows than batch_size"):
        run_training(
            data=data,
            train_ids=train_ids,
            val_ids=val_ids,
            params=TrainingParams(batch_size=2),
            output_dir=tmp_path / "out",
        )


def test_run_training_raises_when_finest_rank_has_no_valid_labels(tmp_path: Path) -> None:
    data = tmp_path / "co1_unknown_genus.tsv"
    data.write_text(
        "ID\tphylum\tclass\torder\tfamily\tgenus\tsequence\n"
        "BOLD|rec1|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tunknown\tACGT\n"
        "BOLD|rec2|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tunknown\tTTAA\n",
        encoding="utf-8",
    )
    train_ids = tmp_path / "train_ids.txt"
    train_ids.write_text("BOLD|rec1|x\n", encoding="utf-8")
    val_ids = tmp_path / "val_ids.txt"
    val_ids.write_text("BOLD|rec2|x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Finest configured rank has no valid training labels"):
        run_training(
            data=data,
            train_ids=train_ids,
            val_ids=val_ids,
            params=TrainingParams(batch_size=1),
            output_dir=tmp_path / "out",
        )


def test_run_training_passes_loaded_rows_to_train_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Local fixture so both splits carry a valid finest-rank (genus) label; run_training now
    # fails fast when the validation split has no usable finest-rank label.
    data = tmp_path / "co1_taxonomy.tsv"
    data.write_text(
        "ID\tphylum\tclass\torder\tfamily\tgenus\tsequence\n"
        "BOLD|rec1|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tAedes\tACGT\n"
        "BOLD|rec2|x\tArthropoda\tInsecta\tDiptera\tCulicidae\tCulex\tTTAA\n",
        encoding="utf-8",
    )
    train_ids = tmp_path / "train_ids.txt"
    train_ids.write_text("BOLD|rec1|x\n", encoding="utf-8")
    val_ids = tmp_path / "val_ids.txt"
    val_ids.write_text("BOLD|rec2|x\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_train_model(**kwargs) -> None:
        captured.update(kwargs)

    fake_module = ModuleType("taxonomy_classifier_mlops.training._omni_model")
    fake_module.train_model = _fake_train_model  # type: ignore[attr-defined]
    # Patch both the sys.modules entry and the parent package attribute so the fake is picked up
    # regardless of whether the real submodule was already imported by an earlier test
    # (``from ._omni_model import train_model`` resolves via the parent when it is cached).
    import taxonomy_classifier_mlops.training as _training_pkg

    monkeypatch.setitem(sys.modules, "taxonomy_classifier_mlops.training._omni_model", fake_module)
    monkeypatch.setattr(_training_pkg, "_omni_model", fake_module, raising=False)

    run_training(
        data=data,
        train_ids=train_ids,
        val_ids=val_ids,
        params=TrainingParams(batch_size=1),
        output_dir=tmp_path / "out",
    )

    assert "train_rows" in captured
    assert "val_rows" in captured
    train_rows = captured["train_rows"]
    val_rows = captured["val_rows"]
    assert isinstance(train_rows, list)
    assert isinstance(val_rows, list)
    assert [row["parsed_id"] for row in train_rows] == ["rec1"]
    assert [row["parsed_id"] for row in val_rows] == ["rec2"]
