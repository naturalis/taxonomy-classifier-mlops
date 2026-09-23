"""CI-light tests for the inference pipeline's torch-free helpers.

The heavy scorer (:mod:`taxonomy_classifier_mlops.inference._omni_infer`) needs
torch and is exercised by the smoke suite; these tests cover the pure-Python
orchestration that runs in CI-light.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from taxonomy_classifier_mlops.inference.pipeline import (
    _load_model_preprocessing,
    _ranks_from_encoders,
    _resolve_label_encoders_path,
    _resolve_model_dir,
    _write_predictions,
    run_inference,
)
from taxonomy_classifier_mlops.pipelines.contracts import InferenceParams, PredictionRecord

pytestmark = pytest.mark.unit


def test_resolve_model_dir_accepts_folder_with_model_pt(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"stub")
    (tmp_path / "label_encoders.json").write_text("{}", encoding="utf-8")
    assert _resolve_model_dir(tmp_path) == tmp_path


def test_resolve_model_dir_accepts_best_model_subfolder(tmp_path: Path) -> None:
    best = tmp_path / "best_model"
    best.mkdir()
    (best / "model.pt").write_bytes(b"stub")
    (best / "label_encoders.json").write_text("{}", encoding="utf-8")
    assert _resolve_model_dir(tmp_path) == best


def test_resolve_model_dir_accepts_split_best_model_layout(tmp_path: Path) -> None:
    best = tmp_path / "best_model"
    best.mkdir()
    (best / "model.pt").write_bytes(b"stub")
    (tmp_path / "label_encoders.json").write_text("{}", encoding="utf-8")
    assert _resolve_model_dir(tmp_path) == best


def test_resolve_label_encoders_path_falls_back_to_parent(tmp_path: Path) -> None:
    best = tmp_path / "best_model"
    best.mkdir()
    (tmp_path / "label_encoders.json").write_text("{}", encoding="utf-8")

    assert _resolve_label_encoders_path(best) == tmp_path / "label_encoders.json"


def test_resolve_model_dir_missing_artifact_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="label_encoders.json"):
        _resolve_model_dir(tmp_path)


def test_resolve_model_dir_requires_label_encoders_json(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"stub")
    with pytest.raises(FileNotFoundError, match="label_encoders.json"):
        _resolve_model_dir(tmp_path)


def test_ranks_from_encoders_orders_coarse_to_fine_and_drops_unknown() -> None:
    encoders = {
        "genus": {"Aedes": 0},
        "phylum": {"Arthropoda": 0},
        "family": {"Culicidae": 0},
        "not_a_rank": {"x": 0},
    }
    assert _ranks_from_encoders(encoders) == ("phylum", "family", "genus")


def test_ranks_from_encoders_rejects_no_supported_ranks() -> None:
    with pytest.raises(ValueError, match="no supported taxonomic ranks"):
        _ranks_from_encoders({"not_a_rank": {"x": 0}})


def test_load_model_preprocessing_reads_config_when_present(tmp_path: Path) -> None:
    (tmp_path / "preprocessing_config.json").write_text(
        json.dumps({"taxonomy_cleaning": "unite_legacy_v1"}), encoding="utf-8"
    )
    loaded = _load_model_preprocessing(tmp_path)
    assert loaded == {"config": {"taxonomy_cleaning": "unite_legacy_v1"}}


def test_load_model_preprocessing_absent_returns_none(tmp_path: Path) -> None:
    assert _load_model_preprocessing(tmp_path) is None


def test_load_model_preprocessing_falls_back_to_parent_for_best_model(tmp_path: Path) -> None:
    best = tmp_path / "best_model"
    best.mkdir()
    (tmp_path / "preprocessing_config.json").write_text(
        json.dumps({"taxonomy_cleaning": "unite_legacy_v1"}), encoding="utf-8"
    )

    loaded = _load_model_preprocessing(best)
    assert loaded == {"config": {"taxonomy_cleaning": "unite_legacy_v1"}}


def test_write_predictions_emits_round_trippable_jsonl(tmp_path: Path) -> None:
    def _make_record(record_id: str, genus: str) -> PredictionRecord:
        fields = PredictionRecord.model_fields
        if "predicted_taxonomy" in fields:
            return PredictionRecord.model_validate(
                {
                    "id": record_id,
                    "predicted_taxonomy": {"genus": genus},
                    "ground_truth_taxonomy": {"genus": genus},
                    "confidence_per_level": {"genus": 0.9},
                }
            )
        return PredictionRecord.model_validate(
            {
                "id": record_id,
                "taxonomy": {"genus": genus},
                "confidence_per_level": {"genus": 0.9},
                "source": "h3:1",
            }
        )

    records = [
        _make_record("rec1", "Aedes"),
        _make_record("rec2", "unknown"),
    ]
    out = _write_predictions(records, tmp_path / "preds")

    assert out.name == "predictions.jsonl"
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert PredictionRecord.model_validate_json(lines[0]) == records[0]


def test_run_inference_missing_model_raises_before_torch_import(tmp_path: Path) -> None:
    # No model.pt under the model dir -> fails fast without importing torch.
    with pytest.raises(FileNotFoundError, match="model.pt"):
        run_inference(
            model=tmp_path / "model",
            data=tmp_path / "data.tsv",
            params=InferenceParams(model_ref="h3:1"),
            predictions_dir=tmp_path / "out",
        )


def test_run_inference_forwards_model_ref_to_scorer(monkeypatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.pt").write_bytes(b"stub")
    (model_dir / "label_encoders.json").write_text(
        json.dumps({"genus": {"Aedes": 0}}), encoding="utf-8"
    )
    data_path = tmp_path / "data.tsv"
    data_path.write_text("id\tsequence\nrow1\tACGT\n", encoding="utf-8")

    monkeypatch.setattr(
        "taxonomy_classifier_mlops.inference.pipeline.read_taxonomy_rows",
        lambda *_args, **_kwargs: [{"id": "row1", "sequence": "ACGT", "genus": "Aedes"}],
    )

    captured: dict[str, object] = {}

    def _fake_score_rows(*, model_source: str, **kwargs):
        captured["model_source"] = model_source
        captured["rows"] = kwargs["rows"]
        return []

    fake_module = types.SimpleNamespace(score_rows=_fake_score_rows)
    monkeypatch.setitem(sys.modules, "taxonomy_classifier_mlops.inference._omni_infer", fake_module)

    run_inference(
        model=model_dir,
        data=data_path,
        params=InferenceParams(model_ref="h3-model:7"),
        predictions_dir=tmp_path / "out",
    )

    assert captured["model_source"] == "h3-model:7"
