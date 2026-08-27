"""Tests for the pipeline provenance sidecar (lineage.json)."""

import json
from pathlib import Path

import pytest

from taxonomy_classifier_mlops.pipelines.lineage import (
    LINEAGE_FILENAME,
    read_upstream,
    run_context,
    write_lineage,
)


@pytest.mark.unit
def test_run_context_reads_azureml_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZUREML_RUN_ID", "child-123")
    monkeypatch.setenv("AZUREML_ROOT_RUN_ID", "pipeline-abc")
    monkeypatch.setenv("AZUREML_ARM_WORKSPACE_NAME", "mlws-ai-seq-dev")
    monkeypatch.delenv("AZUREML_ARM_SUBSCRIPTION", raising=False)
    context = run_context()
    assert context["run_id"] == "child-123"
    assert context["root_run_id"] == "pipeline-abc"
    assert context["workspace"] == "mlws-ai-seq-dev"
    assert "subscription_id" not in context  # absent env keys are omitted


@pytest.mark.unit
def test_run_context_empty_outside_azureml(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in ("AZUREML_RUN_ID", "AZUREML_ROOT_RUN_ID", "AZUREML_ARM_WORKSPACE_NAME"):
        monkeypatch.delenv(env, raising=False)
    assert run_context() == {}


@pytest.mark.unit
def test_write_lineage_writes_expected_record(tmp_path: Path) -> None:
    record = write_lineage(
        tmp_path,
        stage="dataset",
        inputs={"raw": "azureml://.../COI-5P"},
        outputs={"curated_records": 42},
        config={"refdb_snapshot": "2026-03-27", "dataset_params_hash": "deadbeef"},
    )
    on_disk = json.loads((tmp_path / LINEAGE_FILENAME).read_text())
    assert on_disk == record
    assert on_disk["stage"] == "dataset"
    assert on_disk["schema_version"] == 1
    assert on_disk["config"]["dataset_params_hash"] == "deadbeef"
    assert on_disk["inputs"]["raw"].endswith("COI-5P")
    assert "generated_at" in on_disk
    assert "upstream" not in on_disk  # no upstream supplied


@pytest.mark.unit
def test_write_lineage_drops_empty_upstream(tmp_path: Path) -> None:
    record = write_lineage(tmp_path, stage="training", upstream={"model": None})
    assert "upstream" not in record


@pytest.mark.unit
def test_read_upstream_from_folder_file_and_missing(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    write_lineage(model_dir, stage="training", config={"base_model": "Omni-DNA-20M"})

    # From the artifact folder (as inference receives the mounted model root).
    from_folder = read_upstream(model_dir)
    assert from_folder is not None and from_folder["stage"] == "training"

    # From the sidecar file directly.
    from_file = read_upstream(model_dir / LINEAGE_FILENAME)
    assert from_file == from_folder

    # Missing sidecar and None path both yield None (provenance is additive, not required).
    assert read_upstream(tmp_path / "empty") is None
    assert read_upstream(None) is None


@pytest.mark.unit
def test_read_upstream_finds_best_model_subfolder(tmp_path: Path) -> None:
    # Training may root the sidecar under best_model/; read_upstream must still find it.
    write_lineage(tmp_path / "best_model", stage="training")
    assert read_upstream(tmp_path) is not None


@pytest.mark.unit
def test_lineage_chains_model_into_inference(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    write_lineage(
        model_dir,
        stage="training",
        config={"base_model": "Omni-DNA-20M", "preprocessing_config_hash": "abc123"},
    )
    predictions_dir = tmp_path / "predictions"
    record = write_lineage(
        predictions_dir,
        stage="inference",
        inputs={"model": str(model_dir)},
        outputs={"prediction_count": 7},
        upstream={"model": read_upstream(model_dir)},
    )
    # The predictions sidecar embeds the model lineage, so the artifact is self-describing.
    assert record["upstream"]["model"]["stage"] == "training"
    assert record["upstream"]["model"]["config"]["preprocessing_config_hash"] == "abc123"
