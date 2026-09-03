"""Tests for the evaluation pipeline stream-path resolution (pipeline handoff)."""

import json
from pathlib import Path

import pytest

from taxonomy_classifier_mlops.evaluation.pipeline import _resolve_stream_path, run_evaluation
from taxonomy_classifier_mlops.pipelines.contracts import EvaluationParams


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


@pytest.mark.unit
def test_resolve_stream_path_passthrough_file(tmp_path: Path) -> None:
    f = tmp_path / "stream.jsonl"
    f.write_text("{}\n", encoding="utf-8")
    assert _resolve_stream_path(f) == f


@pytest.mark.unit
def test_resolve_stream_path_prefers_predictions_jsonl(tmp_path: Path) -> None:
    (tmp_path / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "other.jsonl").write_text("{}\n", encoding="utf-8")
    assert _resolve_stream_path(tmp_path) == tmp_path / "predictions.jsonl"


@pytest.mark.unit
def test_resolve_stream_path_single_jsonl_fallback(tmp_path: Path) -> None:
    only = tmp_path / "baseline.jsonl"
    only.write_text("{}\n", encoding="utf-8")
    assert _resolve_stream_path(tmp_path) == only


@pytest.mark.unit
def test_resolve_stream_path_empty_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _resolve_stream_path(tmp_path)


@pytest.mark.unit
def test_resolve_stream_path_ambiguous_dir_raises(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _resolve_stream_path(tmp_path)


@pytest.mark.integration
def test_run_evaluation_accepts_predictions_folder(tmp_path: Path) -> None:
    # Predictions arrive as an inference-style uri_folder containing predictions.jsonl.
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    prediction_records = [
        {"id": "s1", "taxonomy": {"genus": "Aedes", "family": "Culicidae"}},
        {"id": "s2", "taxonomy": {"genus": "Culex", "family": "Culicidae"}},
    ]
    _write_jsonl(predictions_dir / "predictions.jsonl", prediction_records)

    baseline_records = [
        {"id": "s1", "taxonomy": {"genus": "Aedes", "family": "Culicidae"}},
        {"id": "s2", "taxonomy": {"genus": "Unknown", "family": "Unknown"}},
    ]
    baseline = tmp_path / "baseline.jsonl"
    _write_jsonl(baseline, baseline_records)

    truth_records = [
        {"id": "s1", "taxonomy": {"genus": "Aedes", "family": "Culicidae"}},
        {"id": "s2", "taxonomy": {"genus": "Anopheles", "family": "Culicidae"}},
    ]
    truth = tmp_path / "truth.jsonl"
    _write_jsonl(truth, truth_records)

    report_dir = tmp_path / "report"
    run_evaluation(
        predictions=predictions_dir,  # a folder, not a file
        baseline=baseline,
        params=EvaluationParams(taxonomic_levels=("genus", "family")),
        report_dir=report_dir,
        truth=truth,
    )
    assert (report_dir / "evaluation_report.json").exists()

    # Per-record evaluation detail: one JSON object per non-empty (matched) record.
    records_path = report_dir / "model_evaluation_records.jsonl"
    assert records_path.exists()
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in records}
    assert set(by_id) == {"s1", "s2"}  # both predictions matched a truth row
    assert by_id["s1"]["levels"]["genus"]["correct"] is True
    assert by_id["s2"]["levels"]["genus"] == {
        "predicted": "Culex",
        "truth": "Anopheles",
        "correct": False,
        "known": True,
        "confidence": None,
    }
    assert (report_dir / "baseline_evaluation_records.jsonl").exists()


@pytest.mark.integration
def test_run_evaluation_zero_model_truth_overlap_raises(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(predictions, [{"id": "s1", "taxonomy": {"genus": "Aedes"}}])
    baseline = tmp_path / "baseline.jsonl"
    _write_jsonl(baseline, [])
    truth = tmp_path / "truth.jsonl"
    _write_jsonl(truth, [{"id": "s2", "taxonomy": {"genus": "Culex"}}])

    with pytest.raises(
        ValueError, match="No prediction IDs in predictions.jsonl matched the ground truth."
    ):
        run_evaluation(
            predictions=predictions,
            baseline=baseline,
            params=EvaluationParams(taxonomic_levels=("genus",)),
            report_dir=tmp_path / "report",
            truth=truth,
        )


@pytest.mark.integration
def test_run_evaluation_zero_baseline_truth_overlap_raises(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(predictions, [{"id": "s1", "taxonomy": {"genus": "Aedes"}}])
    baseline = tmp_path / "baseline.jsonl"
    _write_jsonl(baseline, [{"id": "s3", "taxonomy": {"genus": "Aedes"}}])
    truth = tmp_path / "truth.jsonl"
    _write_jsonl(truth, [{"id": "s1", "taxonomy": {"genus": "Aedes"}}])

    with pytest.raises(
        ValueError, match="No prediction IDs in baseline.jsonl matched the ground truth."
    ):
        run_evaluation(
            predictions=predictions,
            baseline=baseline,
            params=EvaluationParams(taxonomic_levels=("genus",)),
            report_dir=tmp_path / "report",
            truth=truth,
        )
