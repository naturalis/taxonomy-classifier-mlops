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

    expected_labels_records = [
        {"id": "s1", "taxonomy": {"genus": "Aedes", "family": "Culicidae"}},
        {"id": "s2", "taxonomy": {"genus": "Anopheles", "family": "Culicidae"}},
    ]
    expected_labels = tmp_path / "expected_labels.jsonl"
    _write_jsonl(expected_labels, expected_labels_records)

    report_dir = tmp_path / "report"
    run_evaluation(
        predictions=predictions_dir,  # a folder, not a file
        expected_labels=expected_labels,
        params=EvaluationParams(taxonomic_levels=("genus", "family")),
        report_dir=report_dir,
    )
    assert (report_dir / "evaluation_report.json").exists()

    # Per-record evaluation detail: one JSON object per non-empty (matched) record.
    records_path = report_dir / "model_evaluation_records.jsonl"
    assert records_path.exists()
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in records}
    assert set(by_id) == {"s1", "s2"}  # both predictions matched an expected-label row
    assert by_id["s1"]["levels"]["genus"]["correct"] is True
    assert by_id["s2"]["levels"]["genus"] == {
        "predicted": "Culex",
        "truth": "Anopheles",
        "correct": False,
        "known": True,
        "confidence": None,
    }


@pytest.mark.integration
def test_run_evaluation_writes_comparable_metrics_and_metadata(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(
        predictions,
        [
            {"id": "s1", "taxonomy": {"genus": "Aedes"}, "source": "h3-omni:4"},
            {"id": "s2", "taxonomy": {"genus": "Culex"}, "source": "h3-omni:4"},
        ],
    )
    expected_labels = tmp_path / "expected_labels.jsonl"
    _write_jsonl(
        expected_labels,
        [
            {"id": "s1", "taxonomy": {"genus": "Aedes"}},
            {"id": "s2", "taxonomy": {"genus": "Anopheles"}},
        ],
    )

    report_dir = tmp_path / "report"
    run_evaluation(
        predictions=predictions,
        expected_labels=expected_labels,
        params=EvaluationParams(metrics=("f1", "confidence_binning"), taxonomic_levels=("genus",)),
        report_dir=report_dir,
    )

    report = json.loads((report_dir / "evaluation_report.json").read_text())
    assert "comparable_metrics" in report
    assert "headline" in report["comparable_metrics"]["f1_metrics"]  # f1 exposes a headline
    assert report["comparable_metrics"]["confidence_binning_metrics"] == {}  # opts out

    meta = json.loads((report_dir / "eval_metadata.json").read_text())
    assert meta["model_ref"] == "h3-omni:4"
    assert meta["expected_labels_ref"] == "expected_labels.jsonl"
    assert meta["metrics"] == ["f1", "confidence_binning"]
    assert meta["n_expected"] == 2


@pytest.mark.integration
def test_run_evaluation_missing_expected_labels_raises(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(predictions, [{"id": "s1", "taxonomy": {"genus": "Aedes"}}])

    with pytest.raises(FileNotFoundError, match="Expected-labels file does not exist"):
        run_evaluation(
            predictions=predictions,
            expected_labels=tmp_path / "missing_expected_labels.jsonl",
            params=EvaluationParams(taxonomic_levels=("genus",)),
            report_dir=tmp_path / "report",
        )


@pytest.mark.integration
def test_run_evaluation_zero_model_truth_overlap_raises(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(predictions, [{"id": "s1", "taxonomy": {"genus": "Aedes"}}])
    expected_labels = tmp_path / "expected_labels.jsonl"
    _write_jsonl(expected_labels, [{"id": "s2", "taxonomy": {"genus": "Culex"}}])

    with pytest.raises(
        ValueError, match="No prediction IDs in predictions.jsonl matched the ground truth."
    ):
        run_evaluation(
            predictions=predictions,
            expected_labels=expected_labels,
            params=EvaluationParams(taxonomic_levels=("genus",)),
            report_dir=tmp_path / "report",
        )
