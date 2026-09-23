"""Tests for the cross-run comparison report (model/data version dashboards)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from taxonomy_classifier_mlops.reporting import (
    ComparisonSpec,
    RunRef,
    generate_report,
    materialize_runs,
)
from taxonomy_classifier_mlops.reporting.comparison import (
    LoadedRun,
    collect_warnings,
    compute_deltas,
    headline_table,
    load_run,
    metric_keys,
)
from taxonomy_classifier_mlops.reporting.records import (
    CALIBRATION_EDGES,
    Cell,
    calibration_curve,
    pairwise_change,
    per_rank_known_accuracy,
)


def _write_run(
    run_dir: Path,
    comparable: dict[str, dict[str, float]],
    *,
    metrics: tuple[str, ...] = ("f1",),
    levels: tuple[str, ...] = ("genus", "species"),
    model_ref: str = "m:1",
    expected: str = "co1@1",
    records: list[dict] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    record_files: dict[str, str] = {}
    if records is not None:
        (run_dir / "model_evaluation_records.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )
        record_files = {"model": "model_evaluation_records.jsonl"}
    (run_dir / "evaluation_report.json").write_text(
        json.dumps(
            {
                "model_metrics": {},
                "comparable_metrics": comparable,
                "record_files": record_files,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "eval_metadata.json").write_text(
        json.dumps(
            {
                "model_ref": model_ref,
                "expected_labels_ref": expected,
                "metrics": list(metrics),
                "taxonomic_levels": list(levels),
                "git_commit": "abc123",
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )


def _loaded(label: str, comparable: dict[str, dict[str, float]], **kw: object) -> LoadedRun:
    return LoadedRun(
        label=label,
        model_version=kw.get("model_version"),  # type: ignore[arg-type]
        data_version=kw.get("data_version"),  # type: ignore[arg-type]
        comparable=comparable,
        metrics=kw.get("metrics", ("f1",)),  # type: ignore[arg-type]
        taxonomic_levels=kw.get("levels", ("genus", "species")),  # type: ignore[arg-type]
        model_ref=kw.get("model_ref"),  # type: ignore[arg-type]
        git_commit=kw.get("git_commit"),  # type: ignore[arg-type]
        created_at=kw.get("created_at"),  # type: ignore[arg-type]
    )


@pytest.mark.unit
def test_load_run_reads_report_and_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "e0"
    _write_run(run_dir, {"f1_metrics": {"headline": 0.8, "genus": 0.9}}, model_ref="m:3")
    loaded = load_run(RunRef(label="e0", report_dir=str(run_dir)))
    assert loaded.model_version == "m:3"  # falls back to eval_metadata.model_ref
    assert loaded.comparable["f1_metrics"]["headline"] == 0.8
    assert loaded.metrics == ("f1",)


@pytest.mark.unit
def test_run_ref_override_wins_over_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "e0"
    _write_run(run_dir, {"f1_metrics": {"headline": 0.8}}, model_ref="m:3")
    loaded = load_run(RunRef(label="e0", report_dir=str(run_dir), model_version="explicit"))
    assert loaded.model_version == "explicit"


@pytest.mark.unit
def test_load_run_missing_report_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="evaluation_report.json"):
        load_run(RunRef(label="x", report_dir=str(tmp_path / "nope")))


@pytest.mark.unit
def test_metric_keys_canonical_order() -> None:
    run = _loaded(
        "a",
        {"over_classification_rates": {"headline": 0.1}, "f1_metrics": {"headline": 0.8}},
    )
    assert metric_keys([run]) == ["f1_metrics", "over_classification_rates"]


@pytest.mark.unit
def test_headline_table_values() -> None:
    a = _loaded("a", {"f1_metrics": {"headline": 0.8}})
    b = _loaded("b", {"f1_metrics": {"headline": 0.6}})
    table = headline_table([a, b], ["f1_metrics"])
    assert table[0]["values"]["f1_metrics"] == 0.8
    assert table[1]["values"]["f1_metrics"] == 0.6


@pytest.mark.unit
def test_compute_deltas_versus_baseline() -> None:
    a = _loaded("a", {"f1_metrics": {"headline": 0.8}})
    b = _loaded("b", {"f1_metrics": {"headline": 0.9}})
    deltas = compute_deltas([a, b], ["f1_metrics"], baseline_label="a")
    assert deltas["f1_metrics"]["a"] == pytest.approx(0.0)
    assert deltas["f1_metrics"]["b"] == pytest.approx(0.1)


@pytest.mark.unit
def test_compute_deltas_unknown_baseline_raises() -> None:
    a = _loaded("a", {"f1_metrics": {"headline": 0.8}})
    with pytest.raises(ValueError, match="baseline run 'nope' not found"):
        compute_deltas([a], ["f1_metrics"], baseline_label="nope")


@pytest.mark.unit
def test_comparison_spec_rejects_duplicate_labels() -> None:
    # Labels key deltas, record maps, and chart traces; duplicates would overwrite data.
    with pytest.raises(ValueError, match="run labels must be unique"):
        ComparisonSpec(
            runs=(
                RunRef(label="dup", report_dir="a"),
                RunRef(label="dup", report_dir="b"),
            )
        )


@pytest.mark.unit
def test_comparison_spec_rejects_baseline_not_in_runs() -> None:
    with pytest.raises(ValueError, match="must match one of the run labels"):
        ComparisonSpec(
            baseline="missing",
            runs=(RunRef(label="a", report_dir="a"),),
        )


@pytest.mark.unit
def test_generate_report_escapes_script_in_run_label(tmp_path: Path) -> None:
    # A run label containing markup must never break out of the embedded JSON script.
    evil = "x</script><script>alert(1)</script>"
    _write_run(tmp_path / "run", {"f1_metrics": {"headline": 0.8, "genus": 0.9}})
    spec = ComparisonSpec(runs=(RunRef(label=evil, report_dir=str(tmp_path / "run")),))
    html = generate_report(spec)

    assert "<script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html  # the label was escaped inside the JSON payload


@pytest.mark.unit
def test_collect_warnings_flags_mismatched_levels_and_data() -> None:
    a = _loaded("a", {"f1_metrics": {"headline": 0.8}}, levels=("genus",), data_version="d1")
    b = _loaded(
        "b", {"f1_metrics": {"headline": 0.7}}, levels=("genus", "species"), data_version="d2"
    )
    warnings = collect_warnings([a, b])
    assert any("taxonomic levels" in w for w in warnings)
    assert any("data versions" in w for w in warnings)


@pytest.mark.unit
def test_collect_warnings_none_when_aligned() -> None:
    a = _loaded("a", {"f1_metrics": {"headline": 0.8}}, levels=("genus",), data_version="d1")
    b = _loaded("b", {"f1_metrics": {"headline": 0.7}}, levels=("genus",), data_version="d1")
    assert collect_warnings([a, b]) == []


@pytest.mark.unit
def test_generate_report_html_is_self_contained(tmp_path: Path) -> None:
    _write_run(tmp_path / "frozen", {"f1_metrics": {"headline": 0.8, "genus": 0.9, "species": 0.7}})
    _write_run(
        tmp_path / "finetune", {"f1_metrics": {"headline": 0.85, "genus": 0.92, "species": 0.78}}
    )
    spec = ComparisonSpec(
        title="CO1 E0 comparison",
        baseline="frozen",
        runs=(
            RunRef(label="frozen", report_dir=str(tmp_path / "frozen")),
            RunRef(label="finetune", report_dir=str(tmp_path / "finetune")),
        ),
    )
    html = generate_report(spec)

    assert "CO1 E0 comparison" in html
    assert "Plotly.newPlot" in html
    assert 'id="charts"' in html
    assert "Change vs baseline" in html  # baseline set -> delta section present
    # The only external resource is the Plotly CDN (self-contained otherwise).
    assert "https://cdn.plot.ly" in html
    assert html.count("https://") == 1


@pytest.mark.unit
def test_per_rank_known_accuracy_masks_unknowns() -> None:
    records = {
        "s1": {"genus": Cell(True, True, None)},
        "s2": {"genus": Cell(True, False, None)},
        "s3": {"genus": Cell(False, False, None)},  # unknown truth -> excluded
    }
    acc = per_rank_known_accuracy(records, ["genus"])
    assert acc["genus"]["n_known"] == 2
    assert acc["genus"]["n_correct"] == 1
    assert acc["genus"]["accuracy"] == pytest.approx(0.5)


@pytest.mark.unit
def test_pairwise_change_counts_fixed_and_regressed() -> None:
    base = {
        "s1": {"genus": Cell(True, False, None)},
        "s2": {"genus": Cell(True, True, None)},
        "s3": {"genus": Cell(True, True, None)},
    }
    other = {
        "s1": {"genus": Cell(True, True, None)},  # fixed
        "s2": {"genus": Cell(True, False, None)},  # regressed
        "s3": {"genus": Cell(True, True, None)},  # both correct
    }
    change = pairwise_change(base, other, ["genus"])["genus"]
    assert change["fixed"] == 1
    assert change["regressed"] == 1
    assert change["both_correct"] == 1
    assert change["n_shared"] == 3


@pytest.mark.unit
def test_generate_report_includes_record_section(tmp_path: Path) -> None:
    _write_run(
        tmp_path / "a",
        {"f1_metrics": {"headline": 0.8, "genus": 0.9}},
        records=[
            {"id": "s1", "levels": {"genus": {"correct": True, "known": True}}},
            {"id": "s2", "levels": {"genus": {"correct": False, "known": True}}},
        ],
    )
    _write_run(
        tmp_path / "b",
        {"f1_metrics": {"headline": 0.85, "genus": 0.92}},
        records=[
            {"id": "s1", "levels": {"genus": {"correct": True, "known": True}}},
            {"id": "s2", "levels": {"genus": {"correct": True, "known": True}}},  # fixed
        ],
    )
    spec = ComparisonSpec(
        baseline="a",
        runs=(
            RunRef(label="a", report_dir=str(tmp_path / "a")),
            RunRef(label="b", report_dir=str(tmp_path / "b")),
        ),
    )
    html = generate_report(spec)
    assert "Record-level analysis" in html
    assert "Per-id change vs baseline" in html
    assert "Confidence calibration" not in html  # no per-record confidence -> no calibration
    assert html.count("https://") == 1  # still self-contained


@pytest.mark.unit
def test_calibration_curve_bins_accuracy_by_confidence() -> None:
    records = {
        "s1": {"genus": Cell(True, True, 0.95)},
        "s2": {"genus": Cell(True, False, 0.92)},
        "s3": {"genus": Cell(True, True, 0.15)},
        "s4": {"genus": Cell(False, True, 0.99)},  # unknown -> excluded
    }
    bins = calibration_curve(records, "genus", CALIBRATION_EDGES)
    assert bins[-1]["n"] == 2  # [0.9, 1.0]: s1, s2
    assert bins[-1]["accuracy"] == pytest.approx(0.5)
    assert bins[1]["n"] == 1  # [0.1, 0.2): s3
    assert bins[1]["accuracy"] == pytest.approx(1.0)
    assert bins[5]["accuracy"] is None  # empty bin


@pytest.mark.unit
def test_generate_report_includes_calibration_with_confidence(tmp_path: Path) -> None:
    _write_run(
        tmp_path / "a",
        {"f1_metrics": {"headline": 0.8, "genus": 0.9}},
        records=[
            {"id": "s1", "levels": {"genus": {"correct": True, "known": True, "confidence": 0.95}}},
            {"id": "s2", "levels": {"genus": {"correct": False, "known": True, "confidence": 0.4}}},
        ],
    )
    spec = ComparisonSpec(runs=(RunRef(label="a", report_dir=str(tmp_path / "a")),))
    html = generate_report(spec)
    assert "Confidence calibration" in html
    assert "cal-charts" in html
    assert html.count("https://") == 1  # still self-contained


@pytest.mark.unit
def test_run_ref_requires_a_source() -> None:
    with pytest.raises(ValueError, match="exactly one of report_dir or aml_job"):
        RunRef(label="x")


@pytest.mark.unit
def test_run_ref_rejects_both_sources() -> None:
    with pytest.raises(ValueError, match="exactly one of report_dir or aml_job"):
        RunRef(label="x", report_dir="runs/x", aml_job="job-1")


@pytest.mark.unit
def test_materialize_runs_downloads_and_rewrites(tmp_path: Path) -> None:
    # A "remote" fixture the fake downloader copies in under a nested output folder, exercising
    # the evaluation_report.json search.
    remote = tmp_path / "remote"
    _write_run(remote, {"f1_metrics": {"headline": 0.8, "genus": 0.9}})

    def fake_downloader(job_name: str, dest: Path) -> None:
        target = dest / "named-outputs" / "report"
        target.mkdir(parents=True)
        for src in remote.iterdir():
            (target / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    spec = ComparisonSpec(runs=(RunRef(label="a", aml_job="job-123"),))
    resolved = materialize_runs(spec, tmp_path / "work", fake_downloader)

    run = resolved.runs[0]
    assert run.aml_job is None
    assert run.report_dir.endswith("report")
    # The resolved spec renders end-to-end from the downloaded artifacts.
    assert "Headline metrics" in generate_report(resolved)
