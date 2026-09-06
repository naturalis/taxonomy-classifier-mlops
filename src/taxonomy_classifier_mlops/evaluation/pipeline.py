import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from taxonomy_classifier_mlops.evaluation.metrics import Metric
from taxonomy_classifier_mlops.evaluation.metricsfactory import MetricsFactory
from taxonomy_classifier_mlops.pipelines.contracts import (
    SUPPORTED_TAXONOMIC_LEVELS,
    EvaluationParams,
    TaxonomyRecord,
)
from taxonomy_classifier_mlops.preprocessing.taxonomy import get_cleaner

logger = logging.getLogger(__name__)


def _get_active_levels(levels: Iterable[str]) -> list[str]:
    return [lvl for lvl in SUPPORTED_TAXONOMIC_LEVELS if lvl in levels]


def _resolve_stream_path(path: Path) -> Path:
    """Resolve a stream path that may be a file or an output folder.

    Upstream stages (for example inference) emit a ``uri_folder`` containing a single
    file, but Azure ML cannot sub-path that folder into a ``uri_file`` input, so a
    chained pipeline binds the folder here. When ``path`` is a directory, prefer a
    ``predictions.jsonl`` member, else fall back to the sole ``*.jsonl`` or ``*.tsv`` file; a file
    path is returned unchanged.
    """
    if not path.is_dir():
        return path
    preferred = path / "predictions.jsonl"
    if preferred.is_file():
        return preferred
    files = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.tsv"))
    if len(files) == 1:
        return files[0]
    if not files:
        raise FileNotFoundError(f"no .jsonl or .tsv stream found in directory {path}")
    raise ValueError(
        f"ambiguous stream in {path}: {[p.name for p in files]}; "
        "expected a single file or a predictions.jsonl"
    )


def _build_taxonomy_lookup(
    truth_df: pd.DataFrame, taxonomic_levels: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    ordered_levels = _get_active_levels(taxonomic_levels)

    lookup = {}
    for _, row in truth_df.iterrows():
        for i in range(1, len(ordered_levels)):
            child_rank = ordered_levels[i]
            parent_rank = ordered_levels[i - 1]

            child_val = str(row.get(child_rank, "")).strip()
            parent_val = str(row.get(parent_rank, "")).strip()

            if (
                child_val
                and parent_val
                and child_val.lower() != "unknown"
                and parent_val.lower() != "unknown"
            ):
                if child_val not in lookup:
                    lookup[child_val] = {}
                lookup[child_val][parent_rank] = parent_val
    return lookup


def _sanitize(
    pred_record: TaxonomyRecord,
    truth_record: TaxonomyRecord,
    taxonomic_levels: list[str],
    cleaner: Any,
) -> tuple[dict[str, str], dict[str, str], dict[str, bool]]:
    sanitized_preds = {}
    sanitized_truth = {}

    for level in taxonomic_levels:
        p = pred_record.taxonomy.get(level)
        t = truth_record.taxonomy.get(level)
        sanitized_preds[level] = "unknown" if cleaner.is_unknown(p or "") else str(p).strip()
        sanitized_truth[level] = "unknown" if cleaner.is_unknown(t or "") else str(t).strip()

    known_mask = {level: sanitized_truth[level] != "unknown" for level in taxonomic_levels}
    return sanitized_preds, sanitized_truth, known_mask


def _evaluate_stream(
    predictions_path: Path,
    truth_dict: dict[str, TaxonomyRecord],
    taxonomic_levels: list[str],
    cleaner: Any,
    metrics: list[Metric],
    records_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    matched_any = False
    is_tsv = predictions_path.suffix.lower() == ".tsv"
    records_handle = open(records_path, "w", encoding="utf-8") if records_path else None
    try:
        with open(predictions_path, "r", encoding="utf-8") as f:
            headers = None
            if is_tsv:
                first_line = f.readline().strip()
                if first_line:
                    headers = first_line.split("\t")
            for line in f:
                if not line.strip():
                    continue
                if is_tsv:
                    cells = line.strip().split("\t")
                    row = dict(zip(headers or [], cells))
                    taxonomy = {
                        k: v for k, v in row.items() if k in SUPPORTED_TAXONOMIC_LEVELS and v
                    }
                    pred_record = TaxonomyRecord(id=row.get("id", ""), taxonomy=taxonomy)
                else:
                    pred_record = TaxonomyRecord.model_validate_json(line)
                if pred_record.id not in truth_dict:
                    continue

                matched_any = True
                truth_record = truth_dict[pred_record.id]
                p, t, k = _sanitize(pred_record, truth_record, taxonomic_levels, cleaner)
                confidence = pred_record.confidence_per_level or {}

                for m in metrics:
                    m.update(p, t, confidence, k)

                # One JSON object per non-empty (matched) evaluation record for error analysis.
                if records_handle is not None:
                    records_handle.write(
                        json.dumps(
                            {
                                "id": pred_record.id,
                                "levels": {
                                    level: {
                                        "predicted": p[level],
                                        "truth": t[level],
                                        "correct": p[level] == t[level],
                                        "known": k[level],
                                        "confidence": confidence.get(level),
                                    }
                                    for level in taxonomic_levels
                                },
                            }
                        )
                        + "\n"
                    )
    finally:
        if records_handle is not None:
            records_handle.close()

    if not matched_any:
        raise ValueError(f"No prediction IDs in {predictions_path.name} matched the ground truth.")

    # Return both the full result dicts and each metric's comparable projection (headline +
    # per-rank series), so the report carries a schema-stable view for cross-run comparison.
    raw: dict[str, Any] = {}
    comparable: dict[str, dict[str, float]] = {}
    for metric in metrics:
        res = metric.result()
        raw[metric.name] = res
        comparable[metric.name] = metric.comparable(res)
    return raw, comparable


def _peek_model_ref(predictions_path: Path) -> str | None:
    """Return the ``source`` of the first prediction record (the model ref), or None.

    TSV prediction streams carry no provenance, and a malformed first line is treated as absent
    rather than fatal, since this is best-effort metadata.
    """
    if predictions_path.suffix.lower() == ".tsv":
        return None
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    return TaxonomyRecord.model_validate_json(line).source
                except ValueError:
                    return None
    return None


def _write_eval_metadata(
    metadata_dir: Path,
    *,
    predictions: Path,
    expected_labels: Path,
    params: EvaluationParams,
    n_expected: int,
) -> None:
    """Write ``eval_metadata.json`` so each run self-describes for cross-run comparison.

    ``git_commit`` is best-effort from the CI environment (empty in a local run); ``model_ref``
    is read from the first prediction record's provenance.
    """
    git_commit = (
        os.environ.get("GIT_COMMIT")
        or os.environ.get("GITHUB_SHA")
        or os.environ.get("BUILD_SOURCEVERSION")
    )
    metadata = {
        "predictions_ref": predictions.name,
        "expected_labels_ref": expected_labels.name,
        "model_ref": _peek_model_ref(predictions),
        "metrics": list(params.metrics),
        "taxonomic_levels": list(params.taxonomic_levels),
        "n_expected": n_expected,
        "git_commit": git_commit,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (metadata_dir / "eval_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def run_evaluation(
    *,
    predictions: Path,
    expected_labels: Path,
    params: EvaluationParams,
    report_dir: Path,
) -> None:
    """Score model predictions against expected labels and write a metrics report.

    ``expected_labels`` is the reference set predictions are scored against; it can come from
    any labelled dataset (verified ground truth, a curated reference table, another classifier's
    output). It is required: a supplied path that does not resolve to an existing file raises
    ``FileNotFoundError`` rather than silently degrading, so a typo or a broken mount surfaces
    instead of producing a plausible-looking but meaningless report.
    """
    logger.info("Starting evaluation stage...")

    # Chained pipelines bind upstream uri_folder outputs here; resolve to the JSONL/TSV file.
    predictions = _resolve_stream_path(predictions)
    expected_labels = _resolve_stream_path(expected_labels)
    if not expected_labels.exists():
        raise FileNotFoundError(f"Expected-labels file does not exist: {expected_labels}")

    taxonomic_levels = _get_active_levels(params.taxonomic_levels)
    logger.info(f"Evaluating active levels: {taxonomic_levels}")

    if report_dir.suffix:
        report_dir.parent.mkdir(parents=True, exist_ok=True)
        report_path = report_dir
    else:
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "evaluation_report.json"

    truth_dict: dict[str, TaxonomyRecord] = {}
    is_tsv = expected_labels.suffix.lower() == ".tsv"
    with open(expected_labels, "r", encoding="utf-8") as f:
        headers = None
        if is_tsv:
            first_line = f.readline().strip()
            if first_line:
                headers = first_line.split("\t")
        for line in f:
            if line.strip():
                if is_tsv:
                    cells = line.strip().split("\t")
                    row = dict(zip(headers or [], cells))
                    taxonomy = {
                        k: v for k, v in row.items() if k in SUPPORTED_TAXONOMIC_LEVELS and v
                    }
                    record = TaxonomyRecord(id=row.get("id", ""), taxonomy=taxonomy)
                else:
                    record = TaxonomyRecord.model_validate_json(line)
                truth_dict[record.id] = record

    truth_records = [record.taxonomy for record in truth_dict.values()]
    truth_df = pd.DataFrame(truth_records)
    taxonomy_lookup = _build_taxonomy_lookup(truth_df, tuple(taxonomic_levels))

    cleaner = get_cleaner("default_v1")
    factory = MetricsFactory(
        taxonomic_levels=taxonomic_levels,
        taxonomy_tree=taxonomy_lookup,
    )

    # Per-record evaluation detail (one JSON object per non-empty/matched record) lives beside
    # the aggregate report, for error analysis (per-rank predicted/truth/correct/confidence).
    records_dir = report_path.parent
    model_records_path = records_dir / "model_evaluation_records.jsonl"

    logger.info("Evaluating model predictions...")
    model_metrics, comparable_metrics = _evaluate_stream(
        predictions,
        truth_dict,
        taxonomic_levels,
        cleaner,
        factory.create_metrics(list(params.metrics)),
        records_path=model_records_path,
    )

    logger.info("Aggregating metrics...")
    final_report = {
        "model_metrics": model_metrics,
        "comparable_metrics": comparable_metrics,
        "record_files": {"model": model_records_path.name},
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=4)

    _write_eval_metadata(
        records_dir,
        predictions=predictions,
        expected_labels=expected_labels,
        params=params,
        n_expected=len(truth_dict),
    )

    logger.info(f"Evaluation complete! Report saved to {report_path}")
