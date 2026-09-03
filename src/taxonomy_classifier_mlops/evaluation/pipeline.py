import json
import logging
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
) -> dict[str, Any]:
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

    return {m.name: m.result() for m in metrics}


def run_evaluation(
    *,
    predictions: Path,
    baseline: Path,
    params: EvaluationParams,
    report_dir: Path,
    truth: Path | None = None,
) -> None:
    """Compare predictions to baselines and write a metrics report."""
    logger.info("Starting evaluation stage...")

    # Chained pipelines bind upstream uri_folder outputs here; resolve to the JSONL file.
    predictions = _resolve_stream_path(predictions)
    baseline = _resolve_stream_path(baseline)
    if truth is not None:
        truth = _resolve_stream_path(truth)

    taxonomic_levels = _get_active_levels(params.taxonomic_levels)
    logger.info(f"Evaluating active levels: {taxonomic_levels}")

    if report_dir.suffix:
        report_dir.parent.mkdir(parents=True, exist_ok=True)
        report_path = report_dir
    else:
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "evaluation_report.json"

    truth_dict = {}
    taxonomy_lookup = {}

    # If truth is missing, fallback to using baseline as the ground truth
    truth_source = truth if (truth and truth.exists()) else baseline

    if truth_source and truth_source.exists():
        if not (truth and truth.exists()):
            logger.warning("No truth file provided. Using baseline as ground truth for evaluation.")

        is_tsv = truth_source.suffix.lower() == ".tsv"
        with open(truth_source, "r", encoding="utf-8") as f:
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
    else:
        logger.warning("Neither truth nor baseline provided. Evaluation metrics will be empty.")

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
    model_metrics = _evaluate_stream(
        predictions,
        truth_dict,
        taxonomic_levels,
        cleaner,
        factory.create_metrics(list(params.metrics)),
        records_path=model_records_path,
    )

    baseline_metrics = {}
    record_files = {"model": model_records_path.name}
    if baseline.exists():
        logger.info("Evaluating baseline predictions...")
        baseline_records_path = records_dir / "baseline_evaluation_records.jsonl"
        baseline_metrics = _evaluate_stream(
            baseline,
            truth_dict,
            taxonomic_levels,
            cleaner,
            factory.create_metrics(list(params.metrics)),
            records_path=baseline_records_path,
        )
        record_files["baseline"] = baseline_records_path.name

    logger.info("Aggregating metrics...")
    final_report = {
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "record_files": record_files,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=4)

    logger.info(f"Evaluation complete! Report saved to {report_path}")
