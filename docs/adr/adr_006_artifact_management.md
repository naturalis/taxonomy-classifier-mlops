---
title: "ADR 006: Artifact Naming, Retention, and Run Linkage"
description: "Records the naming and blob layout, retention lifecycle, and artifact-to-run linkage conventions for H3 MVP pipeline artifacts"
author: Naturalis
ms.date: 2026-07-08
ms.topic: reference
---

# ADR 006. Artifact Naming, Retention, and Run Linkage

> Adapted from the `ai-sequence-identification` MLOps ADR 004.

**Date**: 2026-07-08

**Work Required**:

* Artifacts row of the pre-production checklist and FEAT-1.5 / EPIC-2 outputs (see workplan/6_h3_mvp_epics.md)

## Context

The H3 MVP produces run artifacts across four pipelines: predictions, evaluation reports, figures, metrics, checkpoints, and logs. Dataset lineage ([ADR 004](adr_004_dataset_versioning.md)), model lineage (FEAT-1.3), inference metadata (FEAT-1.5), and config hashing ([ADR 005](adr_005_pipeline_configuration.md)) are defined, but three artifact conventions are missing: a unified naming and blob layout, a retention lifecycle, and a consistent artifact-to-run linkage that stitches the per-piece lineage into one traceable chain. These build on Azure ML native tooling ([ADR 001](adr_001_blueprint_purpose.md)).

## Decision

### Naming and blob layout

Use a hybrid approach: Azure ML default per-job `outputs/` and `logs/` for transient logs and checkpoints during a run, and promote durable artifacts (reports, predictions, champion models) to a curated blob layout.

Curated layout:

```
h3/{pipeline}/{marker}/{aml_run_id}/{artifact_type}/{filename}
```

* `pipeline`: `dataset` | `training` | `inference` | `evaluation`
* `artifact_type`: `predictions` | `reports` | `figures` | `metrics` | `checkpoints` | `logs`

Filenames carry lineage inline:

```
{artifact}__{model_name}-v{model_version}__{dataset}-v{dataset_version}__{yyyymmddThhmmssZ}.{ext}
```

Predictions are written as JSONL, one `PredictionRecord` per line: the per-rank taxonomy and confidence maps are nested, and the evaluation stage consumes this schema directly. This supersedes the CSV/Parquet assumption in US-1.5.1.

### Retention lifecycle

Use tiered Azure Blob lifecycle-management rules keyed on the path prefix and `artifact_type`, layered on top of the existing storage soft-delete safety net:

| Artifact class | Policy |
|---|---|
| Registered or champion models and their evaluation reports | Keep indefinitely (optionally archive after 180 days) |
| Evaluation reports and accepted-run predictions | Cool after 30 days, archive after 90 days, retain |
| Intermediate checkpoints | Keep best and last only; delete the rest after 7 to 14 days |
| Failed-run logs and scratch | Delete after 7 to 30 days |
| Dataset versions | Governed by ADR 004; excluded from lifecycle deletion |

### Artifact-to-run linkage

The authoritative identifier is the Azure ML job or run id; the MLflow run id is also logged. Linkage is captured two ways:

* **Blob index tags** on every artifact: `aml_run_id`, `mlflow_run_id`, `pipeline`, `marker`, `git_commit`, `config_ref` (the ADR 005 hash), `dataset_version`, `model_version`, `baseline_ref` (evaluation only), `artifact_type`, `created_at`.
* A **per-run `manifest.json`** listing all artifacts and the full lineage chain, so the end-to-end path is reconstructable:

```
dataset vX -> training run -> model vY -> inference run -> predictions -> evaluation report
```

Index tags provide queryability; the manifest provides the human-readable chain. Both hang off the AML run id already used in ADR 004.

## Alternative Options

* **Azure ML defaults only (no curated layout)**: Rejected. Run-scoped `outputs/` scatter durable artifacts and make cross-run discovery and reporting hard.
* **Single retention for all artifacts**: Rejected. Uniform retention either wastes storage on large checkpoints or deletes artifacts that must be kept; tiering by class is cost-aware.
* **Path-encoded linkage only (run id in path)**: Rejected as the sole mechanism. It is not queryable; blob index tags plus a manifest are needed to reconstruct and search the lineage chain.
* **MLflow run id as the authoritative id**: Rejected as primary. The Azure ML job or run id is the platform-native anchor already used in ADR 004; the MLflow run id is recorded as a secondary reference.

## Amendment 2026-08-13: dataset processing modes (ADR 008)

[ADR 008](adr_008_dataset_processing_modes.md) adds dataset-stage outputs for the new
modes, placed in the curated layout defined here and tagged with the standard index set:

* **`query`**: `query_sequences.{tsv,parquet}` plus `preprocessing_config.json`.
* **`ground_truth`**: `ground_truth_labels.{tsv,parquet}` plus `validation_report.json`.

Each carries `artifact_type` set to `query-dataset` or `ground-truth-dataset`, the per-run
manifest, and the standard run-linkage anchors (AML run id, `config_ref`, upstream dataset
and model versions). Lifecycle retention follows the existing tiered rules for dataset
artifacts.

## Consequences

Positive outcomes:

* Predictable, queryable artifacts with an end-to-end traceable lineage chain across all four pipelines.
* Cost control through tiered lifecycle rules, aligned with the MVP cost guardrails.
* Reuses existing anchors (AML run id, `config_ref`, dataset and model versions) rather than introducing new identifiers.

Negative and neutral outcomes:

* Durable artifacts require an explicit promotion step from AML defaults to the curated layout.
* Lifecycle rules and the index-tag set must be authored and maintained; a mislabeled `artifact_type` can misroute retention.
* Writing the per-run manifest adds a small step to each pipeline run.
* This ADR resolves the artifact naming, retention, and run-linkage gaps identified in the pre-production checklist review.
