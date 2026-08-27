---
title: "ADR 004: Dataset Versioning Convention and Lineage Metadata"
description: "Records the dataset versioning convention and minimum run-lineage metadata fields for the H3 MVP dataset pipeline"
author: Naturalis
ms.date: 2026-07-08
ms.topic: reference
---

# ADR 004. Dataset Versioning Convention and Lineage Metadata

> Adapted from the `ai-sequence-identification` MLOps ADR 002.

**Date**: 2026-07-08

**Work Required**:

* FEAT-1.2 Dataset Pipeline and Data Processing (see workplan/6_h3_mvp_epics.md)

## Context

The H3 MVP dataset pipeline (US-1.2.1) must register and version datasets and attach run lineage so results are reproducible, comparable, and leakage-safe across markers (CO1 primary, plus ITS, 16S, 18S) and reference databases (BOLD, UNITE, GenBank). Two decisions were left open in the workplan: the dataset versioning convention for CO1 and future marker expansion, and the required minimum metadata fields for run lineage and reproducibility.

Two constraints shape the decision:

* Evaluation and Data Strategy ADR mandates time/version-based splits with the reference database locked at an exact version to avoid data leakage and keep train and evaluation sets comparable.
* [ADR 001](adr_001_blueprint_purpose.md) selects Azure ML native tooling and Azure ML pipelines for the MVP, so datasets should ride on Azure ML data assets rather than a separate tool such as DVC.

## Decision

We will version datasets as immutable Azure ML data assets using a structured naming convention, a semantic tag, a first-class reference-database lock, and a fixed set of minimum lineage metadata fields.

### Backing store

Datasets are registered as Azure ML **data assets** (immutable, versioned) over blob-stored files. No separate versioning tool is introduced for the MVP.

### Asset naming

The asset name encodes stable logical identity:

```
h3-{marker}-{stage}[-{variant}][-{purpose}]
```

* `marker`: `co1` | `its` | `16s` | `18s`
* `stage`: `raw` | `curated` | `split` | `query` | `ground-truth` (the last two added by the
  [ADR 007 amendment](#amendment-2026-08-13-dataset-processing-modes-mlops-adr-007))
* `variant` (optional; `curated` and `split` only): the preprocessing type that distinguishes
  co-existing datasets built from the same `raw` source. One or more tokens from the controlled
  vocabulary below, joined by `-` in canonical pipeline order (`cropped` before `filtered` before
  `deduped`).
* `purpose` (splits and evaluation sets only): `train` | `val` | `test` | `eval-usability` | `eval-speed`

Examples: `h3-co1-raw`, `h3-co1-curated`, `h3-co1-split-train`, `h3-co1-split-test`, `h3-co1-eval-usability`.

#### Variant token (preprocessing type)

The `variant` token exists so that datasets differing only by preprocessing type can co-exist as
distinct named assets when consumers need them side by side (for example, full-length sequences for
retrieval and cropped sequences for classification). When a single logical dataset simply evolves its
preprocessing over time, prefer a new **MINOR** version of the same name instead of a new variant.

Controlled vocabulary (each token names a preprocessing type; exact parameters stay in tags):

* `full`: base cleaning only, no cropping and only default filtering.
* `cropped`: marker-region cropping applied (coordinates recorded in `parameters`).
* `filtered`: additional quality, length, or ambiguity filtering beyond the default.
* `deduped`: near-duplicate removal applied.

Rules:

* Compose multiple types in canonical order joined by `-`, e.g. `cropped-filtered`.
* `purpose` is drawn from a closed vocabulary, so the trailing token disambiguates variant from
  purpose: in `h3-its-split-cropped-filtered-train`, `variant=cropped-filtered` and `purpose=train`.
* Omit `variant` (or use `full`) for the default curated dataset; never encode exact crop
  coordinates or thresholds in the name — those live in `parameters` and `preprocessing_rules`.

### Versioning semantics

* The Azure ML monotonic integer version is the immutable snapshot identifier. Versions are never overwritten; every content change produces a new version.
* A human-readable semantic tag `sem={MAJOR}.{MINOR}` is carried alongside:
  * **MAJOR** bumps when the reference DB snapshot or a split boundary changes (anything affecting leakage or comparability).
  * **MINOR** bumps when preprocessing rules or parameters change while the DB snapshot and split boundary stay fixed.
* Reference DB lock is first-class: every version records `refdb_source` and `refdb_snapshot`. A new snapshot forces a MAJOR bump on all derived assets.

### Minimum lineage metadata fields

Every dataset version carries these fields as Azure ML data-asset tags or properties:

| Field | Purpose / example |
|---|---|
| `dataset_name` | Logical asset name, e.g. `h3-co1-split-train` |
| `version` | Immutable Azure ML integer version |
| `sem_version` | Semantic tag, e.g. `2.0` |
| `stage` | `raw` \| `curated` \| `split` \| `query` \| `ground-truth` |
| `variant` | Preprocessing type in the name, e.g. `full` \| `cropped` \| `filtered` \| `cropped-filtered` \| `na` |
| `split_role` | `train` \| `val` \| `test` \| `eval-usability` \| `eval-speed` \| `na` |
| `marker` | `co1` \| `its` \| `16s` \| `18s` |
| `refdb_source` | `BOLD` \| `UNITE` \| `GenBank` |
| `refdb_snapshot` | DB version or lock/cutoff date, e.g. `BOLD@2025-06` |
| `record_count` | Number of sequences |
| `checksum` | Content hash (for example sha256 over sorted records) for integrity and dedup |
| `upstream_dataset` | Parent `name:version` lineage link, e.g. `h3-co1-curated:5` |
| `pipeline_git_commit` | Commit SHA of the dataset-pipeline code |
| `config_ref` | Path or hash of the preprocessing config (YAML) |
| `preprocessing_rules` | Summary of rules applied (ambiguous-base removal, quality filter, marker cropping) |
| `parameters` | Key parameters: crop region, quality thresholds, split seed |
| `created_at` | ISO-8601 UTC timestamp |
| `created_by` | User or service principal |
| `aml_run_id` | Azure ML job or run id that generated the version |
| `leakage_check` | Status and method, for example `passed:refdb-cutoff+query-not-public` |

`source_license` (data provenance and usage note) is optional for the MVP but recommended ahead of the open-source publication epic (EPIC-3).

## Alternative Options

* **DVC or a standalone data-versioning tool**: Rejected for the MVP. It adds a second system to operate alongside Azure ML data assets without a clear MVP benefit, conflicting with the Azure ML native direction in ADR 001.
* **Content-hash-only versioning (no semantic naming)**: Rejected. Pure hashes are immutable and reproducible but opaque; they hide the marker, stage, split role, and reference-DB lock that reviewers and evaluation reporting depend on.
* **Random train/val/test splits instead of reference-DB-locked, time-based splits**: Rejected per the Evaluation and Data Strategy ADR, since random partitioning risks data leakage and non-comparable results. This rejection governs the **train-versus-evaluation boundary** (the reference-DB version lock and the separate real-query evaluation set), **not** intra-snapshot validation; see the reconciliation amendment below.

## Amendment 2026-07-28: intra-snapshot split reconciliation (owner-signed-off)

The [CO1 Dataset Pipeline Scale-Up Implementation Plan](co1_dataset_scale_implementation_plan.md#reconciliation-with-existing-adrs) clarified how its leakage-safe, optionally stratified train/val/test split relates to the "random splits rejected" decision above. The ADR owners confirm this reconciliation:

* The plan's train/val split **within the locked reference-DB snapshot** is for model selection only. A hash-grouped (identical sequences never straddle splits), optionally stratified split there is **compatible** with this ADR: the ADR's leakage and real-world-simulation guarantees are met by (a) the `refdb_snapshot` version lock, (b) hash-group deduplication, and (c) authoritative evaluation on separate real Naturalis query data (`eval-usability` / `eval-speed`).
* The reference-data `test` split (`purpose=test` / `split_role=test`) is an **internal development hold-out**, explicitly distinct from the ADR evaluation sets. Asset names and lineage must keep the reference `test` split and the query-derived `eval-*` sets from being conflated.
* No naming, versioning, or lineage field changes are required; the existing `purpose` / `split_role` vocabulary already separates `test` from `eval-usability` / `eval-speed`.

## Amendment 2026-08-13: dataset processing modes (ADR 008)

[ADR 008](adr_008_dataset_processing_modes.md) adds `query` and `ground_truth` dataset
modes alongside the reference flow. This amendment extends the `stage` vocabulary above to
include `query` and `ground-truth` (note the token differs by layer: the processing *mode* is
`ground_truth`, while the asset *stage* is the hyphenated `ground-truth`). Their outputs are
versioned as immutable Azure ML data assets under this convention:

* **Query datasets** carry `stage=query` and record, via `upstream_dataset` and
  `config_ref`, the reference-mode artifact whose `preprocessing_config` was used to crop
  them, so lineage pins the exact transform.
* **Ground-truth datasets** carry `stage=ground-truth`, record the reference sequence
  dataset they were validated against in `upstream_dataset`, and store the referential
  coverage in `parameters`. A ground-truth asset is registered only when coverage meets the
  100% threshold.

Because each derived dataset names its reference asset in `upstream_dataset`, the MAJOR/MINOR
bump discipline propagates across the modes.

## Consequences

Positive outcomes:

* Leakage-safety by construction: `refdb_snapshot` plus the MAJOR-bump rule enforce the Evaluation and Data Strategy ADR time/version-based split discipline and keep train and evaluation sets comparable.
* Full reproducibility: `upstream_dataset`, `pipeline_git_commit`, `config_ref`, and `parameters` let any version be traced or regenerated end-to-end.
* Per-marker reporting: marker appears in both the asset name and tags, matching the per-barcode evaluation requirement.
* MVP-lean: rides on Azure ML data assets already adopted, with no extra tooling.

Negative and neutral outcomes:

* Discipline is required to bump MAJOR versus MINOR correctly; a mislabeled bump can mask a leakage-relevant change. Pipeline automation should set the semantic tag rather than relying on manual entry.
* Tag and property conventions must be validated in CI (config and metadata checks) to prevent drift.
* This ADR resolves the workplan open decisions on dataset versioning convention and minimum lineage metadata fields.
