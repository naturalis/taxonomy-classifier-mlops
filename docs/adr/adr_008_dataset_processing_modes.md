---
title: "ADR 008: Dataset Processing Modes"
description: "Records the three dataset processing modes (reference, query, ground-truth), their shared building blocks, and the parity and validation rules for the H3 dataset pipeline"
author: Naturalis
ms.date: 2026-08-13
ms.topic: reference
---

# ADR 008. Dataset Processing Modes

> Adapted from the `ai-sequence-identification` MLOps ADR 007.

**Date**: 2026-08-13

**Work Required**:

* FEAT-1.2 Dataset Pipeline and Data Processing (see workplan/6_h3_mvp_epics.md)

## Context

The dataset stage today runs a single flow. `run_dataset()` in
[datasets/pipeline.py](../../src/taxonomy_classifier_mlops/datasets/pipeline.py) reads a
reference FASTA and applies marker filtering, cropping, taxonomy-label cleaning,
deduplication, splitting, stratification, subsampling, and rare-label collapse. It is
driven by [`DatasetParams`](../../src/taxonomy_classifier_mlops/pipelines/contracts.py) and
the shared [`preprocessing`](../../src/taxonomy_classifier_mlops/preprocessing/__init__.py)
transform.

Two further kinds of input now need first-class handling: unclassified query sequences to be
classified, and ground-truth labels used for evaluation. Both must be prepared consistently
with the reference flow, or the model sees train/serve skew and evaluation mislabels
records. This ADR turns the single flow into three explicit **processing modes** over one
shared set of building blocks.

Two constraints shape the decision:

* [ADR 004](adr_004_dataset_versioning.md) versions datasets as immutable Azure ML
  data assets with lineage metadata; the new modes emit new dataset kinds that must fit that
  convention.
* Decision D7 (see workplan/8_h3_mvp_decisions.md) keeps
  the shared inference transform sequence-only, so label cleaning is ground-truth-label
  preparation, not part of the serving transform.

## Decision

We add a `mode` selector to the dataset stage with three modes — `reference`, `query`, and
`ground_truth` — implemented as one component over shared building blocks. `reference` is
the default and preserves current behaviour.

> The `ground_truth` mode token is underscored (`ground_truth`) wherever it is a literal value
> — the `--mode` CLI argument and the config `mode` field — while the registered **asset
> stage** is the hyphenated `ground-truth` (see [ADR 004](adr_004_dataset_versioning.md)).
> Use each token in its own layer: `ground_truth` in code/config, `ground-truth` in asset
> names and tags.

### Modes

**`reference` (training and validation)** — the current behaviour, unchanged, as the
default mode.

* Input: reference FASTA (plus marker and reference-database metadata).
* Steps: marker filter, crop, validate, taxonomy clean, dedup (hash groups), split
  (optionally stratified), subsample, rare-label collapse.
* Output: `curated_taxonomy.{tsv,parquet}`, `train_ids.txt` / `val_ids.txt` /
  `test_ids.txt`, `preprocessing_config.json`, `manifest.json`, `lineage.json`.

**`query` (unclassified sequences)** — prepares sequences to be classified; labels,
splitting, and dedup do not apply.

* Input: sequences with ids (FASTA or a tabular `id` + `sequence` file).
* Steps: read, crop, validate (ambiguous fraction and minimum length). No marker filter,
  labels, split, or dedup.
* Output: `query_sequences.{tsv,parquet}` (`id`, cropped `sequence`, `sequence_hash`,
  `valid`, `invalid_reason`), `preprocessing_config.json`, `manifest.json`, `lineage.json`.

**`ground_truth` (labels with referential validation)** — prepares evaluation labels and
verifies they line up with an existing sequence dataset.

* Input: a table of `id` (or `sequence`) plus label columns, and a reference sequence
  dataset to validate against (a curated table, a query table, or split id lists).
* Steps: read, label preprocessing (the same `taxonomy_cleaning` strategy and rare-collapse
  map used in training), then a referential-integrity check.
* Referential check: `match_by` is `id` or `sequence_hash`; every ground-truth row must map
  back to the reference dataset. The mode reports coverage in both directions, lists a
  sample of unmatched rows, and reports duplicate and conflicting-label rows for review.
* Output: `ground_truth_labels.{tsv,parquet}` (`id`, cleaned per-rank labels,
  `sequence_hash`, `matched`), `validation_report.json`, `manifest.json`, `lineage.json`.

### Shared building blocks

Most of these already exist; the refactor extracts the per-step logic so all three modes
reuse it. A new tabular reader (TSV, CSV, parquet) is the main missing block, since the
current reader is FASTA-only.

| Building block | Location | Reference | Query | Ground truth |
| --- | --- | --- | --- | --- |
| Readers (FASTA) | [readers.py](../../src/taxonomy_classifier_mlops/datasets/readers.py) | Yes | Yes | Optional |
| Readers (tabular id/seq/label) | new | — | Yes | Yes |
| Crop + validate | `preprocessing.transform_record` | Yes | Yes | — |
| Taxonomy / label cleaning | [labels.py](../../src/taxonomy_classifier_mlops/datasets/labels.py) | Yes | — | Yes |
| Hashing and id parsing | `preprocessing` + [splitting.py](../../src/taxonomy_classifier_mlops/datasets/splitting.py) | Yes | Yes | Yes (match key) |
| Dedup / split / subsample | [splitting.py](../../src/taxonomy_classifier_mlops/datasets/splitting.py) | Yes | — | — |
| Writers, manifest, lineage | [writers.py](../../src/taxonomy_classifier_mlops/datasets/writers.py) | Yes | Yes | Yes |

### Contracts and dispatch

* Add `DataProcessingMode = Literal["reference", "query", "ground_truth"]`.
* Keep `DatasetParams` as the reference-mode parameters for backward compatibility.
* Add `QueryDatasetParams` (crop config, minimum length, ambiguous fraction, output format,
  reference preprocessing-config reference) and `GroundTruthParams` (taxonomy cleaning,
  reference dataset, `match_by`, coverage threshold, rare-collapse artifact reference).
* Add `run_query_dataset` and `run_ground_truth_dataset` alongside `run_dataset`, with a
  dispatcher that selects by mode. Per-mode parameter models are used rather than one model
  with mode-conditional validators, because the field sets diverge substantially.

### Component and CLI

The dataset stage stays a single `dataset` component with a `--mode` argument (`reference`,
`query`, `ground_truth`) that dispatches to the matching run function. Inputs that do not
apply to a mode are declared optional (for example `reference_db` and `marker` for
`reference`, `preprocessing_config_ref` for `query`, and `reference_dataset` /
`rare_collapse_ref` for `ground_truth`). Each mode writes its artifacts into the shared
`output` folder: `reference` additionally populates the typed split and curated ports,
`query` writes `query_sequences.{tsv,parquet}`, and `ground_truth` writes
`ground_truth_labels.{tsv,parquet}` plus `validation_report.json`. Because Azure ML requires
every declared output to be produced, the entrypoint writes empty placeholders for the
reference-only ports when a `query` or `ground_truth` run does not populate them. One
component keeps one build, one version, and one place to wire configuration, at the cost of a
few optional ports and placeholder outputs.

This is a deliberate trade-off of interface precision for operational simplicity, and it is
the intended choice for the MVP: one component is registered, versioned, and wired once,
rather than three near-identical siblings that share almost all logic. The cost is that Azure
ML cannot express which inputs are required per mode, so a mode-required input (for example
`reference_dataset` in `ground_truth`) is declared optional at the component level and
validated **at runtime** by the entrypoint — which fails fast with a clear message when a
required input is missing — rather than at pipeline-construction time. Validation therefore
moves from the component contract into run-code. If construction-time contracts become more
valuable than the operational saving, splitting into per-mode components remains available
(see Alternative Options).

### Parity and validation rules

1. **Parity by artifact.** Query cropping and ground-truth label cleaning consume the
   reference-mode `preprocessing_config.json` (and rare-collapse artifact) so both match the
   reference/training transform. Jobs wire these artifacts by default; in code the fields
   (`preprocessing_config_ref`, `rare_collapse_ref`) are optional and default to unset, in
   which case the inline crop fields apply and no rare-collapse is used.
2. **Match key.** Ids may differ across sources, so `match_by=sequence_hash` is the robust
   fallback for referential validation.
3. **100% coverage threshold.** Ground-truth referential validation fails the job (non-zero
   exit) when matched coverage is below 100%. The threshold is configurable; its default and
   initial value is 100%.
4. **Backward compatibility.** `mode=reference` is the default, so existing jobs and tests
   keep working unchanged.

### Design details

Resolved 2026-08-13:

* **Coverage gate direction.** The 100% threshold enforces that every ground-truth row maps
  to a sequence in the reference dataset (ground-truth is a subset of the dataset). The
  reverse direction (dataset rows that carry a label) is reported as a warning, since labels
  need not cover every sequence.
* **Ground-truth reference target.** `reference_dataset` is a required input; jobs wire it to
  the query dataset by default (the curated table and validation split are expected to carry
  their labels already), and any sequence dataset can be substituted.
* **Query invalid-record policy.** `query` mode keeps every input record and flags records
  that fail the length or ambiguous-fraction checks in the manifest; it never drops a query,
  so each one still reaches inference.
* **Query cropping parity source.** `query` mode consumes the reference *dataset* artifact's
  `preprocessing_config.json`; the model carries the same config for a later parity check.
* **Match key default.** `match_by` defaults to `id`, with `sequence_hash` as the fallback
  when ids differ across sources.
* **Tabular inputs.** Tabular query and ground-truth files use `id`, `sequence`, and the
  per-rank taxonomy columns (`TAXONOMY_RANKS`). Header keys are normalised (lowercased, a
  leading `#` stripped) and the id column is resolved from aliases, so an LCA-style `#Query`
  column reads the same as `id`.
* **Sequence hash.** Query and ground-truth outputs always emit `sequence_hash`. It is the
  SHA-256 digest of the **normalized, cropped** sequence — the `preprocessing.transform_record`
  output (uppercased and cropped), not the original read — truncated to 32 hex characters.
  Hashing the cropped sequence is what lets `match_by=sequence_hash` line up with the reference
  dataset, whose producer hashes the same transform output; hashing the original read instead
  would break matching whenever cropping differs between sources.
* **Referential matching semantics.** The referential check is set membership by the
  `match_by` key (`id` or `sequence_hash`): every ground-truth row must map to at least one
  reference record. Duplicate ground-truth rows (a repeated `id` / `sequence_hash`) are
  permitted and validated independently — they are not errors — and a ground-truth row that
  matches multiple reference records still counts as matched. Resolving conflicting labels
  across identical sequences is a reference-mode concern (`dedup` + `conflict_policy`), not
  part of ground-truth validation. For visibility, `validation_report.json` **reports**
  duplicate keys (a key on more than one row) and conflicting keys (same key, differing
  cleaned labels) as counts and capped samples; these are surfaced for review, not gated —
  enforcing ground-truth key uniqueness as an error can be added later if a use case needs it.

## Alternative Options

* **Three sibling components** (`dataset`, `dataset_query`, `dataset_ground_truth`).
  Rejected: it triples build/version surface for stages that share almost all logic; a
  single component with optional ports is simpler to operate.
* **Independent per-mode crop/cleaning parameters** instead of consuming the reference
  artifact. Rejected as the default: it reintroduces train/serve and label-space skew that
  the artifact guarantees against; an override remains available for deliberate cases.
* **Report-only ground-truth validation** (never fail). Rejected: silent coverage gaps
  corrupt evaluation; a hard gate at 100% surfaces the problem at dataset time.
* **One `DatasetParams` with mode-conditional validators.** Rejected: the field sets diverge
  enough that a single model becomes hard to validate and read.

## Consequences

* The dataset stage gains two new output artifacts (`query_sequences`, `ground_truth_labels`)
  plus a `validation_report.json`, written into the mode's `output` folder; these need
  naming, versioning, and lineage under
  [ADR 004](adr_004_dataset_versioning.md) and a blob layout under
  [ADR 006](adr_006_artifact_management.md).
* The configuration schema grows two per-mode parameter models and a `mode` discriminator,
  affecting override precedence and config hashing under
  [ADR 005](adr_005_pipeline_configuration.md).
* A tabular reader and a referential-validation step are new code with new tests under
  [ADR 007](adr_007_testing_strategy.md).
* Query and ground-truth runs now depend on a reference-mode artifact, coupling their
  scheduling to a completed reference run (or a pinned prior artifact).
* `reference` remaining the default keeps existing jobs and tests green.

## Implementation phases

* **P0** — Contracts: add `mode` plus `QueryDatasetParams` and `GroundTruthParams`; keep
  `DatasetParams`.
* **P1** — Refactor shared steps (tabular readers, crop step, label step) with existing
  tests kept green, and persist the reference-mode rare-collapse map as a reusable artifact
  so ground-truth label cleaning can apply the identical collapse (today only the counts are
  recorded in the manifest).
* **P2** — Implement `run_query_dataset` with tests.
* **P3** — Implement `run_ground_truth_dataset` with referential validation and tests.
* **P4** — Wire the entrypoint and component `--mode`, and add example jobs.
* **P5** — Land the doc updates in [ADR 004](adr_004_dataset_versioning.md),
  [003](adr_005_pipeline_configuration.md), and [004](adr_006_artifact_management.md).
