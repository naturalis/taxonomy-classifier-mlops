---
title: "ADR 005: Pipeline Configuration and Secrets"
description: "Records schema tooling, override precedence, config location and hashing, and the secrets boundary for the H3 MVP pipeline configs"
author: Naturalis
ms.date: 2026-07-08
ms.topic: reference
---

# ADR 005. Pipeline Configuration and Secrets

> Adapted from the `ai-sequence-identification` MLOps ADR 003.

**Date**: 2026-07-08

**Work Required**:

* FEAT-1.1 MLOps Architecture and Environment Setup and the Config row of the pre-production checklist (see workplan/6_h3_mvp_epics.md)

## Context

The H3 MVP needs explicit, versioned configuration for the four pipelines (Dataset, Training, Inference, Evaluation) to avoid notebook-only hidden state. Four sub-decisions were open: the schema tooling, the override and precedence rules, where configs live and how they are hashed, and the secrets boundary. These build on Azure ML native tooling and pipelines ([ADR 001](adr_001_blueprint_purpose.md)) and the dataset asset referencing and `config_ref` field defined in [ADR 004](adr_004_dataset_versioning.md).

## Decision

### 1. Schema tooling

Use **Pydantic v2 models as the source of truth** for all pipeline configs, and **also emit a JSON Schema** from those models (via `model_json_schema()`). Pydantic gives typed objects and rich validation in the pipeline code; the exported JSON Schema lets CI validate raw YAML/JSON config files without importing application code. Config field types map to Azure ML SDK v2 typed inputs (`number`, `string`, `boolean`, `uri_folder`, `uri_file`, `mltable`).

### 2. Override and precedence rules

Use a **base plus override deep-merge** model with a fixed precedence, lowest to highest:

1. `base.yaml` (defaults)
2. `experiment/*.yaml` (experiment or run-specific deltas)
3. Azure ML job-submit parameter overrides (highest)

Merge semantics: scalars and dictionaries deep-merge; **lists replace**. Environment layering is intentionally omitted because ADR 001 selects a single dev workspace for the MVP.

### 3. Config location and hashing

Configs live in a top-level **`configs/`** directory mirroring the four pipelines (`configs/dataset/`, `configs/training/`, `configs/inference/`, `configs/evaluation/`), git-tracked.

The ADR 004 `config_ref` is computed as the **sha256 of the canonicalized, fully-resolved (post-merge) config** (sorted keys, normalized whitespace). The existing `pipeline_git_commit` field records provenance. The hash captures the effective config even across file moves; the commit ties it to version control.

### 4. Secrets boundary

Configs contain **only non-secret parameters and resource references** (Key Vault secret names, datastore and asset names), never secret values. Runtime credentials use **managed identity** (and `az login` for local/interactive work); no long-lived secrets are stored. This is enforced by:

* **gitleaks** (in the pre-commit config) for hardcoded secrets, and
* a **config-lint check** that rejects config values matching sensitive patterns, explicitly including **Azure subscription IDs and tenant IDs** (GUID-shaped identifiers), plus keys, connection strings, and SAS tokens.

Subscription and tenant identifiers are supplied at runtime (environment or `az` context), not committed in pipeline configs.

## Alternative Options

* **JSON Schema or dataclasses as the primary schema**: Rejected as the source of truth. JSON Schema alone lacks typed Python ergonomics; dataclasses require hand-rolled validation. Pydantic v2 provides both, and JSON Schema is still produced as a derived artifact.
* **Hydra/OmegaConf composition**: Rejected for the MVP as heavier framework lock-in; the base-plus-override merge covers current needs with a single dev workspace.
* **Flat per-run configs (no layering)**: Rejected due to duplication and drift across experiments.
* **Git `path@commit` only for `config_ref`**: Rejected as sole mechanism because it does not capture the merged effective config and breaks on file moves; commit is retained as a complementary provenance field.
* **Secrets in configs resolved at runtime**: Rejected. Keeping any secret values in git-tracked configs is avoided entirely in favor of references plus managed identity.

## Amendment 2026-08-13: dataset processing modes (ADR 008)

[ADR 008](adr_008_dataset_processing_modes.md) adds a `mode` discriminator
(`reference`, `query`, `ground_truth`) to the dataset stage and two new Pydantic parameter
models, `QueryDatasetParams` and `GroundTruthParams`, alongside `DatasetParams`. They follow
the schema, override-precedence, and hashing rules defined here: each mode's resolved
parameters are canonicalized and hashed into their own `config_ref`, and the exported JSON
Schema gains the new models. `mode=reference` is the default, so existing configs validate
unchanged.

## Consequences

Positive outcomes:

* Typed validation in code plus language-agnostic CI validation from one schema source.
* Reproducible, content-addressable configs via the resolved-config hash, aligned with ADR 004 lineage.
* Clear, minimal override model suited to the single-workspace MVP.
* Reduced secret-leak risk, with explicit protection against committing subscription and tenant identifiers.

Negative and neutral outcomes:

* The schema lives in Python (Pydantic), so non-Python consumers depend on the exported JSON Schema staying in sync; CI should regenerate and diff it.
* Canonicalization for hashing must be implemented consistently to keep `config_ref` deterministic.
* The sensitive-pattern lint needs a maintained pattern list (GUIDs, keys, connection strings) to avoid false negatives.
* This ADR resolves the config schema and secrets gaps identified in the pre-production checklist review.
