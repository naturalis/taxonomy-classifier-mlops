---
title: "ADR 007: Testing Strategy and Validation Tooling"
description: "Records the layered pytest test suite and the data and output validation tooling for the H3 MVP pipelines"
author: Naturalis
ms.date: 2026-07-08
ms.topic: reference
---

# ADR 007. Testing Strategy and Validation Tooling

> Adapted from the `ai-sequence-identification` MLOps ADR 005.

**Date**: 2026-07-08

**Work Required**:

* Testing row of the pre-production checklist and per-stage testing in FEAT-1.6 (see workplan/6_h3_mvp_epics.md)

## Context

No pipeline test suite exists yet, and the data and output validation tooling was undecided. pytest is already configured ([pyproject.toml](../../pyproject.toml) sets `testpaths=["tests"]`) and pre-commit lints `tests/`; the shared preprocessing module already ships a parity test. This ADR sets the test structure and the validation tooling, building on the Pydantic v2 choice in [ADR 005](adr_005_pipeline_configuration.md) and the Azure ML pipeline direction in [ADR 001](adr_001_blueprint_purpose.md).

## Decision

### Test framework and tiers

Keep **pytest** as the framework. Structure tests into five tiers, marked with pytest markers so CI can run fast tiers on every pull request and heavier tiers separately:

| Tier (marker) | Scope | Example |
|---|---|---|
| `unit` | pure functions | preprocessing transform, split logic, metric computation |
| `integration` | a component runs end-to-end on a tiny fixture, locally (no AML submit) | dataset `clean -> crop -> split` on a small CO1 FASTA |
| `smoke` | AML component or pipeline object builds and validates | `az ml job validate` dry-run; construct each component |
| `data` | dataset schema and quality (US-1.2.2) | sequence length, base composition, ambiguous-base threshold, taxa distribution |
| `output` | prediction and report schema plus train/inference parity | golden parity test and prediction schema |

Supporting conventions:

* Fixtures (a small CO1 FASTA and golden expected outputs) live under `tests/fixtures/`.
* Coverage is tracked, and the tiers are wired as required checks in the CI workflow (branch protection).

### Data and output validation tooling

Use a layered, MVP-lean approach:

* **Pydantic v2** for record-level and config or output object schemas (already the standard from ADR 005).
* **Pandera** for tabular dataset and prediction-frame validation (column types, ranges, nullability, distribution checks), riding on the pandas and pyarrow already in the environments.
* **Great Expectations is deferred** to post-MVP; it is only warranted if richer data-quality suites and data docs are needed.

## Alternative Options

* **A single flat test suite without tiers or markers**: Rejected. Without tiers, CI cannot separate fast per-PR checks from heavier component and pipeline tests.
* **Great Expectations as the primary data-validation tool**: Rejected for the MVP as heavyweight, requiring extra infrastructure; Pandera covers tabular validation with far less overhead.
* **Pydantic-only validation (no dataframe tool)**: Rejected. Pydantic validates records and objects well but is not built for tabular range and distribution checks on dataset and prediction frames.
* **Custom assertion helpers**: Rejected. They reinvent validation inconsistently and are harder to maintain than declarative schemas.

## Consequences

Positive outcomes:

* A clear five-tier structure that maps directly to the checklist Testing row and to per-stage testing in FEAT-1.6.
* Fast feedback on pull requests (unit, data, output) with heavier integration and smoke tiers run separately.
* Lightweight, consistent validation using tools already aligned with the stack (Pydantic, pandas, pyarrow).

Negative and neutral outcomes:

* Integration and smoke tiers for AML components depend on the US-1.1.1 component contracts existing, and CI gating depends on the ML-pipeline CI workflow, which is still an open gap.
* Pandera adds a dependency and schemas to maintain as dataset shapes evolve.
* This ADR resolves the testing-suite and validation-tooling gaps identified in the pre-production checklist review; the data-validation thresholds themselves are finalized with US-1.2.2.
