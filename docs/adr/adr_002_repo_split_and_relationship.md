---
title: "ADR 002: Repo Split and Relationship to the Originating Project"
description: "How the blueprint relates to naturalis/ai-sequence-identification and how history is handled"
author: Naturalis
ms.date: 2026-08-27
ms.topic: reference
---

# ADR 002. Repo Split and Relationship to the Originating Project

**Date**: 2026-08-27

**Status**: Accepted

## Context

The production MLOps pipeline originated in `naturalis/ai-sequence-identification`. We are
extracting it into this blueprint repository. Two questions follow: how the two repositories
relate going forward, and whether commit history is carried over.

## Decision

### Relationship: fork and freeze

The blueprint is created by a clean **fork-and-freeze**:

* The production MLOps pipeline is copied into this repository as the single source of truth.
* In the originating project, the corresponding pipeline is **frozen** — it keeps working for
  in-flight work but is no longer the place to evolve the MLOps blueprint.
* The originating project retains only what is project-specific (H1/H2 pipelines, EDA, spikes,
  data-science analysis).

We explicitly did **not** choose, for now:

* **Blueprint-as-dependency** (the originating project `pip install`s this package). This is the
  cleaner long-term model — one source of truth, consumed everywhere — but it requires packaging
  and version discipline plus an import refactor in the originating project. We will migrate
  toward it once the blueprint stabilises.
* **Domain-overlay consumption** (originating project consumes the blueprint and adds only its
  jobs/data). A special case of the dependency model; deferred for the same reason.

Rationale: fork-and-freeze unblocks the blueprint immediately with clean ownership. The tradeoff
is short-term duplication between the two repositories until convergence to the dependency model.

### History: no history carried over

The blueprint starts with **no imported git history**. The code is copied in as a fresh initial
state. Provenance is preserved through:

* ADR provenance notes (each ported decision references its originating "MLOps ADR 00X").
* This ADR recording the fork point.

As part of the import we **verify that no references to retired or legacy frameworks** (removed
evaluation dependencies from the originating project) are carried over.

Rationale: a clean initial commit keeps the blueprint readable and free of unrelated project
history. The tradeoff is that fine-grained commit-level provenance is not browsable here; it
remains in the originating project.

## Consequences

* Clear, immediate ownership of the blueprint with a self-contained initial state.
* Duplication with the originating project until the dependency model is adopted; changes made in
  one place during that window must be consciously mirrored.
* A follow-up decision (blueprint-as-dependency) is expected once the package is versioned and
  stable.
