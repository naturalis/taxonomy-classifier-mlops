---
title: "ADR 003: Framework/Domain Package Split"
description: "Separating the reusable MLOps framework from the taxonomy domain layer"
author: Naturalis
ms.date: 2026-08-27
ms.topic: reference
---

# ADR 003. Framework/Domain Package Split

**Date**: 2026-08-27

**Status**: Proposed

## Context

The blueprint is taxonomy-focused today and will most likely stay taxonomy-related. Even so, the
package mixes two concerns: a reusable MLOps **framework** (pipeline contracts, lineage, tabular
and FASTA I/O, hash-based dedup/split/subsample, the evaluation-metric framework, tracking) and
the **taxonomy domain** (marker filtering, primer cropping, taxonomy-label cleaning, hierarchical
metrics). Keeping the seam visible now — even without a second domain — bakes in a good-practice
structure and makes a future marker or domain swap cheap.

## Decision

Target the following two-layer package layout:

```text
src/taxonomy_classifier_mlops/
  core/         # domain-free framework
    pipelines/  # typed contracts, lineage, entrypoints (dispatch)
    io/         # readers, writers, tabular header normalization
    datasets/   # hash dedup, split, subsample (domain-agnostic)
    evaluation/ # metric framework + report generation
    tracking/   # mlflow adapter
  domain/       # taxonomy specifics (swappable)
    preprocessing/  # marker, primer, taxonomy clean, header parse
    labels/         # rare-collapse, rank vocabulary
    metrics/        # hierarchical F1, biological consistency
```

The seam is a small set of protocols defined in `core` (for example `RecordTransform`,
`LabelCleaner`, `Metric`); `domain` implements them; the stage entrypoints wire domain
implementations into the core pipeline.

### Pragmatic path

The initial migration moves the package **whole** (preserving the current module layout) so the
blueprint is working end-to-end first. Introducing the `core`/`domain` seam is a **follow-up
refactor** tracked by this ADR, not a blocker for the initial import. This avoids coupling a large
rename to a structural refactor in the same step.

## Alternatives

* **No split (single flat package).** Simplest, but offers no guidance on what is reusable versus
  taxonomy-specific and makes a future domain swap a search-and-replace exercise.
* **Full split during the initial import.** Cleanest end state, but combines a package rename with
  a structural refactor, increasing risk and review size in one step.

## Consequences

* A clear, documented boundary between reusable framework and taxonomy domain.
* A little extra indirection (protocol interfaces) in exchange for cheap future reuse.
* The seam refactor lands after the blueprint is green, keeping the initial import reviewable.
