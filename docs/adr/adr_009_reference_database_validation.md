---
title: "ADR 009: Reference Database Validation (Consumer-Supplied)"
description: "A pre-flight validation gate for the consumer-supplied reference database"
author: Naturalis
ms.date: 2026-08-27
ms.topic: reference
---

# ADR 009. Reference Database Validation (Consumer-Supplied)

**Date**: 2026-08-27

**Status**: Accepted

## Context

The blueprint does not ship a reference database; each consumer brings their own (ADR 001). A
malformed or partial reference — missing columns, empty sequences, unresolved labels, heavy
duplication — surfaces late and confusingly during training or evaluation. We want a cheap,
explicit pre-flight check that fails fast with a clear report before the pipeline runs.

## Decision

Add a **reference-validation utility** that reads a tabular reference table and produces a
`reference_validation_report.json`, plus a CLI that exits non-zero when hard checks fail.

### Hard checks (gate the run)

* Required columns present: `id`, `sequence`, and at least the `kingdom` rank. Header keys are
  normalised (lowercased, leading `#` stripped, id aliases resolved) like the dataset modes.
* At least `min_records` rows.
* At least `min_id_fraction` of rows carry an id and `min_sequence_fraction` carry a sequence.

### Reported (not gated)

* Per-rank label completeness (fraction resolved, i.e. present and not an unknown placeholder).
* Duplicate sequence-hash rate (identical sequences).
* Ambiguous-base fraction: how many sequences exceed a non-ACGT fraction threshold.
* Short-sequence count (below a minimum length).

Thresholds are configurable; defaults are strict (100% id/sequence coverage, at least one row).
The report always lists the concrete `failures` so the cause is obvious.

## Consequences

* Consumers get immediate, actionable feedback on their reference database before any compute is
  spent, and a machine-readable report for auditing.
* The gate is intentionally lightweight and streaming, reusing the tabular reader, taxonomy
  cleaner, and sequence hashing already in the package; it does not duplicate the full
  reference-mode dataset logic.
* Deeper, marker-specific quality checks can be layered on later without changing the contract.
