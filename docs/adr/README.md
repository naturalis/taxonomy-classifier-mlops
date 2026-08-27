---
title: Architecture Decision Records
description: Index of architecture decision records for the taxonomy-classifier-mlops blueprint
author: Naturalis
ms.date: 2026-08-27
ms.topic: reference
---

## Architecture Decision Records

This folder records the architecture decisions for the **taxonomy-classifier-mlops** blueprint:
a reusable Naturalis MLOps setup for taxonomy-classification experimentation on Azure ML.

The series starts fresh in this repository. Where a decision was first made in the originating
project (`naturalis/ai-sequence-identification`, the "MLOps ADR 00X" series), the new ADR carries
a one-line provenance note so the lineage stays traceable.

| ADR | Title | Status |
|-----|-------|--------|
| [001](adr_001_blueprint_purpose.md) | Blueprint purpose and scope | Accepted |
| [002](adr_002_repo_split_and_relationship.md) | Repo split and relationship to the originating project | Accepted |
| [003](adr_003_framework_domain_split.md) | Framework/domain package split | Proposed |
| 004 | Dataset versioning and lineage (ported) | Planned |
| 005 | Pipeline configuration and secrets (ported) | Planned |
| 006 | Artifact naming, retention, and run linkage (ported) | Planned |
| 007 | Testing strategy and validation tooling (ported) | Planned |
| 008 | Dataset processing modes: reference / query / ground-truth (ported) | Planned |
| 009 | Reference database validation (consumer-supplied) | Planned |
| 010 | Experiment execution path and harness convergence | Planned |
| 011 | CI runner environment and devcontainer reuse (ported) | Planned |

## Diagrams

Architectural diagrams live in [../diagrams/](../diagrams/) (Mermaid sources and drawio files):
system context, the four-pipeline flow, artifact/lineage lifecycle, CI workflow, and infra
topology.
