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
| 004 | [Dataset versioning and lineage](adr_004_dataset_versioning.md) (ported) | Accepted |
| 005 | [Pipeline configuration and secrets](adr_005_pipeline_configuration.md) (ported) | Accepted |
| 006 | [Artifact naming, retention, and run linkage](adr_006_artifact_management.md) (ported) | Accepted |
| 007 | [Testing strategy and validation tooling](adr_007_testing_strategy.md) (ported) | Accepted |
| 008 | [Dataset processing modes: reference / query / ground-truth](adr_008_dataset_processing_modes.md) (ported) | Accepted |
| 009 | [Reference database validation (consumer-supplied)](adr_009_reference_database_validation.md) | Accepted |
| 010 | Experiment execution path and harness convergence | Planned |
| 011 | [CI runner environment and devcontainer reuse](adr_011_cicd_dev_environment.md) (ported) | Accepted |

## Diagrams

Architectural diagrams live in [../diagrams/](../diagrams/) (Mermaid sources and drawio files):
system context, the four-pipeline flow, artifact/lineage lifecycle, CI workflow, and infra
topology.
