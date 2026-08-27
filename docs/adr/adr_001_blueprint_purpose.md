---
title: "ADR 001: Blueprint Purpose and Scope"
description: "Why taxonomy-classifier-mlops exists, what it contains, and what it deliberately excludes"
author: Naturalis
ms.date: 2026-08-27
ms.topic: reference
---

# ADR 001. Blueprint Purpose and Scope

**Date**: 2026-08-27

**Status**: Accepted

## Context

Naturalis runs taxonomy-classification experiments on Azure ML. The production MLOps pipeline
for this — a four-stage dataset → training → inference → evaluation flow driven by typed
contracts — grew inside the research project `naturalis/ai-sequence-identification`, entangled
with hypothesis-specific experiments (H1 retrieval, H2 query pipeline), exploratory data
analysis, and spikes.

Reusing that pipeline for a new dataset, marker, or team meant copying files and untangling
project-specific assumptions. We want a **self-contained blueprint** that any Naturalis team —
or an AI agent — can clone, provision on Azure, and use to run and evaluate experiments, with
clear documentation, diagrams, and decisions.

## Decision

`taxonomy-classifier-mlops` is the **production-ready MLOps blueprint** for taxonomy-classification
experimentation on Azure ML. It contains, and is limited to, the reusable production pipeline:

* the first-party Python package (`taxonomy_classifier_mlops`) implementing the four pipeline
  stages behind typed contracts;
* Azure ML SDK v2 command **components** for each stage;
* **job/pipeline** configurations, including runnable smoke jobs and templated experiment jobs;
* reproducible **environments** (CPU/GPU Docker images);
* **infrastructure as code** (Terraform) to provision an Azure ML workspace and its dependencies;
* the **test suite**, **CI**, and operational **scripts**;
* **documentation**: this ADR series, architecture diagrams, a golden-path quickstart, runbooks,
  contracts reference, and machine-readable guidance for AI agents.

The blueprint is **taxonomy-focused by design** but structured so the reusable framework is
separable from the taxonomy domain layer (see [ADR 003](adr_003_framework_domain_split.md)).

### Out of scope (stays in the originating project)

* H1 retrieval and H2 query-scaling pipelines.
* Exploratory data analysis, notebooks, and research spikes.
* The lightweight experiment **harness** (a decorator-driven research runner). The blueprint
  ships a single production execution path; harness convergence is a future decision (ADR 010).
* Any private data, credentials, or environment-specific values.

## Consequences

* A newcomer (human or AI) can go from clone to an evaluated experiment following only the
  documentation, without access to the originating project.
* The blueprint carries a clear boundary: contributions that are project- or hypothesis-specific
  do not belong here.
* Consumers bring their own reference database and Azure subscription; the blueprint validates
  and provisions rather than assuming Naturalis-internal resources.
