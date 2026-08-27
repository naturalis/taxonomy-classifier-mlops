---
title: H3 Azure ML Pipeline Components
description: Azure ML SDK v2 command-component skeletons for the four H3 MVP pipeline stages
author: AI Sequence Identification Team
ms.date: 2026-07-09
ms.topic: reference
---

## H3 Azure ML Pipeline Components

Azure ML SDK v2 command-component definitions for the four H3 MVP pipeline stages. These are the executable form of the typed contracts in [src/taxonomy_classifier_mlops/pipelines/contracts.py](../src/taxonomy_classifier_mlops/pipelines/contracts.py) (US-1.1.1) and back the pipeline plan in [6_h3_mvp_epics.md](../docs/workplan/6_h3_mvp_epics.md).

## Components

| Path | Component | Environment |
|------|-----------|-------------|
| [dataset/component.yml](dataset/component.yml) | `h3_dataset` | `h3-cpu` |
| [training/component.yml](training/component.yml) | `h3_training` | `h3-gpu-train` |
| [inference/component.yml](inference/component.yml) | `h3_inference` | `h3-cpu` |
| [evaluation/component.yml](evaluation/component.yml) | `h3_evaluation` | `h3-cpu` |

## Design notes

* **Environments** are referenced by name from [environments/](../environments/) rather than an inline `pip install`, replacing the per-experiment install in the omni_finetuning spike.
* **Compute is not pinned** in the component; it is set at the pipeline or job level, so the hardcoded A100 compute from the spike becomes a parameter (OmniDNA-20M fits T4).
* **Training defaults** mirror the OmniDNA-20M starting point (FEAT-1.4); `encoder_mode` selects the E0-E3 preset, collapsing the per-experiment YAMLs into one parameterised component.
* **`code: ../../src`** uploads the first-party package so the entrypoint modules are importable.

## Status

Skeletons only: the `command` entrypoints (`taxonomy_classifier_mlops.pipelines.entrypoints.*`) are wired in Phase 2 of the productionisation plan, when the omni_finetuning and dnabert spike bodies are ported into `src/`.

## Validate (once entrypoints and environments exist)

```bash
az ml component create --file training/component.yml \
  --workspace-name <workspace-name> --resource-group <resource-group>
```
