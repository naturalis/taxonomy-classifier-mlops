---
title: Azure ML Pipeline Components
description: Azure ML SDK v2 command components for the four pipeline stages
author: Naturalis
ms.date: 2026-08-27
ms.topic: reference
---

## Azure ML Pipeline Components

Azure ML SDK v2 command-component definitions for the four pipeline stages. These are the
executable form of the typed contracts in
[src/taxonomy_classifier_mlops/pipelines/contracts.py](../src/taxonomy_classifier_mlops/pipelines/contracts.py)
and are driven by the stage entrypoints under
[src/taxonomy_classifier_mlops/pipelines/entrypoints/](../src/taxonomy_classifier_mlops/pipelines/entrypoints).

## Components

| Path | Component | Environment |
|------|-----------|-------------|
| [dataset/component.yml](dataset/component.yml) | `h3_dataset` | `h3-cpu` |
| [training/component.yml](training/component.yml) | `h3_training` | `h3-gpu-train` |
| [inference/component.yml](inference/component.yml) | `h3_inference` | `h3-gpu-train` |
| [evaluation/component.yml](evaluation/component.yml) | `h3_evaluation` | `h3-cpu` |

## Design notes

* **Environments** are referenced by name from [environments/](../environments/) rather than an inline `pip install`, replacing the per-experiment install in the omni_finetuning spike.
* **Compute is not pinned** in the component; it is set at the pipeline or job level, so the hardcoded A100 compute from the spike becomes a parameter (OmniDNA-20M fits T4).
* **Training defaults** mirror the OmniDNA-20M starting point (FEAT-1.4); `encoder_mode` selects the E0-E3 preset, collapsing the per-experiment YAMLs into one parameterised component.
* **`code: ../../src`** uploads the first-party package so the entrypoint modules are importable.

## Status

Wired and runnable: each component's `command` invokes its entrypoint
(`taxonomy_classifier_mlops.pipelines.entrypoints.*`), and `code: ../../src` uploads the
first-party package so those modules are importable on the compute.

## Validate

```bash
az ml component create --file training/component.yml \
  --workspace-name <workspace-name> --resource-group <resource-group>
```
