---
title: H3 Azure ML Environments
description: Versioned CPU and GPU environment definitions for the H3 MVP pipelines, registered as Azure ML environments
author: AI Sequence Identification Team
ms.date: 2026-07-08
ms.topic: how-to
---

## H3 Azure ML Environments

Reusable, versioned environment definitions for the H3 MVP pipelines. These back the Environments row of the pre-production checklist and FEAT-1.1 US-1.1.2 in [6_h3_mvp_epics.md](../docs/workplan/6_h3_mvp_epics.md).

## Structure

| Path | Purpose |
|------|---------|
| [cpu/conda.yaml](cpu/conda.yaml) | Conda dependency spec for the CPU environment |
| [cpu/environment.yml](cpu/environment.yml) | Azure ML environment spec for dataset and evaluation stages |
| [gpu/Dockerfile](gpu/Dockerfile) | CUDA build context layering training dependencies on a PyTorch base image |
| [gpu/requirements.txt](gpu/requirements.txt) | Pinned training dependencies (PyTorch and CUDA come from the base image) |
| [gpu/environment.yml](gpu/environment.yml) | Azure ML environment spec for GPU training and batch inference |

## Environment roles

* **`h3-cpu`**: dataset and evaluation stages, which run no neural model (sklearn/pandas only). Conda-based on an Azure ML CPU base image.
* **`h3-gpu-train`**: CO1 model training/fine-tuning and batch inference, which both load and run the OmniDNA model. Docker build on an Azure ML PyTorch + CUDA base image. Set the compute target per stage: A100 for training, a T4 cluster for inference.

## Versioning convention

* Each environment carries the Azure ML monotonic integer `version` as the immutable snapshot; never overwrite an existing version.
* A rebuild after any dependency change produces a new version.
* The `sem={MAJOR}.{MINOR}` tag mirrors the dataset convention in [adr_002_dataset_versioning.md](../docs/adr_mlops/adr_002_dataset_versioning.md): MAJOR for base-image or breaking dependency changes, MINOR for additive dependency updates.
* Record the resulting ACR image digest as the reproducibility anchor.
* Pipeline components reference environments by `name:version` so every job pins an exact environment. Never use `@latest` in a component: it silently changes the runtime when the environment is rebuilt and breaks run reproducibility.
* Bumping an environment is an explicit, two-part change: register the new version, then update the `name:version` pins in every affected [component.yml](../components) in the same commit.

> [!IMPORTANT]
> The version pins here are starting points. Lock them fully (hash-pinned) before promoting the environments beyond development.

## Register the environments

Replace the placeholders with your workspace and resource group.

```bash
az ml environment create --file cpu/environment.yml \
  --workspace-name <workspace-name> --resource-group <resource-group>

az ml environment create --file gpu/environment.yml \
  --workspace-name <workspace-name> --resource-group <resource-group>
```

## Validate reproducibility

* Build each environment, then run a smoke import test of the core packages.
* Confirm the produced ACR image digest is stable across rebuilds from the same pinned inputs.
