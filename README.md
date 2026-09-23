# taxonomy-classifier-mlops

A Naturalis **MLOps blueprint** for taxonomy-classification experimentation on Azure ML.

Clone it, provision Azure with Terraform, and run a four-stage pipeline —
**dataset → training → inference → evaluation** — on your own sequence data via configuration.
The blueprint ships typed pipeline contracts, reproducible environments, infrastructure as code,
a test suite, CI, and documentation designed for both people and AI agents to consume.

> Status: under construction. This repository is being extracted from
> `naturalis/ai-sequence-identification`; see [MIGRATION.md](MIGRATION.md) for progress.

## What's inside

| Area | Path | Purpose |
|------|------|---------|
| Core package | `src/taxonomy_classifier_mlops/` | Pipeline logic behind typed contracts |
| Components | `components/` | Azure ML SDK v2 command components (one per stage) |
| Jobs | `jobs/` | Runnable smoke jobs and templated experiment pipelines |
| Environments | `environments/` | Reproducible CPU/GPU Docker images |
| Infrastructure | `infra/` | Terraform module + per-environment roots |
| Tests | `tests/` | Five-tier pytest suite |
| Docs | `docs/` | ADRs, diagrams, runbooks, contracts, agent guidance |

## Golden path (target)

The blueprint's goal is a five-step path from clone to an evaluated experiment:

```bash
# 1. Provision Azure (workspace, compute, RBAC) for your environment.
cd infra/aml-workspace && terraform init -backend-config=dev.tfbackend && terraform apply

# 2. Register environments and components into the workspace (see the runbooks).
az ml component create -f components/dataset/component.yml -w <workspace> -g <resource-group>

# 3. Run the portable dataset smoke jobs on the committed synthetic samples/ (no private data).
az ml job create -f jobs/dataset_smoke.yml               # reference mode
az ml job create -f jobs/dataset_query_smoke.yml         # query mode
az ml job create -f jobs/dataset_ground_truth_smoke.yml  # ground-truth validation

# 4. Point the pipeline at your own data (see jobs/examples/naturalis/ for full CO1 examples),
#    then read the evaluation report produced in the run's outputs.
```

Step-by-step operational instructions are in the [runbooks](docs/runbooks/README.md); see
[docs/runbooks/](docs/runbooks) once populated.

## Documentation

* [Architecture decision records](docs/adr/README.md) — why the blueprint is built this way.
* [Architecture diagrams](docs/diagrams/architecture.md) — system context and the four-pipeline flow.
* [Runbooks](docs/runbooks/README.md) — provision, register, run, and evaluate step by step.
* [Contracts reference](docs/CONTRACTS.md) — each component's inputs/outputs mapped to the typed
  contracts (for wiring pipelines without reading code).
* [Agent guidance](AGENTS.md) — machine-readable conventions for AI assistants.
* [Migration plan](MIGRATION.md) — scope, decisions, and phase checklist.

## Requirements

* Python ≥ 3.11 for development (the GPU runtime pins Python 3.10; code targets the 3.10 floor).
* An Azure subscription with permission to create an Azure ML workspace and supporting resources.
* Terraform and the Azure CLI for provisioning.
