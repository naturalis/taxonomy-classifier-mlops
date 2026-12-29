
<table>
  <tr>
    <td><img src="assets/logo.png" alt="Naturalis Biodiversity Center logo" width="180"></td>
    <td><h1>Taxonomy Classifier MLOps</h1></td>
  </tr>
</table>

An **MLOps blueprint** for taxonomy-classification experimentation on Azure ML.

Clone it, provision Azure with Terraform, and run a four-stage pipeline —
**dataset → training → inference → evaluation** — on your own sequence data via configuration.
The blueprint ships typed pipeline contracts, CPU/GPU environments, infrastructure as code, a
pytest suite, and documentation designed for both people and AI agents to consume.

## What's inside

| Area | Path | Purpose |
|------|------|---------|
| Core package | `src/taxonomy_classifier_mlops/` | Pipeline logic behind typed contracts |
| Components | `components/` | Azure ML SDK v2 command components (one per stage) |
| Jobs | `jobs/` | Runnable smoke jobs and templated experiment pipelines |
| Environments | `environments/` | Reproducible CPU/GPU Docker images |
| Infrastructure | `infra/` | Terraform stack for the Azure ML workspace and compute |
| Tests | `tests/` | Pytest coverage for pipelines, contracts, and supporting logic |
| Docs | `docs/` | ADRs, diagrams, runbooks, contracts, agent guidance |

## Quickstart

Follow the [runbooks](docs/runbooks/README.md) to provision a workspace, configure compute, and
register the environments. Configure your own Terraform state backend and variables as described
in [the infrastructure guide](infra/README.md).
The portable end-to-end smoke job uses synthetic samples and requires both `cpu-cluster` and
`gpu-t4-lowpri`:

```bash
# Validate the four-stage pipeline without submitting it.
az ml job validate --file jobs/mlops_smoke.yml --workspace-name <workspace> --resource-group <resource-group>

# Submit the pipeline; it writes an evaluation report to its report output.
az ml job create --file jobs/mlops_smoke.yml --workspace-name <workspace> --resource-group <resource-group>
```

The job examples in [jobs/examples/co1/](jobs/examples/co1/) reference project-specific
datastores; replace those paths with data you can access before running or adapting
them. The portable smoke jobs and their prerequisites are documented in the runbooks.

## Documentation

* [Architecture decision records](docs/adr/README.md) — why the blueprint is built this way.
* [Architecture diagrams](docs/diagrams/architecture.md) — system context and the four-pipeline flow.
* [Runbooks](docs/runbooks/README.md) — provision, register, run, and evaluate step by step.
* [Contracts reference](docs/CONTRACTS.md) — each component's inputs/outputs mapped to the typed
  contracts (for wiring pipelines without reading code).
* [Agent guidance](AGENTS.md) — machine-readable conventions for AI assistants.

## Requirements

* Python ≥ 3.11 for development and local package use, as required by `pyproject.toml`.
* An Azure subscription with permission to create an Azure ML workspace and supporting resources.
* Terraform and the Azure CLI with the ML extension for provisioning and job submission.
