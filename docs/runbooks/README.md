# Runbooks

Operational guides for running the blueprint end to end. They assume the devcontainer (Azure
CLI, Terraform, Python) or an equivalent local setup.

## 1. Provision Azure

See [infra/README.md](../../infra/README.md). In short:

```bash
cd infra/envs/dev
cp dev.tfbackend.example dev.tfbackend   # your Terraform state account
cp dev.tfvars.example    dev.tfvars      # subscription, Entra groups, compute, datastores
./deploy.sh dev            # plan
./deploy.sh dev --apply    # apply after review
```

Outputs include the workspace name, resource group, storage, and container registry.

## 2. Register environments and components

Azure ML resolves `azureml:<name>:<version>` references, so the environments and components must
exist in the workspace before jobs run.

```bash
WS=<workspace-name>; RG=<resource-group>

# Environments (build/push happens via ACR tasks or a workflow).
az ml environment create --file environments/cpu/environment.yml --workspace-name "$WS" --resource-group "$RG"
az ml environment create --file environments/gpu/environment.yml --workspace-name "$WS" --resource-group "$RG"

# Components.
for c in components/*/component.yml; do
  az ml component create --file "$c" --workspace-name "$WS" --resource-group "$RG"
done
```

## 3. Validate a reference database

The reference database is consumer-supplied. Run the dataset stage in `reference` mode to ingest
and validate it (schema, marker coverage, duplicate rate, label completeness) before training.
See [ADR 009](../adr/README.md) for the validation contract and the report it emits.

## 4. Run the pipeline

Submit a job. Start with the smoke pipeline to confirm wiring, then a full run.

```bash
az ml job create --file jobs/mlops_e2e_smoke.yml --workspace-name "$WS" --resource-group "$RG"
```

Track progress in the Azure ML studio or with `az ml job show -n <run-name>`.

## 5. Read the evaluation report

The evaluation stage writes a metrics report to its `report` output folder. The metrics and how
to interpret them (F1, hierarchical F1, biological consistency, confidence binning, over-
classification) are defined in [docs/CONTRACTS.md](../CONTRACTS.md) and ADR 008.

## 6. Add an experiment

An experiment is a parameterized job — you do not edit components. Copy a job in `jobs/`, change
the parameters (model, ranks, crop settings, dataset version), and submit. Keep changes to the
pipeline shape in the components and their typed contracts, updating
[docs/CONTRACTS.md](../CONTRACTS.md) alongside.
