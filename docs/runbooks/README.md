# Runbooks

Operational guides for running the blueprint end to end. They assume the devcontainer (Azure
CLI, Terraform, Python) or an equivalent local setup.

## 1. Provision Azure

See [infra/README.md](../../infra/README.md). In short:

```bash
cd infra/aml-workspace
cp dev.tfbackend.example dev.tfbackend  # configure existing state storage
cp dev.tfvars.example dev.tfvars   # subscription, Entra groups, compute, datastores
./deploy.sh dev            # plan using your backend and variables
export TF_DATA_DIR="$PWD/.terraform/dev"
terraform apply .tfplans/dev.tfplan  # review and apply the saved plan
```

For another environment, create its own backend and variable files. Outputs include the
workspace name, resource group, storage, and container registry.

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

Start with the portable smoke jobs, which bind the committed synthetic `samples/` and need no
private data, to confirm wiring:

```bash
az ml job create --file jobs/dataset_smoke.yml --workspace-name "$WS" --resource-group "$RG"
az ml job create --file jobs/dataset_query_smoke.yml --workspace-name "$WS" --resource-group "$RG"
az ml job create --file jobs/dataset_ground_truth_smoke.yml --workspace-name "$WS" --resource-group "$RG"
```

Then run the portable four-stage pipeline ([jobs/mlops_smoke.yml](../../jobs/mlops_smoke.yml)),
which chains dataset → training → inference → evaluation on the same synthetic `samples/`. It
needs a `cpu-cluster` (dataset/evaluation) and a `gpu-t4-lowpri` cluster (training/inference);
validate the graph first without executing it:

```bash
az ml job validate --file jobs/mlops_smoke.yml --workspace-name "$WS" --resource-group "$RG"
az ml job create   --file jobs/mlops_smoke.yml --workspace-name "$WS" --resource-group "$RG"
```

For a full CO1 run, adapt an example under `jobs/examples/co1/` to your own
reference/query data. Track progress in the Azure ML studio or with `az ml job show -n <run-name>`.

## 5. Read the evaluation report

The evaluation stage writes a metrics report to its `report` output folder. The metrics and how
to interpret them (F1, hierarchical F1, biological consistency, confidence binning, over-
classification) are defined in [docs/CONTRACTS.md](../CONTRACTS.md) and ADR 008.

## 6. Add an experiment

An experiment is a parameterized job — you do not edit components. Copy a job in `jobs/`, change
the parameters (model, ranks, crop settings, dataset version), and submit. Keep changes to the
pipeline shape in the components and their typed contracts, updating
[docs/CONTRACTS.md](../CONTRACTS.md) alongside.
