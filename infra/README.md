# Infrastructure

This repository contains the Terraform stack for an Azure ML workspace and its supporting
resources. It does not depend on another repository. Configure a separate, existing Azure
Storage backend and your own deployment variables before provisioning.

```text
infra/
  aml-workspace/   # Azure ML workspace stack: resource group, user-assigned identity, storage,
                   # container registry, key vault, log analytics, application insights, the
                   # Azure ML workspace, compute clusters, datastores, and RBAC.
```

## Environments

Each environment uses a local `<env>.tfbackend` file pointing to a pre-existing Azure Storage
account and container, with a unique state key. The backend uses Entra authentication
(`use_azuread_auth`), not access keys. These files are gitignored.

## Prerequisites

- Terraform >= 1.6 and the Azure CLI, authenticated to the subscription.
- To run the mocked infrastructure tests with `terraform test`, Terraform >= 1.7 is required.
- Permission to create and manage the Azure ML workspace and supporting resources, and to
  access the pre-existing state storage account and container.
- A `<env>.tfvars` file (gitignored) with the subscription, Entra group object IDs, compute
  clusters, and datastore definitions. Copy [aml-workspace/dev.tfvars.example](aml-workspace/dev.tfvars.example)
  as a starting point.

## Deploy

```bash
cd infra/aml-workspace

cp dev.tfbackend.example dev.tfbackend  # set your state storage account, container and key
cp dev.tfvars.example dev.tfvars        # fill in your values

./deploy.sh dev                    # init + validate + save a plan
export TF_DATA_DIR="$PWD/.terraform/dev"
terraform apply .tfplans/dev.tfplan  # review and apply the saved plan
```

The `deploy.sh` wrapper defaults the backend config and var file to `<env>.tfbackend` /
`<env>.tfvars` and keeps per-environment init data and saved plans separate. Its `--apply`
option generates a new plan and applies it immediately; use the commands above to review and
apply the exact saved plan instead. For another environment, create its own backend and
variable files.

Existing deployments must restore their original backend coordinates and explicitly supply
their existing `projectdata_storage_accounts` and `datastore_definitions` in the variable file
before planning. These now default to empty lists; applying without them can remove datastore
resources and role assignments from an existing workspace. Review the entire plan carefully.
Never point an existing deployment at a new empty state as a shortcut.

## Secrets and state

`*.tfvars` (non-`.example`) and `*.tfstate` are gitignored — never commit subscription IDs,
Entra group object IDs, or state. Backend files are also gitignored; only the placeholder
example is tracked. Runtime secrets belong in Key Vault.
