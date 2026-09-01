# Infrastructure

Terraform for the Azure ML workspace and supporting resources this project runs on. The stack
is moved as-is from `naturalis/ai-sequence-identification` (`infra/h1h3`) so it manages the
**existing** Naturalis environments rather than provisioning new ones.

```text
infra/
  aml-workspace/   # Azure ML workspace stack: resource group, user-assigned identity, storage,
                   # container registry, key vault, log analytics, application insights, the
                   # Azure ML workspace, compute clusters, datastores, and RBAC.
```

## Environments

Two environments share this stack, selected by backend config and its own state key:

| Environment | Backend config | State key |
|-------------|----------------|-----------|
| dev | [aml-workspace/dev.tfbackend](aml-workspace/dev.tfbackend) | `h1h3.terraform.tfstate` |
| stable | [aml-workspace/stable.tfbackend](aml-workspace/stable.tfbackend) | `h3-stable.terraform.tfstate` |

State is stored in the `natstoaiseqtfstatedev` storage account (`tfstate` container) using Entra
auth (`use_azuread_auth`), not access keys.

## Prerequisites

- Terraform >= 1.6 and the Azure CLI, authenticated to the subscription.
- Permission to manage the existing Azure ML workspace and its supporting resources.
- A `<env>.tfvars` file (gitignored) with the subscription, Entra group object IDs, compute
  clusters, and datastore definitions. Copy [aml-workspace/dev.tfvars.example](aml-workspace/dev.tfvars.example)
  as a starting point.

## Deploy

```bash
cd infra/aml-workspace

cp dev.tfvars.example dev.tfvars   # fill in your values (gitignored)

./deploy.sh dev                    # init + validate + save a plan
./deploy.sh dev --apply            # apply the saved plan after review
```

The `deploy.sh` wrapper defaults the backend config and var file to `<env>.tfbackend` /
`<env>.tfvars`, keeps per-environment init data and saved plans separate, and only applies when
`--apply` is passed. Use `stable` in place of `dev` to target the stable environment.

## Secrets and state

`*.tfvars` (non-`.example`) and `*.tfstate` are gitignored — never commit subscription IDs,
Entra group object IDs, or state. The `*.tfbackend` files are committed on purpose because they
contain only the state storage account, container, and key (no secrets) and pin the two
environments. Runtime secrets belong in Key Vault.
