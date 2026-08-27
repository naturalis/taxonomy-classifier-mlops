# Infrastructure

Terraform for provisioning the Azure ML workspace and its dependencies that the blueprint runs
on. The code is split into a reusable module and per-environment roots.

```text
infra/
  modules/
    aml-workspace/   # reusable module: resource group, user-assigned identity, storage,
                     # container registry, key vault, log analytics, application insights,
                     # the Azure ML workspace, compute clusters, datastores, and RBAC.
  envs/
    dev/             # dev environment root: calls the module and holds backend/tfvars.
```

## What the module provisions

An Azure ML workspace with a managed identity, a dedicated storage account, an Azure Container
Registry, Key Vault, Log Analytics, Application Insights, one or more compute clusters, and
optional datastores over consumer-supplied storage accounts. Resource names are generated from
`name_prefix`, `environment`, and a random suffix.

## Prerequisites

- Terraform >= 1.6 and the Azure CLI (both provided by the devcontainer).
- An Azure subscription and permission to create the resources above.
- A Terraform state backend: an Azure Storage account and container (see the bootstrap note
  below). State uses the `azurerm` backend with Entra (`use_azuread_auth`) — no access keys.
- Entra ID group object IDs for the platform-admin, ML-engineer, and data-scientist roles.

## Deploy (dev)

```bash
cd infra/envs/dev

# 1. Provide configuration (gitignored).
cp dev.tfbackend.example dev.tfbackend   # fill in your state account
cp dev.tfvars.example    dev.tfvars      # fill in subscription, groups, compute, datastores

# 2. Plan (default) and apply.
./deploy.sh dev                          # init + validate + save a plan
./deploy.sh dev --apply                  # apply the saved plan after review
```

The `deploy.sh` wrapper keeps per-environment init data and saved plans separate; it applies
only when `--apply` is passed.

## Adding an environment

Copy `envs/dev` to `envs/<env>`, adjust `name_prefix`/`environment`, and create `<env>.tfbackend`
and `<env>.tfvars`. Each environment gets its own state key so plans and applies stay isolated.

## Secrets and state

`*.tfvars` and `*.tfbackend` (non-`.example`) are gitignored — never commit subscription IDs,
Entra group object IDs, or storage account names. Runtime secrets belong in Key Vault, and
GitHub-to-Azure authentication uses OIDC federated credentials rather than stored secrets.
