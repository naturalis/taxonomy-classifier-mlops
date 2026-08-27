---
title: Embeddings Data Migration Plan
description: Plan for migrating embeddings data from the large-files storage account to the dedicated embeddings datastore
author: AI Sequence Identification Team
ms.date: 2026-05-03
ms.topic: how-to
---

## Overview

Move all embeddings data currently stored in two containers (`referencedata`, `sequences`)
on `$SRC_ACCOUNT` into the dedicated AzureML embeddings datastore backed by
`$DST_ACCOUNT` / container `embeddings`.

After migration, AML jobs reference embeddings via:

```text
azureml://subscriptions/<SUBSCRIPTION_ID>/resourcegroups/<RESOURCE_GROUP>/workspaces/<WORKSPACE>/datastores/embeddings/paths/
```

## Source inventory

### Container `referencedata` at `$SRC_ACCOUNT`

| Blob path | Size |
|---|---|
| `UNITE/20250219/embeddings/barcodemamba/UNITE_public_all_19.02.2025.npz` | ~4.9 GB |
| `UNITE/20250219/embeddings/omni-dna-20m/UNITE_public_all_19.02.2025.npz` | ~3.4 GB |
| `samples/BOLD/20260327/embeddings/omni-dna-20m/BOLD_10k_sample.npz` | ~1.1 MB |
| `samples/UNITE/20250219/embeddings/omni-dna-20m/unite_sample_1k.npz` | ~1.1 MB |

### Container `sequences` at `$SRC_ACCOUNT`

| Blob path | Size |
|---|---|
| `ITS/20260212/embeddings/barcodemamba/ITS_2026-02-12.npz` | ~216 MB |
| `ITS/20260212/embeddings/omni-dna-20m/ITS_2026-02-12.npz` | ~151 MB |
| `samples/ITS/20260212/embeddings/omni-dna-20m/its_query_sample_1k.npz` | ~12 KB |

## Destination layout

All blobs land in the `embeddings` container on `$DST_ACCOUNT`.
The path structure preserves the original container as a top-level prefix:

```text
embeddings/
  referencedata/UNITE/20250219/barcodemamba/UNITE_public_all_19.02.2025.npz
  referencedata/UNITE/20250219/omni-dna-20m/UNITE_public_all_19.02.2025.npz
  referencedata/samples/BOLD/20260327/omni-dna-20m/BOLD_10k_sample.npz
  referencedata/samples/UNITE/20250219/omni-dna-20m/unite_sample_1k.npz
  sequences/ITS/20260212/barcodemamba/ITS_2026-02-12.npz
  sequences/ITS/20260212/omni-dna-20m/ITS_2026-02-12.npz
  sequences/samples/ITS/20260212/omni-dna-20m/its_query_sample_1k.npz
```

The redundant `embeddings/` path component from the source is stripped because the
destination container itself is named `embeddings`.

## Branch and execution plan

### Step 1 — Create feature branch

```bash
git checkout -b feature/migrate-embeddings-to-dedicated-store
```

### Step 2 — Run the migration script

```bash
./scripts/migrate-embeddings/migrate-embeddings.sh
```

The script:

* Authenticates via Azure CLI (`AZCOPY_AUTO_LOGIN_TYPE=AZCLI`)
* Copies each source blob to the destination using `azcopy copy` with `--put-md5`
* Verifies the copy by checking that the destination blob exists and sizes match
* Logs each operation with pass/fail status
* Performs a dry-run by default; pass `--execute` to perform the actual copy

### Step 3 — Update `config_its_aml.yaml`

Replace the `az storage blob download` commands in the AML setup command
to download from the new embeddings datastore instead of `stolargefilesdeva8usci`:

```yaml
setup_command: >-
  az login --identity &&
  mkdir -p /tmp/data &&
  az storage blob download --account-name $DST_ACCOUNT
  --container-name embeddings
  --name "referencedata/UNITE/20250219/omni-dna-20m/UNITE_public_all_19.02.2025.npz"
  --file /tmp/data/unite_ref.npz --auth-mode login &&
  az storage blob download --account-name $DST_ACCOUNT
  --container-name embeddings
  --name "sequences/samples/ITS/20260212/omni-dna-20m/its_query_sample_1k.npz"
  --file /tmp/data/its_query.npz --auth-mode login &&
  az storage blob download --account-name $SRC_ACCOUNT
  --container-name referencedata
  --name "UNITE/20250219/UNITE_taxonomy.txt"
  --file /tmp/data/taxonomy.txt --auth-mode login
```

> Note: The taxonomy file (`UNITE_taxonomy.txt`) is NOT an embedding and stays on
> `$SRC_ACCOUNT`.

### Step 4 — Verify AML identity has read access

Confirm that the AML managed identity has
`Storage Blob Data Reader` on `$DST_ACCOUNT`. If not, add a role
assignment in `infra/h1h3/main.tf`.

### Step 5 — (Optional) Delete source embeddings

After verifying the migration, delete the embeddings blobs from
`$SRC_ACCOUNT` to avoid duplication. This is a separate, manual step.

### Step 6 — Commit and open PR

```bash
git add scripts/migrate-embeddings/ experiments/retrieval_H1/experiment/config_its_aml.yaml
git commit -m "feat: migrate embeddings data to dedicated datastore"
git push -u origin feature/migrate-embeddings-to-dedicated-store
```

## Rollback

If the migration fails or downstream jobs break:

* AML jobs can be pointed back to the original paths on `$SRC_ACCOUNT`
  by reverting the `config_its_aml.yaml` change
* Source data remains untouched until Step 5 is explicitly executed

> `$SRC_ACCOUNT` and `$DST_ACCOUNT` refer to the variables defined in
> `migrate-embeddings.sh`.
