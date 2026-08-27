---
title: Pipeline Jobs — Prepare and Run
description: Portable sample-based smoke jobs and Naturalis real-data examples for the pipeline stages
author: Naturalis
ms.date: 2026-08-27
ms.topic: how-to
---

## Pipeline jobs — prepare and run

Azure ML SDK v2 pipeline jobs that run the dataset, training, inference, and evaluation stages.
Each job instantiates one or more [components](../components/README.md) with concrete data
paths, parameters, and compute, and submits it to the workspace.

### Layout

- **`jobs/*.yml`** — **portable** smoke jobs that bind the committed synthetic
  [`samples/`](../samples/README.md), so they run with **no private data**:
  - `dataset_smoke.yml` — dataset **reference** mode on the sample FASTA.
  - `dataset_query_smoke.yml` — dataset **query** mode on the sample queries.
  - `dataset_ground_truth_smoke.yml` — dataset **ground_truth** mode with referential validation.
- **`jobs/examples/naturalis/`** — the original Naturalis CO1 pipeline jobs (dataset build,
  training, inference, end-to-end, and resume flows). These reference **private Naturalis
  datastores** (`projectdata`, `sequences`) and are provided as reference examples, not as
  runnable blueprint defaults. See [jobs/examples/naturalis/README.md](examples/naturalis/README.md).

Layering: [src/](../src/README.md) holds the Python package the stages run; each
`../components/<stage>/component.yml` is a reusable stage template that uploads `src/` and
runs an entrypoint; the job files here wire those components together.

## Prerequisites

- Azure CLI with the ML extension, authenticated to the target workspace:

  ```bash
  az login
  az extension add -n ml   # if not already installed
  az configure --defaults workspace=<workspace> group=<resource-group>
  ```

  With these defaults set you can omit `--workspace-name`/`--resource-group` on every command
  below. Alternatively pass them explicitly.
- Access to the referenced datastores in the workspace: `projectdata` (BOLD reference,
  read-only), `sequences` (CO1 raw), and `workspaceblobstore` (writable outputs).
- Compute clusters provisioned (see [infra/h1h3/](../infra/h1h3/)): `cpu-cluster`,
  `gpu-t4-lowpri`, and `gpu-NC24ADS-a100-lowpri`.

## One-time setup

1. Register the environments the components reference (idempotent; skip if already present):

   ```bash
   az ml environment create --file environments/cpu/environment.yml   # -> azureml:h3-cpu:1
   az ml environment create --file environments/gpu/environment.yml   # -> azureml:h3-gpu-train:3
   ```

   Components pin these by `name:version` (`azureml:h3-cpu:1` for dataset,
   `azureml:h3-gpu-train:3` for training and inference). If you rebuild an environment and its
   version changes, update the `environment:` field in the affected `components/*/component.yml`.

2. **Components need no pre-registration.** Every job references its components by local path
   (`component: ../components/<stage>/component.yml`) and each component uploads `code: ../../src`,
   so Azure ML packages the current working-tree `src/` and infers the components at submit time.
   Because the run uses the working-tree snapshot, commit (or at least save) your changes before
   submitting.

## Job catalog

| Job | Stages | Compute | Purpose |
|-----|--------|---------|---------|
| [dataset_smoke.yml](dataset_smoke.yml) | dataset | `cpu-cluster` | Smoke-test the dataset stage end to end on a small CO1 input (Parquet output). |
| [dataset_co1_slice.yml](dataset_co1_slice.yml) | dataset | `cpu-cluster` | Sampled-slice measurement (`max_records`) to gauge runtime and peak memory before a full run. |
| [dataset_co1_train.yml](dataset_co1_train.yml) | dataset | `cpu-cluster` | Training-oriented full build with `subsample` on (bounded, family-balanced train split). |
| [dataset_co1_full.yml](dataset_co1_full.yml) | dataset | `cpu-cluster` | Full CO1 build (~19.3M records) streamed from the BOLD release; leakage-safe stratified split. |
| [training_smoke.yml](training_smoke.yml) | training | `gpu-t4-lowpri` | Smoke-test training: load OmniDNA-20M, run one epoch, write the model artifact. |
| [inference_smoke.yml](inference_smoke.yml) | inference | `gpu-t4-lowpri` | Smoke-test inference: load a model artifact and write `predictions.jsonl`. |
| [mlops_subsample_smoke.yml](mlops_subsample_smoke.yml) | dataset -> training -> inference | `cpu-cluster` (dataset) + A100 (train/infer) | Chained end-to-end smoke on a subsampled slice; registers stage outputs as data/model assets. |
| [mlops_train_infer_resume.yml](mlops_train_infer_resume.yml) | training -> inference | A100 | Reuse a completed dataset stage's outputs to iterate on training and inference only. |

All jobs share the same source snapshot and component definitions; they differ only in inputs,
parameters, and compute. Key dataset parameters (`dedup`, `stratify`, `subsample`,
`rare_collapse`, `output_format`, `write_jsonl`, `max_records`) are documented inline in each
job's `description:` block and in the [dataset contract](../src/taxonomy_classifier_mlops/pipelines/contracts.py).

## Run a job

Submit, then monitor:

```bash
# Submit
az ml job create --file jobs/mlops_subsample_smoke.yml

# Watch child-stage status (use the run name returned by create, e.g. calm_pumpkin_...)
az ml job list --parent-job-name <run-name> \
  --query "[].{stage:display_name,status:status}" -o table

# Stream logs until the run reaches a terminal state
az ml job stream -n <run-name>
```

A single-stage dataset/training/inference job has one child; the chained pipelines have one
child per stage. The Studio run URL is printed on submit.

## End-to-end pipeline (dataset -> training -> inference)

The chained pipeline lives in [mlops_subsample_smoke.yml](mlops_subsample_smoke.yml). It:

1. Runs the dataset stage on `cpu-cluster`, writing the curated table plus subsampled train/val
   id files and binding them into the training inputs.
2. Trains OmniDNA-20M on the A100 cluster and writes the model artifact.
3. Scores the curated sequences on the A100 cluster and writes `predictions.jsonl`.

To iterate on training/inference without rebuilding the dataset, run
[mlops_train_infer_resume.yml](mlops_train_infer_resume.yml), which reads a completed dataset
stage's curated table and split ids from `workspaceblobstore`.

## Full-scale CO1 dataset build

[dataset_co1_full.yml](dataset_co1_full.yml) streams the full BOLD 2026-03-27 release
(~19.3M CO1 records after marker filtering) through the two-pass, bounded-memory dataset build,
writing a Parquet curated table and split manifests. It runs on `cpu-cluster`
(STANDARD_D4_V2, 8 vCPU / 28 GiB RAM), which comfortably fits the two-pass memory profile.
Before committing to a full run, use [dataset_co1_slice.yml](dataset_co1_slice.yml) to measure
runtime and peak RSS on a sampled slice; `splits/manifest.json` records `elapsed_seconds`,
`records_per_second`, and `peak_rss_mb`.

## After a run: register tagged catalog assets

Pipeline outputs are auto-registered without catalog tags. To stamp the folder outputs with the
[ADR 002](../docs/adr_mlops/adr_002_dataset_versioning.md) lineage-metadata tags (marker,
reference DB, split seed, stage, run id, `upstream_dataset`), run the post-run helper:

```bash
# Preview the az commands
python scripts/register_run_assets.py --job jobs/mlops_subsample_smoke.yml \
  --aml-run-id <run-name> --dry-run

# Register the tagged assets
python scripts/register_run_assets.py --job jobs/mlops_subsample_smoke.yml \
  --aml-run-id <run-name>
```

See [scripts/README.md](../scripts/README.md) for details. Independently, every stage also
writes a self-describing `lineage.json` sidecar into its output folder (run context, config
hashes, and the upstream chain), so an artifact records what produced it without the registry.

## Before submitting: run the local gates

The same checks CI runs (see [.github/workflows/ci.yml](../.github/workflows/ci.yml)):

```bash
pre-commit run --all-files
pytest -m "not integration and not smoke"
```

Integration and smoke-marked tests exercise the pipeline stages locally and need the heavier
optional dependencies; CI skips them and relies on the Azure ML smoke jobs above for
end-to-end coverage.
