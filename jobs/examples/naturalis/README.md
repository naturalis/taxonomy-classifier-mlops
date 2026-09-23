# Naturalis example jobs

These are the original Naturalis CO1 pipeline jobs, kept as **reference examples**. They
reference **private Naturalis datastores** (`projectdata` for the BOLD reference database,
`sequences` for the CO1 query/LCA data) and some depend on prior-run artifacts, so they are
**not runnable in a clean blueprint** without that data and setup.

Use them as templates for wiring real reference/query data through the pipeline. For portable,
runnable smoke jobs that use the committed synthetic [`samples/`](../../../samples/README.md),
see the jobs in [`jobs/`](../../README.md).

| Job | Purpose |
|-----|---------|
| `dataset_co1_full.yml` / `dataset_co1_slice.yml` / `dataset_co1_train.yml` | Build the CO1 dataset at various scales. |
| `mlops_co1_e0_finetune.yml` / `mlops_co1_e0_frozen.yml` | End-to-end CO1 model runs (E0 finetune / frozen). |
| `mlops_e2e_smoke.yml` / `mlops_subsample_smoke.yml` | End-to-end and subsample smoke runs on CO1 data. |
| `inference_smoke.yml` / `training_smoke.yml` | Stage smoke runs. |
| `mlops_train_infer_resume.yml` / `mlops_train_infer_eval_resume.yml` | Resume flows from prior-run artifacts. |

To adapt one: point the `raw` / `reference_db` inputs at your own datastore paths (or committed
data), update `refdb_source` / `refdb_snapshot` for lineage, and set the compute target.
