# Contracts reference

Each Azure ML component maps to a typed Pydantic parameter model in
`src/taxonomy_classifier_mlops/pipelines/contracts.py`. This page is the single place to learn a
stage's inputs, outputs, and key parameters without reading code, so pipelines (and agents) can
wire stages together correctly. Ports are typed I/O bindings (`uri_file` / `uri_folder` /
`custom_model`); parameters are tunable values.

Full parameter lists, defaults, and validation live in the contract classes; the tables below
cover the ports and the parameters most often set per run.

## Dataset (`dataset` component → `DatasetParams` / `QueryDatasetParams` / `GroundTruthParams`)

One component with a `--mode` selector dispatches to three processing modes (see ADR 008).

**Common input**

| Port | Type | Notes |
|------|------|-------|
| `raw` | uri_folder | Source sequences (FASTA) or a tabular id/sequence/label file. |

**Key parameters**

| Parameter | Default | Applies to | Notes |
|-----------|---------|-----------|-------|
| `mode` | `reference` | all | `reference` \| `query` \| `ground_truth`. |
| `crop_mode` | `fixed` | reference, query | `fixed` slice or `primer`-anchored crop. |
| `include_rank` | — | reference, ground_truth | Taxonomic rank to filter on (inclusion); unset keeps all records. |
| `include_rank_values` | — | reference, ground_truth | Comma-separated values to keep at `include_rank` (case-insensitive). Records with a missing/unknown value at the rank are excluded. Required when `include_rank` is set. |
| `subsample_stratify_rank` | `family` | reference | Rank used as the subsample stratum (family-preserving by default). |
| `max_records` | `0` (no cap) | reference, query | Profiling/smoke cap: reads the **first N records in file order** (a non-random head-of-file prefix, applied **before** filtering/dedup/subsample); the rest of the source is discarded. Leave `0` for production — a non-zero value silently drops the tail of the reference. Ignored in `ground_truth` mode (`GroundTruthParams` has no such field). |
| `taxonomy_cleaning` | `default_v1` | reference, ground_truth | Label-cleaning strategy. |
| `match_by` | `id` | ground_truth | `id` \| `sequence_hash` referential key. |
| `coverage_threshold` | `1.0` | ground_truth | Minimum matched fraction to pass. |
| `preprocessing_config_ref` | — | query | Reference `preprocessing_config.json` for crop parity. |
| `reference_dataset` | — (required) | ground_truth | Dataset the labels are validated against. |

> **Ground-truth filtering caveat.** `include_rank` / `include_rank_values` on the `ground_truth`
> mode only drop rows whose label falls outside the selection; they do **not** re-run BLAST/LCA
> against a smaller reference database. Kept rows keep their original full-database labels — read
> filtered metrics as "model vs the original labels, limited to the kept rows."

> **`max_records` is not a sampler.** It truncates to the first N records in file order via
> `islice`, before any filtering, so it exists only to measure runtime/peak memory on a slice.
> A non-zero value in a real run trains on a biased head-of-file prefix and silently omits every
> record past the cut. Set it to `0` for production dataset builds.

**Outputs** (mode-dependent; unused ports are written empty)

| Port | Type | Mode |
|------|------|------|
| `curated` | uri_folder | reference — curated table + `preprocessing_config.json` |
| `splits` | uri_folder | reference — `train_ids.txt` / `val_ids.txt` / `test_ids.txt` |
| `output` | uri_folder | query — `query_sequences.*`; ground_truth — `ground_truth_labels.*` + `validation_report.json` |
| `curated_table`, `train_ids`, `val_ids`, `preprocessing_config` | uri_file | reference — file mirrors for pipeline hand-off |

## Training (`training` component → `TrainingParams`)

| Port | Type | Notes |
|------|------|-------|
| `data` | uri_file | Curated dataset table. |
| `train_ids` / `val_ids` | uri_file | Split id lists. |
| `preprocessing_config` | uri_file | Parity artifact from the dataset stage. |
| `model_output` (out) | custom_model | Trained model directory. |

| Parameter | Default | Notes |
|-----------|---------|-------|
| `model_name` | `zehui127/Omni-DNA-20M` | Base encoder. |
| `encoder_mode` | `finetune` | `frozen` \| `finetune` \| `lora`. |
| `taxonomic_levels` | `phylum,class,order,family,genus` | Ranks with classification heads. |
| `max_seq_length` | `512` | — |
| `epochs` | `10` | — |
| `batch_size` | `32` | — |
| `learning_rate` | `0.00005` | — |

## Inference (`inference` component → `InferenceParams`)

| Port | Type | Notes |
|------|------|-------|
| `model` | custom_model | Trained model from training. |
| `data` | uri_file | Query sequences to classify. |
| `predictions` (out) | uri_folder | `predictions.jsonl`. |

| Parameter | Default | Notes |
|-----------|---------|-------|
| `max_seq_length` | `512` | Must match training. |
| `batch_size` | `64` | — |
| `output_format` | `jsonl` | — |

## Evaluation (`evaluation` component → `EvaluationParams`)

| Port | Type | Notes |
|------|------|-------|
| `predictions` | uri_folder | Model predictions (`.jsonl`). |
| `expected_labels` | uri_file | Reference labels to score predictions against, from any labelled dataset (`.jsonl` or LCA `.tsv`). Required; a supplied path that does not exist raises `FileNotFoundError`. |
| `report` (out) | uri_folder | `evaluation_report.json` (`model_metrics` + `comparable_metrics`), per-record detail (`model_evaluation_records.jsonl`), and `eval_metadata.json` (run provenance for cross-run comparison). |

| Parameter | Default | Notes |
|-----------|---------|-------|
| `metrics` | `f1,hierarchical_f1,biological_consistency,confidence_binning,over_classification` | Supported metrics; the entrypoint default derives from `SUPPORTED_EVALUATION_METRICS`. |
| `taxonomic_levels` | `species,genus,family` | Ranks to score. |
