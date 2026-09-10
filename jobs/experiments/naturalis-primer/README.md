# Naturalis primer-cropped experiments (ITS2 / Leray CO1)

Pipeline configs that crop the reference to the **same primer window as the evaluation
queries**, addressing the train/eval sequence-length mismatch found in the earlier
uncropped runs (CO1 reference was full ~658 bp barcodes vs ~313 bp Leray query amplicons;
ITS reference vs ITS2 queries).

## Files

| File | What it is |
|------|------------|
| [co1_leray_primer_sub250k_omni20.yml](co1_leray_primer_sub250k_omni20.yml) | CO1 (BOLD, Animalia) dataset→train→infer→eval pipeline, Leray-primer cropped (`leray_coi`), family-stratified subsample to ITS scale, Omni-DNA-20M. |
| [co1_leray_fwd_primer_sub250k_omni20.yml](co1_leray_fwd_primer_sub250k_omni20.yml) | Same as above but forward-only Leray crop (`leray_coi_fwd`): trims from mlCOIintF to the sequence end (no reverse boundary). |
| [its_its2_primer_sub250k_omni20.yml](its_its2_primer_sub250k_omni20.yml) | ITS (UNITE) pipeline, ITS2-primer cropped (`its2_fits7_its4`), family-stratified subsample, Omni-DNA-20M. |
| [its_fits7_fwd_primer_sub250k_omni20.yml](its_fits7_fwd_primer_sub250k_omni20.yml) | Same as above but forward-only ITS2 crop (`its2_fits7_fwd`): trims from the fITS7 site to the sequence end (no reverse boundary). |

## Key parameters

- **Cropping**: `crop_mode: primer` with `primer_set: leray_coi` (CO1) / `its2_fits7_its4`
  (ITS), `primer_max_mismatches: 2`. Records missing a primer anchor are dropped.
  `leray_coi_fwd` is a forward-only variant (empty reverse) that crops from mlCOIintF to the
  sequence end — the same trim-to-end approach used to build the original cropped databases.
  `its2_fits7_fwd` is the ITS equivalent (fITS7 forward, trim-to-end).
- **Subsample** (both markers matched): `subsample_target: 250000`,
  `subsample_min_per_family: 5`, `subsample_max_per_family: 2000` — bounds and rebalances
  over-represented families (dominant BOLD insect families for CO1).
- **Model**: `zehui127/Omni-DNA-20M`, full fine-tune, `max_seq_length: 1024`, 10 epochs.

## Run

The pipelines target the dedicated (non-preemptible) A100 cluster `gpu-a100-ded` for GPU
stages and `cpu-cluster` for dataset/evaluation. The `gpu-a100-ded` cluster must already
exist in the workspace (its provisioning is managed separately, not in this repo); adjust
`settings.default_compute` if you use a different cluster.

```bash
az ml job create -f co1_leray_primer_sub250k_omni20.yml -g <rg> -w <ws>
az ml job create -f its_its2_primer_sub250k_omni20.yml -g <rg> -w <ws>
```

## Provenance

Captured from workspace `mlws-ai-seq-dev-dl31x0` runs and re-templated onto the repo
components.
