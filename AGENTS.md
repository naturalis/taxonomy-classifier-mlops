# Agent guidance

Machine-readable conventions for AI assistants working in this repository. Humans should read
[README.md](README.md) and [docs/adr/README.md](docs/adr/README.md) first.

## What this repo is

A production MLOps blueprint for taxonomy-classification experimentation on Azure ML. It is a
four-stage pipeline — dataset, training, inference, evaluation — implemented as Azure ML SDK v2
components over a first-party Python package (`taxonomy_classifier_mlops`) driven by typed
Pydantic contracts.

## Ground rules

* Read [docs/adr/](docs/adr) before changing architecture, contracts, or infrastructure.
* Keep the reusable framework (`core`) free of taxonomy specifics; taxonomy logic belongs in
  `domain` (see ADR 003).
* Every component input/output must stay consistent with the typed contracts and
  [docs/CONTRACTS.md](docs/CONTRACTS.md). Update both together.
* Never commit data, model weights, credentials, or `.tfvars`. Secrets go through Key Vault;
  Azure auth uses `az login` (managed identity in Azure ML runtime); no long-lived secrets.
* Match the existing style: black and flake8 at line length 100, isort, mypy at the 3.10 floor.
  Run `pre-commit run --all-files` before proposing changes.

## Common tasks

| Task | Where to look |
|------|---------------|
| Add or change a pipeline parameter | `core/pipelines/contracts.py` + the stage component YAML + `docs/CONTRACTS.md` |
| Add a new evaluation metric | `domain/metrics/` implementing the `core` `Metric` protocol |
| Add an experiment | copy a templated job in `jobs/`, set parameters, do not edit components |
| Provision or change infra | `infra/aml-workspace` root (select the environment with its `<env>.tfbackend` / `<env>.tfvars`) |
| Validate a consumer reference database | reference-mode dataset job (ADR 009) |

## Verification

* Fast checks: `pytest -m "not integration and not smoke"`.
* Cloud validation: `az ml component create` / `az ml job validate` against a workspace.
