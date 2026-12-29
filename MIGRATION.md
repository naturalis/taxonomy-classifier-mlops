# Migration plan and decision record

This document tracks the extraction of the production MLOps pipeline from
an earlier project into this blueprint repository. It is the historical
checklist during migration; durable decisions also live as ADRs under [docs/adr/](docs/adr).

The infrastructure and backend arrangements below describe the original migration and have
since changed; see [infra/README.md](infra/README.md) for current deployment instructions.

## Confirmed decisions

| Topic | Decision |
|-------|----------|
| Scope | Move the whole production blueprint: core package, components, jobs, environments, infra, tests, CI, scripts, MLOps ADRs. Exclude harness, H1/H2, EDA, spikes. |
| Package name | `taxonomy_classifier_mlops` (repo `taxonomy-classifier-mlops`). |
| Distribution | Source install (`pip install -e .`); wheel/dependency model deferred (ADR 002). |
| Framework/domain split | Target `core`/`domain` seam; move whole first, refactor later (ADR 003). |
| Scripts | Essential; included. |
| Sample data | **Synthetic** sample dataset (generator + committed `samples/`); chosen over datastore extraction to avoid licensing constraints and keep it reproducible. |
| Reference DB | Consumer-supplied; validated by a reference-mode gate + report (ADR 009). |
| Infra | Reusable Terraform module + per-env roots; parameterized naming. |
| State backend | azurerm (Azure Storage) with azuread auth; one state key per env. |
| Auth | `az login` locally and managed identity in the Azure ML runtime; no long-lived secrets. |
| Secrets | `.tfvars` gitignored + `.example` templates; runtime secrets via Key Vault. |
| CI | Two-tier: fast PR gate (lint+unit) + Azure-gated validate on smoke jobs. |
| Environments | Pinned CPU/GPU images; build+push to ACR; versioned; Python 3.10 floor. |
| ADR versioning | Fresh series in this repo with provenance notes to the originating ADRs (ADR 002). |
| Repo relationship | Fork-and-freeze now; converge to blueprint-as-dependency later (ADR 002). |
| Git history | None imported; verify no legacy-framework references transfer (ADR 002). |
| Harness convergence | Production path only in v1; converge experiments onto typed components later (ADR 010). |
| Docs | All must-haves: README golden path, diagrams, ADR index, assumptions, AGENTS.md, per-area instructions, runbooks, CONTRACTS.md. |

## Phase checklist

- [x] **P0** — Scaffold: structure, package skeleton, tooling (pyproject, pre-commit, flake8,
  gitignore), CI skeleton, ADR 001/002/003, this tracker.
- [ ] **P1** — Move the core package as `taxonomy_classifier_mlops`; rename imports; tests green.
- [x] **P2** — Move components, environments, scripts, and the devcontainer (lean). Jobs copied;
  templating off private datastores still pending.
- [x] **P3** — Move the H1/H3 infra as-is from the originating repo (into `infra/aml-workspace`) so
  it manages
  the existing `dev` and `stable` environments (committed `<env>.tfbackend`, unchanged addresses
  and naming). No reusable-module refactor: the goal is to support existing infra, not a generic
  blueprint. `terraform validate` is run locally.
- [x] **P4** — Local quality gates only: pre-commit (lint/format/type/secrets) + `pytest`, with
  `terraform fmt/validate` and `az ml job validate` run on demand. GitHub Actions is not enabled
  in the organization, so no CI workflows are committed.
- [x] **P5** — Reference DB validation gate + `reference_validation_report.json` (ADR 009):
  `reference_validation` module, CLI entrypoint, and tests.
- [x] **P6** — Generate a **synthetic** sample dataset (no Azure, no licensing): generator script,
  committed `samples/`, and a golden-path test.
- [x] **P7** — Docs: CONTRACTS.md, architecture diagrams, ported ADRs (004–008, 011) with
  provenance, runbooks, and README golden path.
- [ ] **P8 (deferred)** — Framework/domain seam (ADR 003, Proposed) and templating jobs off
  private datastores are deferred to a follow-up PR to keep this migration reviewable.
- [ ] **P9** — Final sweep (no legacy refs, tests green) and push.

## Source mapping (originating project → blueprint)

| Originating project | Blueprint |
|--------------------------------------------|-----------|
| Original source package | `src/taxonomy_classifier_mlops/` |
| `components/` | `components/` |
| `jobs/` | `jobs/` (templated) |
| `environments/` | `environments/` |
| `infra/h1h3/` | `infra/aml-workspace/` (moved as-is) |
| `tests/` | `tests/` |
| `scripts/` | `scripts/` |
| `docs/adr_mlops/` (ADR 001–007 + diagrams) | `docs/adr/` + `docs/diagrams/` |
| `.devcontainer/` | `.devcontainer/` (lean: Python image + Azure/GH/Terraform features) |
| `.github/workflows/ci.yml` | removed (GitHub Actions not enabled) |
