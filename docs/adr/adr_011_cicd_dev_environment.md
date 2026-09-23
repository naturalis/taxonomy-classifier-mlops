---
title: "ADR 011: CI Runner Environment and Devcontainer Reuse"
description: "Records how the CI runner environment relates to the devcontainer and the Azure ML runtime environments"
author: Naturalis
ms.date: 2026-07-09
ms.topic: reference
---

# ADR 011. CI Runner Environment and Devcontainer Reuse

> Adapted from the `ai-sequence-identification` MLOps ADR 006.

**Date**: 2026-07-09

> [!NOTE]
> **Amendment 2026-09-01:** GitHub Actions is not enabled for this organization and there are no
> near-term plans to enable it, so no CI workflows are committed to this repository. The quality
> gates below run locally (and in the devcontainer) via `pre-commit` and `pytest`; the CI-runner
> reasoning in this ADR is retained for if/when Actions is enabled.

**Work Required**:

* Local quality gates (`pre-commit` + `pytest`) and the Code row of the pre-production checklist

## Context

The project has three environment layers that must not be conflated:

* **Local dev**: a devcontainer already exists at [.devcontainer/](../../.devcontainer/devcontainer.json) (Dockerfile, docker-compose, GPU compose, lifecycle scripts).
* **CI runner**: runs lint, type, and tests on pull requests.
* **ML runtime**: runs training and inference on Azure ML, using the registered environments in [environments/](../../environments/) (`h3-cpu`, `h3-gpu-train`).

The minimal CI ([ADR 007](adr_007_testing_strategy.md)) currently uses `actions/setup-python` plus pip and pre-commit. The question is whether the CI runner should instead run inside the existing devcontainer for dev/CI parity. This matters because a Python-version mismatch (base Python 3.9 versus the project's 3.11) already caused a pre-commit failure earlier in the project.

## Decision

Keep the CI runner and the ML runtime as separate concerns, and adopt the devcontainer in CI only as a parity upgrade, not a prerequisite:

* **CI runner (now)**: keep the fast `setup-python` plus pip and pre-commit approach for the fast tier. It is quick, simple, and green.
* **CI runner (when drift recurs)**: run CI inside the existing devcontainer via the `devcontainers/ci` action, using a **prebuilt, lean image pushed to GHCR** (CPU/dev tools only, not the GPU compose profile) so the image is pulled and cached rather than rebuilt per run.
* **ML runtime**: continue to use the Azure ML environments for training and inference jobs. The devcontainer is never used to run ML jobs.
* **Shared dependency pinning (priority)**: the devcontainer, CI, and the `h3-cpu` Azure ML environment should install from the same pinned dependency source so the three layers cannot drift. This is the highest-value structural change and is independent of whether CI runs inside the devcontainer.

## Alternative Options

* **Run CI inside the devcontainer now**: Rejected for the MVP. It guarantees dev/CI parity but rebuilding or pulling a potentially heavy dev image on every PR is slower than the current fast tier; the parity benefit does not yet justify the cost.
* **Ignore the devcontainer for CI entirely**: Rejected as the long-term stance. Given the earlier Python-version mismatch, a parity path should be available and is cheap to adopt because the devcontainer already exists.
* **Use the Azure ML environment image as the CI image**: Rejected. The `h3-gpu-train` image is GPU-oriented and heavy; CI needs only CPU lint and test tooling. Shared *pins* (not shared images) give the parity benefit without the weight.

## Consequences

Positive outcomes:

* Fast, simple CI now, with a clear, low-effort upgrade path to full dev/CI parity when needed.
* Clear separation of the CI runner from the ML runtime avoids pulling GPU layers into CI.
* Shared dependency pinning removes the most common source of drift across the three layers.

Negative and neutral outcomes:

* Until shared pinning is implemented, the CI `setup-python` toolchain and the devcontainer can still diverge; the pre-commit `language_version` pins mitigate but do not eliminate this.
* Adopting `devcontainers/ci` later requires maintaining a prebuilt GHCR image and its cache.
* This ADR records the CI-environment stance; it does not itself change the current CI workflow.
