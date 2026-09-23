#!/usr/bin/env bash
# Provision the local development environment for the blueprint. GPU training and inference run
# on Azure ML compute, so no CUDA/model dependencies are installed here.
set -euo pipefail

echo "==> Creating virtual environment and installing the package (dev + data extras)..."
python -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,data]"

echo "==> Installing pre-commit hooks..."
pre-commit install --install-hooks

echo "==> Ready. Azure CLI, GitHub CLI, and Terraform are available via devcontainer features."
echo "    Activate the environment with: source .venv/bin/activate"
