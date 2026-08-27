"""Provenance sidecars for pipeline artifacts.

Each stage writes a ``lineage.json`` next to its primary output so a registered Azure ML
asset is *self-describing*: opening the artifact answers "what data and model produced
this" without navigating the registry or the Studio lineage graph. This closes the gap
where a registered asset (for example ``h3-co1-predictions``) carries no tags, properties,
or description pointing back to its inputs.

Runtime provenance (Azure ML run ids, workspace, experiment) is read from the environment
variables Azure ML injects into every job; outside Azure ML those keys are simply absent,
so the sidecar still records stage inputs, outputs, and config hashes for local runs.

Stages *chain*: a downstream stage embeds the upstream artifact's ``lineage.json`` under
``upstream`` (read from a mounted input folder). The inference predictions sidecar therefore
carries the model's lineage, which in turn carries the ``preprocessing_config_hash`` and the
shared pipeline ``root_run_id`` that ties it back to the dataset stage that produced the
curated table.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LINEAGE_FILENAME = "lineage.json"
LINEAGE_SCHEMA_VERSION = 1

# Azure ML injects these into every job container; absent outside Azure ML. ``root_run_id``
# is the single key that ties every stage and every registered output of one pipeline run
# together, so it is the primary join key when reconstructing provenance.
_RUN_CONTEXT_ENV: dict[str, str] = {
    "run_id": "AZUREML_RUN_ID",
    "root_run_id": "AZUREML_ROOT_RUN_ID",
    "subscription_id": "AZUREML_ARM_SUBSCRIPTION",
    "resource_group": "AZUREML_ARM_RESOURCEGROUP",
    "workspace": "AZUREML_ARM_WORKSPACE_NAME",
    "experiment": "AZUREML_ARM_PROJECT_NAME",
}


def run_context() -> dict[str, str]:
    """Return Azure ML run identifiers from the environment (blank/absent keys omitted)."""
    return {key: os.environ[env] for key, env in _RUN_CONTEXT_ENV.items() if os.environ.get(env)}


def read_upstream(path: Path | None) -> dict[str, Any] | None:
    """Best-effort read of an upstream ``lineage.json`` from a mounted input.

    ``path`` may be the sidecar file itself, the artifact folder that contains it, or a
    parent whose ``best_model/`` subfolder contains it (the training artifact layout).
    Returns ``None`` when no sidecar is found or it cannot be parsed - provenance is
    additive, never a hard dependency of the stage.
    """
    if path is None:
        return None
    path = Path(path)
    if path.is_file() and path.name == LINEAGE_FILENAME:
        candidates = [path]
    else:
        candidates = [path / LINEAGE_FILENAME, path / "best_model" / LINEAGE_FILENAME]
    for candidate in candidates:
        try:
            if candidate.is_file():
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
                return parsed if isinstance(parsed, dict) else None
        except (OSError, json.JSONDecodeError):
            return None
    return None


def write_lineage(
    output_dir: Path,
    *,
    stage: str,
    inputs: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    upstream: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a ``lineage.json`` sidecar into ``output_dir`` and return the record.

    ``upstream`` maps an input name to the parsed upstream sidecar (from :func:`read_upstream`);
    ``None`` entries are dropped so the record only chains lineage that was actually found.
    """
    record: dict[str, Any] = {
        "schema_version": LINEAGE_SCHEMA_VERSION,
        "stage": stage,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run": run_context(),
        "inputs": inputs or {},
        "outputs": outputs or {},
        "config": config or {},
    }
    upstream_clean = {key: value for key, value in (upstream or {}).items() if value}
    if upstream_clean:
        record["upstream"] = upstream_clean

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / LINEAGE_FILENAME).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
