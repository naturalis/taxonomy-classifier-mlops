#!/usr/bin/env python3
"""Register a pipeline run's folder outputs as ADR 002-tagged Azure ML data assets.

The pipeline (``jobs/mlops_subsample_smoke.yml`` and friends) writes its curated table,
splits, and predictions to deterministic datastore paths and auto-registers a few file
assets, but those carry no catalog tags. This script re-registers the *folder* outputs as
named data assets with the minimum lineage-metadata tags from
[MLOps ADR 002](../docs/adr_mlops/adr_002_dataset_versioning.md) - the same tag shape as the
existing ``h3-co1-split:1`` asset (``marker``, ``refdb_source``, ``refdb_snapshot``, ``sem``,
``stage``, ``split_seed``, ``aml_run_id``, ``upstream_dataset``) - so provenance is visible in
the Data catalog, not just inside each artifact's ``lineage.json`` sidecar.

It complements the in-artifact ``lineage.json`` sidecars (self-describing files) with
registry-level tags (catalog-visible metadata). Values are read from the pipeline job YAML
(marker, reference DB, split seed, output paths) plus the run id and git commit; nothing is
downloaded, so it works as soon as a run's outputs exist.

Usage::

    # Register curated + split + predictions folder assets for a completed run
    python scripts/register_run_assets.py \\
        --job jobs/mlops_subsample_smoke.yml \\
        --aml-run-id calm_pumpkin_zp972wlmfq

    # Preview the az commands without registering anything
    python scripts/register_run_assets.py --job jobs/mlops_subsample_smoke.yml \\
        --aml-run-id calm_pumpkin_zp972wlmfq --dry-run

Requires the Azure ML CLI (``az ml``) authenticated to the target workspace, either via the
current ``az`` defaults or ``--subscription``/``--resource-group``/``--workspace``.
"""

from __future__ import annotations

import argparse
import subprocess  # nosec B404 - invokes the trusted `az` CLI with argument lists, no shell
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

DEFAULT_NAME_PREFIX = "h3-co1"


@dataclass
class AssetSpec:
    """One data asset to register: a named folder output with its ADR 002 classification."""

    name: str
    path: str
    stage: str
    split_role: str = "na"
    variant: str = "full"
    # Whether this asset's ``upstream_dataset`` tag should point at the curated asset version.
    links_to_curated: bool = False
    extra: dict[str, str] = field(default_factory=dict)


def dataset_variant(dataset_inputs: dict) -> str:
    """Derive the ADR 002 ``variant`` (full/cropped/filtered/cropped-filtered) from inputs."""
    parts: list[str] = []
    crop_mode = dataset_inputs.get("crop_mode", "fixed")
    has_crop_bounds = (
        dataset_inputs.get("crop_start") is not None and dataset_inputs.get("crop_end") is not None
    )
    if crop_mode == "primer" or has_crop_bounds:
        parts.append("cropped")
    if dataset_inputs.get("filter_marker", True):
        parts.append("filtered")
    return "-".join(parts) if parts else "full"


def build_tags(
    spec: AssetSpec,
    *,
    marker: str,
    refdb_source: str,
    refdb_snapshot: str,
    sem_version: str,
    aml_run_id: str,
    git_commit: str,
    created_at: str,
    upstream_dataset: str | None,
) -> dict[str, str]:
    """Build the ADR 002 minimum-lineage tag set for one asset (matches ``h3-co1-split:1``)."""
    tags: dict[str, str] = {
        "marker": marker.lower(),
        "refdb_source": refdb_source,
        "refdb_snapshot": refdb_snapshot,
        "sem": sem_version,
        "stage": spec.stage,
        "split_role": spec.split_role,
        "variant": spec.variant,
        "aml_run_id": aml_run_id,
        "pipeline_git_commit": git_commit,
        "created_at": created_at,
    }
    if upstream_dataset:
        tags["upstream_dataset"] = upstream_dataset
    tags.update(spec.extra)
    return tags


def asset_specs_from_job(job: dict, *, name_prefix: str) -> list[AssetSpec]:
    """Derive the folder-asset specs (curated, split, predictions) from a pipeline job YAML."""
    jobs = job.get("jobs", {})
    dataset = jobs.get("dataset", {})
    dataset_inputs = dataset.get("inputs", {})
    dataset_outputs = dataset.get("outputs", {})
    variant = dataset_variant(dataset_inputs)
    split_seed = str(dataset_inputs.get("split_seed", 42))

    specs: list[AssetSpec] = []
    if "curated" in dataset_outputs and dataset_outputs["curated"].get("path"):
        specs.append(
            AssetSpec(
                name=f"{name_prefix}-curated",
                path=dataset_outputs["curated"]["path"],
                stage="curated",
                variant=variant,
                extra={"parameters": f"split_seed:{split_seed}"},
            )
        )
    if "splits" in dataset_outputs and dataset_outputs["splits"].get("path"):
        specs.append(
            AssetSpec(
                name=f"{name_prefix}-split",
                path=dataset_outputs["splits"]["path"],
                stage="split",
                variant=variant,
                links_to_curated=True,
                extra={"split_seed": split_seed},
            )
        )
    predictions = jobs.get("inference", {}).get("outputs", {}).get("predictions", {})
    if predictions.get("path"):
        specs.append(
            AssetSpec(
                name=f"{name_prefix}-predictions",
                path=predictions["path"],
                stage="predictions",
                variant=variant,
                links_to_curated=True,
            )
        )
    return specs


def _tag_args(tags: dict[str, str]) -> list[str]:
    """Render tags as ``az ml data create --set tags.KEY=VALUE ...`` arguments.

    ``az ml data create`` has no ``--tags`` flag; tags are applied through the generic
    ``--set`` property override (one ``--set`` per tag).
    """
    args: list[str] = []
    for key, value in tags.items():
        args += ["--set", f"tags.{key}={value}"]
    return args


def _az_base(args: argparse.Namespace) -> list[str]:
    base = ["az", "ml", "data", "create"]
    if args.subscription:
        base += ["--subscription", args.subscription]
    if args.resource_group:
        base += ["--resource-group", args.resource_group]
    if args.workspace:
        base += ["--workspace-name", args.workspace]
    return base


def _latest_version(name: str, args: argparse.Namespace) -> str | None:
    """Return the latest registered version of a data asset, or ``None`` if not found."""
    cmd = ["az", "ml", "data", "list", "--name", name, "--query", "[0].version", "-o", "tsv"]
    if args.subscription:
        cmd += ["--subscription", args.subscription]
    if args.resource_group:
        cmd += ["--resource-group", args.resource_group]
    if args.workspace:
        cmd += ["--workspace-name", args.workspace]
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603 - fixed argv
    version = result.stdout.strip()
    return version or None


def _register(cmd: list[str]) -> str | None:
    """Run an ``az ml data create`` command and return the created version, or ``None``."""
    query = ["--query", "version", "-o", "tsv"]
    result = subprocess.run([*cmd, *query], capture_output=True, text=True)  # nosec B603
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"az ml data create failed for: {' '.join(cmd)}")
    return result.stdout.strip() or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--job", required=True, help="Pipeline job YAML the run was submitted from."
    )
    parser.add_argument(
        "--aml-run-id", required=True, help="Parent pipeline run id that produced the outputs."
    )
    parser.add_argument(
        "--name-prefix", default=DEFAULT_NAME_PREFIX, help="Asset name prefix (default h3-co1)."
    )
    parser.add_argument("--sem-version", default="1.0", help="Semantic version tag (default 1.0).")
    parser.add_argument(
        "--git-commit", default=None, help="Pipeline git commit (default: current HEAD)."
    )
    parser.add_argument("--subscription", default=None)
    parser.add_argument("--resource-group", default=None)
    parser.add_argument("--workspace", default=None)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the az commands without running them."
    )
    return parser


def _git_head() -> str:
    try:
        result = subprocess.run(  # nosec B607, B603 - fixed argv, trusted git
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return result.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    job = yaml.safe_load(Path(args.job).read_text(encoding="utf-8"))
    dataset_inputs = job.get("jobs", {}).get("dataset", {}).get("inputs", {})
    marker = str(dataset_inputs.get("marker", "co1"))
    refdb_source = str(dataset_inputs.get("refdb_source", ""))
    refdb_snapshot = str(dataset_inputs.get("refdb_snapshot", ""))
    git_commit = args.git_commit or _git_head()
    created_at = datetime.now(timezone.utc).isoformat()

    specs = asset_specs_from_job(job, name_prefix=args.name_prefix)
    if not specs:
        sys.stderr.write("No registrable folder outputs found in the job YAML.\n")
        return 1

    curated_version: str | None = None
    for spec in specs:
        upstream = None
        if spec.links_to_curated:
            resolved = curated_version or (
                None if args.dry_run else _latest_version(f"{args.name_prefix}-curated", args)
            )
            upstream = f"{args.name_prefix}-curated:{resolved}" if resolved else None
        tags = build_tags(
            spec,
            marker=marker,
            refdb_source=refdb_source,
            refdb_snapshot=refdb_snapshot,
            sem_version=args.sem_version,
            aml_run_id=args.aml_run_id,
            git_commit=git_commit,
            created_at=created_at,
            upstream_dataset=upstream,
        )
        cmd = [
            *_az_base(args),
            "--name",
            spec.name,
            "--type",
            "uri_folder",
            "--path",
            spec.path,
            *_tag_args(tags),
        ]
        if args.dry_run:
            print(" ".join(cmd))
            continue
        version = _register(cmd)
        print(f"registered {spec.name}:{version}  ({spec.stage})")
        if spec.stage == "curated":
            curated_version = version
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
