"""Tests for the register_run_assets script (pure tag/spec builders)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# Import register_run_assets without mutating sys.path. The module is registered in
# sys.modules so dataclass annotation resolution (under `from __future__ import annotations`)
# can find the module's namespace.
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "register_run_assets.py"
_spec = importlib.util.spec_from_file_location("register_run_assets", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules["register_run_assets"] = _module
_spec.loader.exec_module(_module)

AssetSpec = _module.AssetSpec
asset_specs_from_job = _module.asset_specs_from_job
build_tags = _module.build_tags
dataset_variant = _module.dataset_variant

_JOB = {
    "jobs": {
        "dataset": {
            "inputs": {
                "marker": "CO1",
                "refdb_source": "BOLD",
                "refdb_snapshot": "2026-03-27",
                "filter_marker": True,
                "split_seed": 42,
            },
            "outputs": {
                "curated": {"path": "azureml://datastores/ws/paths/h3/co1/dataset/curated"},
                "splits": {"path": "azureml://datastores/ws/paths/h3/co1/dataset/splits"},
            },
        },
        "inference": {
            "outputs": {
                "predictions": {
                    "path": "azureml://datastores/ws/paths/h3/co1/inference/predictions"
                }
            }
        },
    }
}


@pytest.mark.unit
def test_dataset_variant_from_flags() -> None:
    assert dataset_variant({"filter_marker": True}) == "filtered"
    assert dataset_variant({"filter_marker": False}) == "full"
    assert dataset_variant({"filter_marker": True, "crop_mode": "primer"}) == "cropped-filtered"
    assert dataset_variant({"filter_marker": False, "crop_start": 0, "crop_end": 250}) == "cropped"


@pytest.mark.unit
def test_asset_specs_cover_curated_split_predictions() -> None:
    specs = asset_specs_from_job(_JOB, name_prefix="h3-co1")
    by_name = {s.name: s for s in specs}
    assert set(by_name) == {"h3-co1-curated", "h3-co1-split", "h3-co1-predictions"}
    assert by_name["h3-co1-curated"].stage == "curated"
    assert by_name["h3-co1-split"].stage == "split"
    assert by_name["h3-co1-split"].links_to_curated is True
    assert by_name["h3-co1-split"].extra["split_seed"] == "42"
    assert by_name["h3-co1-predictions"].links_to_curated is True
    assert by_name["h3-co1-curated"].variant == "filtered"


@pytest.mark.unit
def test_build_tags_matches_adr002_shape() -> None:
    spec = AssetSpec(
        name="h3-co1-split",
        path="azureml://...",
        stage="split",
        variant="filtered",
        links_to_curated=True,
        extra={"split_seed": "42"},
    )
    tags = build_tags(
        spec,
        marker="CO1",
        refdb_source="BOLD",
        refdb_snapshot="2026-03-27",
        sem_version="1.0",
        aml_run_id="calm_pumpkin_zp972wlmfq",
        git_commit="1a1eedb",
        created_at="2026-07-29T09:00:00+00:00",
        upstream_dataset="h3-co1-curated:2",
    )
    # Mirrors the existing h3-co1-split:1 tag shape (plus ADR 002 git/created_at).
    assert tags["marker"] == "co1"  # lowercased
    assert tags["refdb_source"] == "BOLD"
    assert tags["refdb_snapshot"] == "2026-03-27"
    assert tags["sem"] == "1.0"
    assert tags["stage"] == "split"
    assert tags["split_seed"] == "42"
    assert tags["aml_run_id"] == "calm_pumpkin_zp972wlmfq"
    assert tags["upstream_dataset"] == "h3-co1-curated:2"
    assert tags["pipeline_git_commit"] == "1a1eedb"


@pytest.mark.unit
def test_build_tags_omits_upstream_when_absent() -> None:
    spec = AssetSpec(name="h3-co1-curated", path="azureml://...", stage="curated")
    tags = build_tags(
        spec,
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="2026-03-27",
        sem_version="1.0",
        aml_run_id="run123",
        git_commit="abc",
        created_at="2026-07-29T09:00:00+00:00",
        upstream_dataset=None,
    )
    assert "upstream_dataset" not in tags
