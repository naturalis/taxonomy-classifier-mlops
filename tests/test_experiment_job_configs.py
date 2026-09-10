"""Validate experiment job configs against their referenced components.

Guards against the silent-drop failure where a pipeline stage passes an input the
component does not declare (e.g. the old ``include_kingdoms``), so the setting is
ignored at runtime instead of raising.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_JOBS_DIR = Path(__file__).resolve().parents[1] / "jobs" / "experiments" / "naturalis-primer"
_PIPELINES = sorted(str(p) for p in _JOBS_DIR.glob("*.yml"))


def _component_inputs(job_file: Path, component_ref: str) -> set[str]:
    component_path = (job_file.parent / component_ref).resolve()
    component = yaml.safe_load(component_path.read_text())
    return set((component.get("inputs") or {}).keys())


def test_pipeline_configs_exist() -> None:
    assert _PIPELINES, "no experiment pipeline configs found to validate"


@pytest.mark.parametrize("job_path", _PIPELINES)
def test_stage_inputs_are_declared_component_inputs(job_path: str) -> None:
    job_file = Path(job_path)
    spec = yaml.safe_load(job_file.read_text())
    assert spec.get("type") == "pipeline", f"{job_file.name} is not a pipeline job"

    for stage, job in spec["jobs"].items():
        component_ref = job.get("component", "")
        assert component_ref.startswith(".."), (
            f"{job_file.name}:{stage}: component must be a repo-relative path, got {component_ref!r}"
        )
        valid = _component_inputs(job_file, component_ref)
        for key in (job.get("inputs") or {}):
            assert key in valid, (
                f"{job_file.name}:{stage}: input {key!r} is not a declared input of "
                f"{component_ref}; valid inputs: {sorted(valid)}"
            )
