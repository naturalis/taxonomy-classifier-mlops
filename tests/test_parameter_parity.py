"""Parameter parity across the three declaration layers.

Every component parameter is declared three times: in the Pydantic contract
(:mod:`taxonomy_classifier_mlops.pipelines.contracts`), in the entrypoint argparse,
and in the component YAML. Without a guard these copies drift silently. This test
asserts the three layers agree on which parameters exist and on their defaults, for
the components whose entrypoints expose an inspectable ``build_parser``.

``ports`` are the typed I/O bindings (uri_file / uri_folder), not tunable parameters,
so they are excluded. ``contract_only`` names are declared in the Pydantic model but
not yet wired into the entrypoint/YAML; they are listed explicitly so a newly added
contract field that is left unwired fails this test.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel

from taxonomy_classifier_mlops.pipelines import contracts
from taxonomy_classifier_mlops.pipelines.entrypoints import dataset as dataset_ep
from taxonomy_classifier_mlops.pipelines.entrypoints import train as train_ep

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _ComponentLayers:
    def __init__(
        self,
        yaml_path: str,
        parser: argparse.ArgumentParser,
        model: type[BaseModel],
        ports: set[str],
        contract_only: set[str],
        extra_models: tuple[type[BaseModel], ...] = (),
        extra_names: set[str] | None = None,
    ) -> None:
        self.yaml_inputs: dict[str, dict[str, Any]] = yaml.safe_load(
            (_REPO_ROOT / yaml_path).read_text(encoding="utf-8")
        )["inputs"]
        # argparse exposes no public API to enumerate declared arguments, so we read the action
        # list to discover parameter names; defaults come from the public ``get_default``
        # accessor (which honours ``set_defaults`` overrides) rather than each action's private
        # ``default`` attribute.
        self.argparse_defaults = {
            action.dest: parser.get_default(action.dest)
            for action in parser._actions
            if action.dest not in ("help", argparse.SUPPRESS)
        }
        self.model = model
        self.ports = ports
        self.contract_only = contract_only
        # A single component may implement several param models (the dataset component dispatches
        # to reference/query/ground-truth modes) plus a bare ``mode`` selector that lives in no
        # model; these widen the set of names a layer may legitimately declare.
        self.extra_models = extra_models
        self.extra_names = extra_names or set()

    @property
    def param_fields(self) -> dict[str, Any]:
        """Contract fields that should appear in all three layers."""
        return {
            name: field
            for name, field in self.model.model_fields.items()
            if name not in self.ports and name not in self.contract_only
        }


_COMPONENTS: dict[str, _ComponentLayers] = {
    "dataset": _ComponentLayers(
        yaml_path="components/dataset/component.yml",
        parser=dataset_ep.build_parser(),
        model=contracts.DatasetParams,
        ports={
            "raw",
            "reference_db",
            "curated",
            "splits",
            "output",
            "curated_table_out",
            "train_ids_out",
            "val_ids_out",
            "preprocessing_config_out",
        },
        contract_only=set(),
        # The dataset component also carries the query and ground-truth mode contracts and the
        # ``mode`` selector; parity for their fields is enforced by their own smoke coverage.
        extra_models=(contracts.QueryDatasetParams, contracts.GroundTruthParams),
        extra_names={"mode"},
    ),
    "training": _ComponentLayers(
        yaml_path="components/training/component.yml",
        parser=train_ep.build_parser(),
        model=contracts.TrainingParams,
        # checkpoint_interval_steps is declared in the contract but not yet exposed by the
        # entrypoint or component YAML (step-level checkpointing is unimplemented).
        ports={
            "data",
            "train_ids",
            "val_ids",
            "preprocessing_config",
            "output_dir",
            "model_output",
        },
        contract_only={"checkpoint_interval_steps"},
    ),
}


def _normalize(value: Any) -> Any:
    """Collapse representation differences (tuple params serialize as CSV strings)."""
    if isinstance(value, tuple):
        return ",".join(str(v) for v in value)
    return value


def _yaml_default(entry: dict[str, Any]) -> Any:
    # Optional inputs omit ``default`` and map to the contract's None default.
    return entry.get("default")


@pytest.mark.parametrize("component", sorted(_COMPONENTS))
def test_every_contract_param_is_declared_in_all_layers(component: str) -> None:
    layers = _COMPONENTS[component]
    for name in layers.param_fields:
        assert name in layers.yaml_inputs, f"{component}: {name} missing from component YAML"
        assert name in layers.argparse_defaults, f"{component}: {name} missing from argparse"


@pytest.mark.parametrize("component", sorted(_COMPONENTS))
def test_optional_param_defaults_agree_across_layers(component: str) -> None:
    layers = _COMPONENTS[component]
    for name, field in layers.param_fields.items():
        if field.is_required():
            continue  # required fields carry no default to compare
        contract_default = _normalize(field.get_default())
        yaml_default = _normalize(_yaml_default(layers.yaml_inputs[name]))
        argparse_default = _normalize(layers.argparse_defaults[name])
        assert contract_default == yaml_default == argparse_default, (
            f"{component}: default drift for {name!r} -- "
            f"contract={contract_default!r}, yaml={yaml_default!r}, argparse={argparse_default!r}"
        )


@pytest.mark.parametrize("component", sorted(_COMPONENTS))
def test_no_layer_declares_params_beyond_the_contract(component: str) -> None:
    layers = _COMPONENTS[component]
    contract_names = set(layers.model.model_fields)
    for extra in layers.extra_models:
        contract_names |= set(extra.model_fields)
    contract_names |= layers.extra_names
    yaml_params = set(layers.yaml_inputs) - layers.ports
    argparse_params = set(layers.argparse_defaults) - layers.ports
    assert yaml_params <= contract_names, (
        f"{component}: YAML declares params absent from the contract: "
        f"{sorted(yaml_params - contract_names)}"
    )
    assert argparse_params <= contract_names, (
        f"{component}: argparse declares params absent from the contract: "
        f"{sorted(argparse_params - contract_names)}"
    )


@pytest.mark.parametrize("component", sorted(_COMPONENTS))
def test_contract_only_fields_are_intentionally_unwired(component: str) -> None:
    layers = _COMPONENTS[component]
    for name in layers.contract_only:
        assert name in layers.model.model_fields, f"{component}: {name} not a contract field"
        assert (
            name not in layers.yaml_inputs
        ), f"{component}: {name} is now in YAML; update the list"
        assert (
            name not in layers.argparse_defaults
        ), f"{component}: {name} is now in argparse; update the contract_only list"
