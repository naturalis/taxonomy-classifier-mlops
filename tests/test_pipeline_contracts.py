"""Tests for the canonical pipeline component contracts (US-1.1.1)."""

import pytest
from pydantic import BaseModel

from taxonomy_classifier_mlops.pipelines import (
    CONTRACTS,
    DataProcessingMode,
    DatasetParams,
    GroundTruthParams,
    InferenceParams,
    QueryDatasetParams,
    TaxonomyRecord,
    TrainingParams,
    contracts,
    get_contract,
)


def test_four_pipeline_contracts_exist() -> None:
    pipelines = {c.pipeline for c in CONTRACTS}
    assert pipelines == {"dataset", "training", "inference", "evaluation"}


def test_get_contract_by_name() -> None:
    training = get_contract("h3-training")
    assert training.pipeline == "training"
    input_names = {p.name for p in training.inputs}
    assert {"data", "train_ids", "val_ids"} <= input_names
    assert training.outputs[0].name == "model_output"


def test_get_contract_unknown_raises() -> None:
    with pytest.raises(KeyError):
        get_contract("does-not-exist")


def test_training_defaults_match_omni_starting_point() -> None:
    params = TrainingParams()
    assert params.model_name == "zehui127/Omni-DNA-20M"
    assert params.allow_unpinned_remote_code is False
    assert params.max_seq_length == 512
    assert params.mixed_precision == "fp16"


def test_invalid_mixed_precision_rejected() -> None:
    with pytest.raises(ValueError):
        TrainingParams(mixed_precision="int4")  # type: ignore[arg-type]


def test_training_default_taxonomic_levels_are_the_e0_ranks() -> None:
    assert TrainingParams().taxonomic_levels == ("phylum", "class", "order", "family", "genus")


def test_training_taxonomic_levels_configurable() -> None:
    # Any coarse-to-fine subset of the supported ranks is accepted, including species.
    assert TrainingParams(taxonomic_levels=("family", "genus")).taxonomic_levels == (
        "family",
        "genus",
    )
    full = TrainingParams(
        taxonomic_levels=("phylum", "class", "order", "family", "genus", "species")
    )
    assert full.taxonomic_levels[-1] == "species"


def test_training_taxonomic_levels_rejects_unknown_rank() -> None:
    with pytest.raises(ValueError, match="unsupported ranks"):
        TrainingParams(taxonomic_levels=("phylum", "subspecies"))


def test_training_taxonomic_levels_rejects_wrong_order() -> None:
    with pytest.raises(ValueError, match="coarse-to-fine"):
        TrainingParams(taxonomic_levels=("genus", "family"))


def test_training_taxonomic_levels_rejects_empty() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        TrainingParams(taxonomic_levels=())


def test_inference_requires_model_ref() -> None:
    with pytest.raises(ValueError):
        InferenceParams()  # type: ignore[call-arg]


def test_dataset_split_fractions_rejected_when_sum_exceeds_one() -> None:
    # An impossible split (train + val >= 1.0) leaves an empty test set and must
    # be rejected up front instead of silently truncating downstream.
    with pytest.raises(ValueError):
        DatasetParams(
            marker="co1",
            refdb_source="BOLD",
            refdb_snapshot="BOLD@2025-06",
            train_fraction=0.8,
            val_fraction=0.3,
        )


def test_taxonomy_record_jsonl_round_trip_is_lossless() -> None:
    # Each stage serialises one record per line; the evaluation consumer parses each
    # line back into the same object. This is the shared inference/evaluation contract.
    record = TaxonomyRecord(
        id="rec1",
        taxonomy={"family": "Culicidae", "genus": "Aedes"},
        confidence_per_level={"family": 0.98, "genus": 0.71},
        source="h3-omni:3",
    )

    line = record.model_dump_json()
    assert TaxonomyRecord.model_validate_json(line) == record


def test_taxonomy_record_confidence_and_source_optional() -> None:
    # Ground truth and some baselines carry no scores and may omit provenance.
    record = TaxonomyRecord(id="rec2", taxonomy={"genus": "Aedes"})
    assert record.confidence_per_level == {}
    assert record.source is None
    assert TaxonomyRecord.model_validate_json(record.model_dump_json()) == record


def test_taxonomy_record_requires_id_and_taxonomy() -> None:
    with pytest.raises(ValueError):
        TaxonomyRecord(taxonomy={"genus": "Aedes"})  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        TaxonomyRecord(id="rec3")  # type: ignore[call-arg]


def test_taxonomy_record_rejects_confidence_out_of_range() -> None:
    # A confidence outside [0, 1] is not a valid probability and must be rejected.
    with pytest.raises(ValueError):
        TaxonomyRecord(
            id="rec1",
            taxonomy={"genus": "Aedes"},
            confidence_per_level={"genus": 1.7},
        )


def test_taxonomy_record_rejects_confidence_rank_absent_from_taxonomy() -> None:
    # Every scored rank must exist in taxonomy so streams stay aligned on join.
    with pytest.raises(ValueError):
        TaxonomyRecord(
            id="rec1",
            taxonomy={"genus": "Aedes"},
            confidence_per_level={"species": 0.9},
        )


def test_taxonomy_record_rejects_unknown_fields() -> None:
    # extra='forbid' makes unknown JSON keys fail fast instead of silently dropping,
    # so the cross-stage contract shape cannot drift.
    with pytest.raises(ValueError):
        TaxonomyRecord.model_validate_json(
            '{"id": "rec1", "taxonomy": {"genus": "Aedes"}, "unexpected": 1}'
        )


def test_every_contract_params_schema_names_a_real_model() -> None:
    # Guards against drift: params_schema is a string, so renaming a params model
    # without updating the contract must fail here rather than at pipeline run time.
    for contract in CONTRACTS:
        model = getattr(contracts, contract.params_schema, None)
        assert isinstance(model, type) and issubclass(model, BaseModel), (
            f"{contract.name}: params_schema {contract.params_schema!r} does not "
            "resolve to a BaseModel in contracts.py"
        )


def test_dataset_params_valid_baseline_constructs() -> None:
    params = DatasetParams(
        marker="co1",
        refdb_source="BOLD",
        refdb_snapshot="BOLD@2026-03-27",
        train_fraction=0.8,
        val_fraction=0.1,
        crop_mode="fixed",
        crop_start=0,
        crop_end=250,
    )
    assert params.train_fraction + params.val_fraction < 1.0
    assert params.crop_start < params.crop_end


def test_dataset_params_hash_is_stable_and_sensitive() -> None:
    base = dict(marker="co1", refdb_source="BOLD", refdb_snapshot="BOLD@2026-03-27")
    first = DatasetParams(**base)
    again = DatasetParams(**base)
    assert first.params_hash() == again.params_hash()  # deterministic
    # A different split parameter changes the hash (distinct auditable lineage).
    changed = DatasetParams(**base, subsample=True)
    assert changed.params_hash() != first.params_hash()


@pytest.mark.parametrize(
    ("train_fraction", "val_fraction"),
    [
        (0.8, 0.2),  # sum == 1.0 -> empty test split
        (0.8, 0.3),  # sum > 1.0 -> overlapping/negative test split
    ],
)
def test_dataset_params_reject_fraction_sum_ge_one(
    train_fraction: float, val_fraction: float
) -> None:
    with pytest.raises(ValueError, match="must be < 1.0"):
        DatasetParams(
            marker="co1",
            refdb_source="BOLD",
            refdb_snapshot="BOLD@2026-03-27",
            train_fraction=train_fraction,
            val_fraction=val_fraction,
        )


def test_dataset_params_reject_crop_start_ge_end() -> None:
    with pytest.raises(ValueError, match="crop_start must be < crop_end"):
        DatasetParams(
            marker="co1",
            refdb_source="BOLD",
            refdb_snapshot="BOLD@2026-03-27",
            crop_mode="fixed",
            crop_start=100,
            crop_end=50,
        )


def test_dataset_params_crop_bounds_unset_is_allowed() -> None:
    # Primer cropping (or fixed defaults) leaves crop_start/crop_end unset; no constraint.
    params = DatasetParams(marker="its", refdb_source="UNITE", refdb_snapshot="UNITE@2024")
    assert params.crop_start is None and params.crop_end is None


def test_dataset_params_reject_whitespace_only_include_values() -> None:
    # Runtime filtering strips/drops blank values, so an all-whitespace tuple would
    # collapse to an empty allow-set and silently drop every row. Reject it up front.
    with pytest.raises(ValueError, match="at least one non-whitespace value"):
        DatasetParams(
            marker="co1",
            refdb_source="BOLD",
            refdb_snapshot="BOLD@2025-06",
            include_rank="kingdom",
            include_rank_values=("   ",),
        )


def test_data_processing_mode_covers_the_three_modes() -> None:
    from typing import get_args

    assert set(get_args(DataProcessingMode)) == {"reference", "query", "ground_truth"}


def test_query_params_defaults_are_crop_only() -> None:
    params = QueryDatasetParams()
    assert params.preprocessing_config_ref is None
    assert params.crop_mode == "fixed"
    assert params.min_length == 1
    assert params.output_format == "tsv"


def test_query_params_reject_crop_start_ge_end() -> None:
    with pytest.raises(ValueError, match="crop_start must be < crop_end"):
        QueryDatasetParams(crop_mode="fixed", crop_start=200, crop_end=100)


def test_query_params_hash_is_stable_and_sensitive() -> None:
    first = QueryDatasetParams(preprocessing_config_ref="ref.json")
    same = QueryDatasetParams(preprocessing_config_ref="ref.json")
    assert first.params_hash() == same.params_hash()
    assert QueryDatasetParams(min_length=50).params_hash() != first.params_hash()


def test_ground_truth_params_requires_reference_dataset() -> None:
    with pytest.raises(ValueError):
        GroundTruthParams()  # type: ignore[call-arg]


def test_ground_truth_params_defaults() -> None:
    params = GroundTruthParams(reference_dataset="azureml://query_dataset")
    assert params.match_by == "id"
    assert params.coverage_threshold == 1.0
    assert params.rare_collapse_ref is None


def test_ground_truth_params_reject_invalid_match_by() -> None:
    with pytest.raises(ValueError):
        GroundTruthParams(reference_dataset="d", match_by="fuzzy")  # type: ignore[arg-type]


def test_ground_truth_params_reject_coverage_threshold_out_of_range() -> None:
    with pytest.raises(ValueError):
        GroundTruthParams(reference_dataset="d", coverage_threshold=1.5)


def test_ground_truth_params_hash_is_stable_and_sensitive() -> None:
    base = GroundTruthParams(reference_dataset="d")
    assert base.params_hash() == GroundTruthParams(reference_dataset="d").params_hash()
    assert GroundTruthParams(reference_dataset="d", match_by="sequence_hash").params_hash() != (
        base.params_hash()
    )
