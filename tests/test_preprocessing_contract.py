"""Parity and determinism tests for the shared preprocessing transform."""

import pytest

from taxonomy_classifier_mlops.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    SequenceRecord,
    transform_batch,
    transform_record,
)
from taxonomy_classifier_mlops.preprocessing.primer import reverse_complement

CONFIG = PreprocessingConfig(marker="co1", crop_start=0, crop_end=8, max_ambiguous_fraction=0.25)
RECORD = SequenceRecord(id="seq1", sequence="acgtacgtNN")


def test_transform_is_deterministic() -> None:
    assert transform_record(RECORD, CONFIG) == transform_record(RECORD, CONFIG)


def test_train_and_inference_paths_match() -> None:
    # Training path processes a batch; inference path processes one record.
    # Both must apply the identical shared transform.
    train_output = transform_batch([RECORD], CONFIG)[0]
    inference_output = transform_record(RECORD, CONFIG)
    assert train_output == inference_output


def test_crop_and_uppercase_applied() -> None:
    result = transform_record(RECORD, CONFIG)
    assert result.sequence == "ACGTACGT"
    assert result.length == 8
    assert result.tokens is None


def test_config_hash_is_stable() -> None:
    other = PreprocessingConfig(marker="co1", crop_start=0, crop_end=8, max_ambiguous_fraction=0.25)
    assert CONFIG.config_hash() == other.config_hash()


def test_taxonomy_cleaning_changes_config_hash() -> None:
    strict = PreprocessingConfig(marker="co1", taxonomy_cleaning="default_v1")
    legacy = PreprocessingConfig(marker="co1", taxonomy_cleaning="unite_legacy_v1")
    assert strict.taxonomy_cleaning == "default_v1"
    assert strict.config_hash() != legacy.config_hash()


def test_primer_crop_extracts_amplicon() -> None:
    forward = "GGTCAACAAATCATAAAGATATTGG"
    reverse = "TAAACTTCAGGGTGACCAAAAAATCA"
    target = "ACGTACGTACGTACGT"
    read = forward + target + reverse_complement(reverse)
    config = PreprocessingConfig(
        marker="co1",
        crop_mode="primer",
        forward_primer=forward,
        reverse_primer=reverse,
        max_ambiguous_fraction=1.0,
    )
    result = transform_record(SequenceRecord(id="a", sequence=read), config)
    assert result.sequence == target


def test_primer_crop_drops_record_without_primer() -> None:
    config = PreprocessingConfig(marker="co1", crop_mode="primer", forward_primer="ACGTACGT")
    with pytest.raises(PreprocessingError, match="forward primer not found"):
        transform_record(SequenceRecord(id="a", sequence="TTTTTTTTTTTT"), config)


def test_config_rejects_non_iupac_primer() -> None:
    with pytest.raises(ValueError, match="non-IUPAC"):
        PreprocessingConfig(marker="co1", forward_primer="ACGZ")


def test_crop_mode_changes_config_hash() -> None:
    fixed = PreprocessingConfig(marker="co1")
    primer = PreprocessingConfig(marker="co1", crop_mode="primer", forward_primer="ACGT")
    assert fixed.config_hash() != primer.config_hash()
