"""Tests that the component entrypoints parse args into valid contract params."""

import pytest

from taxonomy_classifier_mlops.pipelines.entrypoints import (
    dataset,
    evaluation,
    inference,
    train,
)


@pytest.mark.unit
def test_dataset_entrypoint_builds_params() -> None:
    args = dataset.build_parser().parse_args(
        [
            "--raw",
            "raw",
            "--reference-db",
            "ref",
            "--marker",
            "co1",
            "--refdb-source",
            "BOLD",
            "--refdb-snapshot",
            "BOLD@2025-06",
            "--curated",
            "out/curated",
            "--splits",
            "out/splits",
        ]
    )
    params = dataset.build_params(args)
    assert params.marker == "co1"
    assert params.train_fraction == 0.8


@pytest.mark.unit
def test_dataset_entrypoint_query_mode_builds_params() -> None:
    args = dataset.build_parser().parse_args(
        ["--mode", "query", "--raw", "q.tsv", "--output", "out", "--min-length", "10"]
    )
    assert args.mode == "query"
    assert dataset.build_query_params(args).min_length == 10


@pytest.mark.unit
def test_dataset_entrypoint_ground_truth_mode_builds_params() -> None:
    args = dataset.build_parser().parse_args(
        [
            "--mode",
            "ground_truth",
            "--raw",
            "gt.tsv",
            "--output",
            "out",
            "--reference-dataset",
            "ref.tsv",
            "--match-by",
            "sequence_hash",
        ]
    )
    params = dataset.build_ground_truth_params(args)
    assert params.reference_dataset == "ref.tsv"
    assert params.match_by == "sequence_hash"
    assert params.coverage_threshold == 1.0


@pytest.mark.unit
def test_dataset_entrypoint_query_mode_requires_output() -> None:
    with pytest.raises(SystemExit):
        dataset.main(["--mode", "query", "--raw", "q.tsv"])


def test_dataset_entrypoint_query_mode_runs(tmp_path) -> None:
    query = tmp_path / "q.tsv"
    query.write_text("id\tsequence\nq1\tACGTACGT\n", encoding="utf-8")
    out = tmp_path / "query_out"
    dataset.main(["--mode", "query", "--raw", str(query), "--output", str(out)])
    assert (out / "query_sequences.tsv").exists()


def test_dataset_entrypoint_ground_truth_mode_runs(tmp_path) -> None:
    ref = tmp_path / "ref.tsv"
    ref.write_text("id\tsequence\ng1\tACGT\n", encoding="utf-8")
    gt = tmp_path / "gt.tsv"
    gt.write_text("id\tgenus\tspecies\ng1\tAspergillus\tA niger\n", encoding="utf-8")
    out = tmp_path / "gt_out"
    dataset.main(
        [
            "--mode",
            "ground_truth",
            "--raw",
            str(gt),
            "--output",
            str(out),
            "--reference-dataset",
            str(ref),
        ]
    )
    assert (out / "ground_truth_labels.tsv").exists()
    assert (out / "validation_report.json").exists()


def test_dataset_entrypoint_query_mode_creates_declared_outputs(tmp_path) -> None:
    # Azure ML declares every component output for all modes, so a query run must still emit
    # the (empty) reference outputs or the job fails on output upload.
    query = tmp_path / "q.tsv"
    query.write_text("id\tsequence\nq1\tACGT\n", encoding="utf-8")
    out = tmp_path / "out"
    curated = tmp_path / "curated"
    curated_table = tmp_path / "curated.tsv"
    dataset.main(
        [
            "--mode",
            "query",
            "--raw",
            str(query),
            "--output",
            str(out),
            "--curated",
            str(curated),
            "--curated-table-out",
            str(curated_table),
        ]
    )
    assert (out / "query_sequences.tsv").exists()
    assert curated.is_dir()  # empty placeholder folder for the unproduced reference output
    assert curated_table.exists()  # touched placeholder for the unproduced mirror file


@pytest.mark.unit
def test_train_entrypoint_defaults_match_omni() -> None:
    args = train.build_parser().parse_args(
        ["--data", "d", "--train-ids", "t", "--val-ids", "v", "--output-dir", "o"]
    )
    params = train.build_params(args)
    assert params.model_name == "zehui127/Omni-DNA-20M"
    assert params.taxonomic_levels == ("phylum", "class", "order", "family", "genus")
    assert params.mixed_precision == "fp16"


@pytest.mark.unit
def test_train_entrypoint_trims_taxonomic_levels_whitespace() -> None:
    args = train.build_parser().parse_args(
        [
            "--data",
            "d",
            "--train-ids",
            "t",
            "--val-ids",
            "v",
            "--output-dir",
            "o",
            "--taxonomic-levels",
            "phylum, class, order ,family,genus",
        ]
    )
    params = train.build_params(args)
    assert params.taxonomic_levels == ("phylum", "class", "order", "family", "genus")


@pytest.mark.unit
def test_train_entrypoint_parses_allow_unpinned_remote_code() -> None:
    args = train.build_parser().parse_args(
        [
            "--data",
            "d",
            "--train-ids",
            "t",
            "--val-ids",
            "v",
            "--output-dir",
            "o",
            "--allow-unpinned-remote-code",
            "true",
        ]
    )
    params = train.build_params(args)
    assert params.allow_unpinned_remote_code is True


@pytest.mark.unit
def test_inference_entrypoint_maps_model_ref() -> None:
    args = inference.build_parser().parse_args(
        ["--model", "azureml:m:1", "--data", "d", "--predictions", "p"]
    )
    params = inference.build_params(args)
    assert params.model_ref == "azureml:m:1"
    assert params.output_format == "jsonl"


@pytest.mark.unit
def test_evaluation_entrypoint_splits_lists() -> None:
    args = evaluation.build_parser().parse_args(
        ["--predictions", "p", "--expected-labels", "t", "--report", "r"]
    )
    params = evaluation.build_params(args)
    assert params.taxonomic_levels == ("species", "genus", "family")
    assert params.acceptance_thresholds is None
