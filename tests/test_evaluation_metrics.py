"""Unit tests for H3 classification metrics."""

import pytest

from taxonomy_classifier_mlops.evaluation.metrics.biological_consistency import (
    BiologicalConsistencyMetric,
)
from taxonomy_classifier_mlops.evaluation.metrics.confidence_binning import ConfidenceBinningMetric
from taxonomy_classifier_mlops.evaluation.metrics.f1 import F1Metric
from taxonomy_classifier_mlops.evaluation.metrics.hierarchical_f1 import HierarchicalF1Metric
from taxonomy_classifier_mlops.evaluation.metrics.over_classification import (
    OverClassificationMetric,
)

# -- Fixtures ------------------------------------------------------------------


@pytest.fixture
def perfect_sample():
    labels = {
        "kingdom": "Fungi",
        "phylum": "Ascomycota",
        "class": "Eurotiomycetes",
        "order": "Eurotiales",
        "family": "Aspergillaceae",
        "genus": "Aspergillus",
        "species": "Aspergillus niger",
    }
    mask = {level: True for level in labels}
    return labels, labels, mask


@pytest.fixture
def wrong_species_sample():
    true_labels = {
        "kingdom": "Fungi",
        "phylum": "Ascomycota",
        "class": "Eurotiomycetes",
        "order": "Eurotiales",
        "family": "Aspergillaceae",
        "genus": "Aspergillus",
        "species": "Aspergillus niger",
    }
    pred_labels = {
        "kingdom": "Fungi",
        "phylum": "Ascomycota",
        "class": "Eurotiomycetes",
        "order": "Eurotiales",
        "family": "Aspergillaceae",
        "genus": "Aspergillus",
        "species": "Aspergillus fumigatus",
    }
    mask = {level: True for level in true_labels}
    return pred_labels, true_labels, mask


@pytest.fixture
def unknown_species_sample():
    true_labels = {
        "kingdom": "Fungi",
        "phylum": "Ascomycota",
        "class": "Eurotiomycetes",
        "order": "Eurotiales",
        "family": "Aspergillaceae",
        "genus": "Aspergillus",
        "species": "unknown",
    }
    pred_labels = {
        "kingdom": "Fungi",
        "phylum": "Ascomycota",
        "class": "Eurotiomycetes",
        "order": "Eurotiales",
        "family": "Aspergillaceae",
        "genus": "Aspergillus",
        "species": "Aspergillus niger",
    }
    mask = {level: True for level in true_labels}
    mask["species"] = False
    return pred_labels, true_labels, mask


# -- F1 Tests ------------------------------------------------------------------


class TestF1:
    def test_update_includes_known_ranks(self, perfect_sample):
        pred, true, mask = perfect_sample
        m = F1Metric()
        m.update(pred, true, {}, mask)
        assert m._counts["species"].get(("Aspergillus niger", "Aspergillus niger"), 0) == 1

    def test_result_perfect(self, perfect_sample):
        pred, true, mask = perfect_sample
        m = F1Metric()
        m.update(pred, true, {}, mask)
        result = m.result()
        assert result["mean_macro_f1"] == 1.0
        assert result["mean_micro_f1"] == 1.0
        assert result["species_macro_f1"] == 1.0
        assert result["species_micro_f1"] == 1.0

    def test_resolution_aware_masking(self, unknown_species_sample):
        pred, true, mask = unknown_species_sample
        m = F1Metric()
        m.update(pred, true, {}, mask)
        assert len(m._counts["species"]) == 0
        assert len(m._counts["genus"]) > 0

    def test_wrong_species_only(self, wrong_species_sample):
        pred, true, mask = wrong_species_sample
        m = F1Metric()
        m.update(pred, true, {}, mask)
        result = m.result()
        assert result["species_micro_f1"] == 0.0
        assert result["species_macro_f1"] == 0.0
        assert result["genus_micro_f1"] == 1.0
        assert result["kingdom_micro_f1"] == 1.0


# -- Hierarchical F1 Tests -----------------------------------------------------


class TestHierarchicalF1:
    def test_perfect_predictions(self, perfect_sample):
        pred, true, mask = perfect_sample
        m = HierarchicalF1Metric()
        m.update(pred, true, {}, mask)
        result = m.result()
        assert result["mean_species_hf1"] == 1.0
        assert result["mean_kingdom_hf1"] == 1.0

    def test_wrong_species_partial_credit(self, wrong_species_sample):
        pred, true, mask = wrong_species_sample
        m = HierarchicalF1Metric()
        m.update(pred, true, {}, mask)
        result = m.result()
        assert result["mean_species_hf1"] < 1.0
        assert result["mean_species_hf1"] > 0.5
        assert result["mean_genus_hf1"] == 1.0

    def test_result(self, perfect_sample, wrong_species_sample):
        m = HierarchicalF1Metric()
        m.update(perfect_sample[0], perfect_sample[1], {}, perfect_sample[2])
        m.update(wrong_species_sample[0], wrong_species_sample[1], {}, wrong_species_sample[2])
        result = m.result()
        assert result["total_samples"] == 2
        assert 0.0 < result["mean_hf1"] <= 1.0
        assert result["mean_genus_hf1"] == 1.0

    def test_resolution_aware_masking(self, unknown_species_sample):
        pred, true, mask = unknown_species_sample
        m = HierarchicalF1Metric()
        m.update(pred, true, {}, mask)
        result = m.result()
        assert result["species_n_samples"] == 0


# -- Biological Consistency Tests -----------------------------------------------


class TestBiologicalConsistency:
    def test_consistent_prediction(self):
        pred = {
            "kingdom": "Fungi",
            "phylum": "Ascomycota",
            "class": "Eurotiomycetes",
            "order": "Eurotiales",
            "family": "Aspergillaceae",
            "genus": "Aspergillus",
            "species": "Aspergillus niger",
        }
        taxonomy_lookup = {
            "Aspergillus niger": {"genus": "Aspergillus"},
            "Aspergillus": {"family": "Aspergillaceae"},
            "Aspergillaceae": {"order": "Eurotiales"},
            "Eurotiales": {"class": "Eurotiomycetes"},
            "Eurotiomycetes": {"phylum": "Ascomycota"},
            "Ascomycota": {"kingdom": "Fungi"},
        }
        m = BiologicalConsistencyMetric(taxonomy_lookup)
        m.update(pred, {}, {}, {})
        result = m.result()
        assert result["consistency_rate"] == 1.0
        assert result["consistent_count"] == 1
        assert result["inconsistent_count"] == 0

    def test_inconsistent_prediction(self):
        pred = {
            "kingdom": "Fungi",
            "phylum": "Ascomycota",
            "class": "Eurotiomycetes",
            "order": "Eurotiales",
            "family": "Aspergillaceae",
            "genus": "Aspergillus",
            "species": "Homo sapiens",  # Wrong branch!
        }
        taxonomy_lookup = {
            "Homo sapiens": {"genus": "Homo"},
            "Aspergillus": {"family": "Aspergillaceae"},
        }
        m = BiologicalConsistencyMetric(taxonomy_lookup)
        m.update(pred, {}, {}, {})
        result = m.result()
        assert result["consistency_rate"] == 0.0
        assert result["violations_at_species"] == 1

    def test_aggregate_mixed(self):
        pred1 = {"species": "A", "genus": "B"}
        pred2 = {"species": "A", "genus": "B"}
        pred3 = {"species": "Homo sapiens", "genus": "Aspergillus"}
        taxonomy_lookup = {"A": {"genus": "B"}, "Homo sapiens": {"genus": "Homo"}}

        m = BiologicalConsistencyMetric(taxonomy_lookup)
        m.update(pred1, {}, {}, {})
        m.update(pred2, {}, {}, {})
        m.update(pred3, {}, {}, {})

        result = m.result()
        assert round(result["consistency_rate"], 4) == round(2 / 3, 4)
        assert result["consistent_count"] == 2
        assert result["inconsistent_count"] == 1


# -- Confidence Binning Tests ---------------------------------------------------


class TestConfidenceBinning:
    def test_compute_known_sample(self):
        m = ConfidenceBinningMetric()
        m.update(
            pred={},
            truth={"species": "Aspergillus niger", "genus": "Aspergillus"},
            conf={"species": 0.95, "genus": 0.99},
            known={"species": True, "genus": True},
        )
        result = m.result()
        assert result["species_bin_0.9-1.0_unknown_rate"] == 0.0

    def test_compute_unknown_sample(self):
        m = ConfidenceBinningMetric()
        m.update(
            pred={},
            truth={"species": "unknown", "genus": "Aspergillus"},
            conf={"species": 0.3, "genus": 0.85},
            known={"species": False, "genus": True},
        )
        result = m.result()
        assert result["species_bin_0.3-0.4_unknown_rate"] == 1.0

    def test_aggregate_bins_unknown_at_low_confidence(self):
        m = ConfidenceBinningMetric()
        m.update({}, {"species": "unknown"}, {"species": 0.05}, {"species": False})
        m.update({}, {"species": "unknown"}, {"species": 0.15}, {"species": False})
        m.update({}, {"species": "Aspergillus niger"}, {"species": 0.92}, {"species": True})

        result = m.result()
        assert result["species_n_samples"] == 3
        assert result["species_n_unknown"] == 2
        assert result["species_bin_0.0-0.1_unknown_rate"] == 1.0
        assert result["species_bin_0.1-0.2_unknown_rate"] == 1.0
        assert result["species_bin_0.9-1.0_unknown_rate"] == 0.0

    def test_aggregate_high_confidence_unknown(self):
        m = ConfidenceBinningMetric()
        m.update({}, {"genus": "unknown"}, {"genus": 0.95}, {"genus": False})
        result = m.result()
        assert result["genus_bin_0.9-1.0_unknown_rate"] == 1.0
        assert result["genus_n_unknown"] == 1


# -- Metric registry / factory --------------------------------------------------


class TestMetricsFactory:
    def test_registry_matches_supported_metrics(self):
        # The registry (evaluation) and SUPPORTED_EVALUATION_METRICS (contract) are separate
        # declarations; this guard keeps them from drifting when a metric is added or renamed.
        from taxonomy_classifier_mlops.evaluation.metrics.registry import registered_metric_names
        from taxonomy_classifier_mlops.pipelines.contracts import SUPPORTED_EVALUATION_METRICS

        assert registered_metric_names() == set(SUPPORTED_EVALUATION_METRICS)

    def test_factory_builds_every_supported_metric(self):
        from taxonomy_classifier_mlops.evaluation.metricsfactory import MetricsFactory
        from taxonomy_classifier_mlops.pipelines.contracts import SUPPORTED_EVALUATION_METRICS

        factory = MetricsFactory(taxonomic_levels=["genus", "species"], taxonomy_tree={})
        metrics = factory.create_metrics(list(SUPPORTED_EVALUATION_METRICS))
        assert len(metrics) == len(SUPPORTED_EVALUATION_METRICS)

    def test_factory_rejects_unknown_metric(self):
        from taxonomy_classifier_mlops.evaluation.metricsfactory import MetricsFactory

        factory = MetricsFactory(taxonomic_levels=["genus"], taxonomy_tree={})
        with pytest.raises(ValueError, match="Unsupported metric: nope"):
            factory.create_metric("nope")


# -- Metric.comparable() projections --------------------------------------------


class TestComparable:
    def test_f1_headline_and_per_rank(self):
        m = F1Metric()
        m.update({"genus": "Aedes"}, {"genus": "Aedes"}, {}, {"genus": True})
        comp = m.comparable(m.result())
        assert "headline" in comp
        assert "genus" in comp  # per-rank series present
        assert comp["genus"] == pytest.approx(1.0)

    def test_hierarchical_f1_has_headline(self):
        m = HierarchicalF1Metric()
        m.update({"genus": "Aedes"}, {"genus": "Aedes"}, {}, {"genus": True})
        assert "headline" in m.comparable(m.result())

    def test_biological_consistency_headline_only(self):
        m = BiologicalConsistencyMetric(taxonomy_tree={})
        assert set(m.comparable(m.result())) == {"headline"}

    def test_over_classification_headline_is_mean_of_rates(self):
        m = OverClassificationMetric(["genus", "species"])
        comp = m.comparable(m.result())
        assert "headline" in comp
        assert "genus" in comp and "species" in comp

    def test_confidence_binning_opts_out(self):
        m = ConfidenceBinningMetric()
        assert m.comparable(m.result()) == {}
