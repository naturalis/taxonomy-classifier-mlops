"""Naturalis MLOps blueprint for taxonomy-classification experimentation on Azure ML.

The package is organised into two layers (see docs/adr/adr_003_framework_domain_split.md):

* ``core`` — domain-free MLOps framework: typed pipeline contracts, lineage, tabular/FASTA
  I/O, hash-based dedup/split/subsample, the evaluation-metric framework, and tracking.
* ``domain`` — taxonomy specifics that plug into ``core``: sequence preprocessing (marker
  filtering, primer cropping), taxonomy-label cleaning, and hierarchical metrics.

The four pipeline stages (dataset, training, inference, evaluation) are wired as Azure ML
components in ``components/`` and driven by the typed contracts in ``core.pipelines``.
"""

__version__ = "0.1.0"
