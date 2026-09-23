"""Naturalis MLOps blueprint for taxonomy-classification experimentation on Azure ML.

The package implements the four pipeline stages behind typed Pydantic contracts:

* ``preprocessing`` — sequence transforms: marker filtering, primer cropping, hashing, and
  taxonomy-label cleaning.
* ``datasets`` — tabular/FASTA readers, dedup/split/subsample, and the dataset processing
  modes (reference, query, ground-truth).
* ``training`` / ``inference`` — model training and prediction.
* ``evaluation`` — metrics and report generation.
* ``pipelines`` — typed contracts, lineage, and the stage entrypoints wired into the Azure ML
  components under ``components/``.

The reusable framework and the taxonomy domain currently share this flat layout; separating
them into ``core`` and ``domain`` packages is the target refactor tracked in
docs/adr/adr_003_framework_domain_split.md.
"""

__version__ = "0.1.0"
