"""Taxonomy label cleaning: normalize placeholder/uncertain labels to ``unknown``.

This is **ground-truth label preparation** (Decision D7): it runs in the dataset and
training stages to build the label encoders, and is deliberately **not** part of the
shared inference transform (Decision D4), which operates on sequences. Inference predicts
labels rather than cleaning them.

Databases label unresolved taxa with placeholders (``sp.``, ``incertae`` /
``incertae sedis``, ``unclassified``, ``uncultured``, ``unidentified``,
``environmental sample``, ``metagenome``, ``cf.``, ``aff.``) rather than
leaving the field empty. Those are not real classes and must be collapsed to a
single ``unknown`` sentinel; once a coarse rank is unknown, every finer rank is unknown
too (the cascade rule).

This mirrors the canonical implementation in
[experiments/common/taxonomy_cleaning.py](../../../../experiments/common/taxonomy_cleaning.py).
The first-party package cannot import from ``experiments/``, so the pattern and cascade
are duplicated here; keep the two in sync (or consolidate) when either changes. This copy
additionally treats ``environmental`` and string-null tokens (``nan``/``none``/``null``)
as unknown, which arise when reading TSVs produced by pandas. A drift guard
(``tests/test_taxonomy_cleaning.py``) fails if the shared placeholder behaviour of the two
implementations ever diverges.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

UNKNOWN = "unknown"

# Substrings (case-insensitive) that mark an unresolved / placeholder assignment.
# ``incertae`` (not just ``incertae sedis``), ``unclassified`` and ``metagenome`` are
# first-party additions beyond the experiments/common baseline (see the drift guard).
UNKNOWN_PATTERN = re.compile(
    r"(?i)(unidentified|unknown|unclassified|incertae|uncultured|environmental|"
    r"metagenome|no identification|\bsp\b|_sp\b|sp\.|aff\.|cf\.)"
)

# Literal string-null tokens (from empty cells serialized by pandas/csv).
_STRING_NULLS = {"", "nan", "none", "null", "na"}


def is_unknown(value: str) -> bool:
    """Return ``True`` if a taxonomy value is empty or an unresolved placeholder."""
    text = (value or "").strip()
    if text.lower() in _STRING_NULLS:
        return True
    return bool(UNKNOWN_PATTERN.search(text))


def cascade_unknowns(values: list[str]) -> list[str]:
    """Collapse unknown labels to ``unknown`` and cascade to all finer ranks.

    ``values`` must be ordered coarse-to-fine (for example phylum -> genus). Once any
    rank is unknown, every subsequent rank is set to ``unknown`` regardless of content.
    """
    cleaned: list[str] = []
    hit_unknown = False
    for value in values:
        if hit_unknown or is_unknown(value):
            hit_unknown = True
            cleaned.append(UNKNOWN)
        else:
            cleaned.append(value.strip())
    return cleaned


# --- Versioned cleaning strategies (registry) --------------------------------------
#
# A pipeline selects a named strategy via ``PreprocessingConfig.taxonomy_cleaning``. The
# name is part of the frozen config hash, so switching strategy yields a distinct dataset
# and model lineage (ADR 002 variant / ADR 003-004 hash). Resolve a name with
# :func:`get_cleaner`; register a new strategy with :func:`register`.

DEFAULT_CLEANING = "default_v1"


@dataclass(frozen=True)
class TaxonomyCleaner:
    """A named, versioned taxonomy-cleaning strategy.

    ``is_unknown`` decides whether a single label is an unresolved placeholder;
    ``cascade`` normalizes a coarse-to-fine rank vector, collapsing unknowns downward.
    """

    name: str
    is_unknown: Callable[[str], bool]
    cascade: Callable[[list[str]], list[str]]


_REGISTRY: dict[str, TaxonomyCleaner] = {}


def register(cleaner: TaxonomyCleaner) -> None:
    """Register a cleaning strategy under its name (raises on duplicate)."""
    if cleaner.name in _REGISTRY:
        raise ValueError(f"taxonomy cleaner {cleaner.name!r} is already registered")
    _REGISTRY[cleaner.name] = cleaner


def available_cleaners() -> list[str]:
    """Return the registered strategy names, sorted."""
    return sorted(_REGISTRY)


def get_cleaner(name: str) -> TaxonomyCleaner:
    """Resolve a registered cleaning strategy by name (raises with the valid options)."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown taxonomy cleaner {name!r}; available: {available_cleaners()}"
        ) from None


# default_v1: the strict first-party rules (regex + pandas string-nulls + environmental).
register(TaxonomyCleaner(DEFAULT_CLEANING, is_unknown, cascade_unknowns))


# unite_legacy_v1: reproduces the looser experiments/common semantics (no environmental,
# no string-null handling, exact-match "no identification"). Lets a pipeline opt into the
# historical experiment behaviour by name without importing the frozen experiments module.
_UNITE_LEGACY_PATTERN = re.compile(
    r"(?i)(unidentified|unknown|incertae[ _]sedis|uncultured|\bsp\b|_sp\b|sp\.|aff\.|cf\.)"
)


def _unite_legacy_is_unknown(value: str) -> bool:
    if not value or value == "no identification":
        return True
    return bool(_UNITE_LEGACY_PATTERN.search(value))


def _cascade_with(is_unknown_fn: Callable[[str], bool], values: list[str]) -> list[str]:
    cleaned: list[str] = []
    hit_unknown = False
    for value in values:
        if hit_unknown or is_unknown_fn(value):
            hit_unknown = True
            cleaned.append(UNKNOWN)
        else:
            cleaned.append(value.strip())
    return cleaned


register(
    TaxonomyCleaner(
        "unite_legacy_v1",
        _unite_legacy_is_unknown,
        lambda values: _cascade_with(_unite_legacy_is_unknown, values),
    )
)


# none: no normalization; only empty labels are unknown and nothing cascades. Use to train
# on raw labels verbatim (for example an ablation that keeps ``sp.``/placeholder classes).
def _none_is_unknown(value: str) -> bool:
    return not (value or "").strip()


register(
    TaxonomyCleaner(
        "none",
        _none_is_unknown,
        lambda values: [(value or "").strip() for value in values],
    )
)
