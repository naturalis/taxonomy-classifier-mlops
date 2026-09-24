"""Catalog of named, published primer pairs for primer-aware cropping.

Instead of pasting raw primer strings into a pipeline config, reference a named set (for
example ``its2_fits7_its4``). Each entry is a small, cited, IUPAC-validated record, so the
primer choice is reviewable in one place and testable. Resolve a name with
:func:`get_primer_set`; add a set with :func:`register`.

Reverse primers are stored 5'->3' as published; primer-aware cropping searches for their
reverse complement on the forward strand.
"""

from __future__ import annotations

from dataclasses import dataclass

from .primer import reverse_complement


@dataclass(frozen=True)
class PrimerSet:
    """A named, cited forward/reverse primer pair for one marker."""

    name: str
    marker: str
    forward: str
    reverse: str
    reference: str


_REGISTRY: dict[str, PrimerSet] = {}


def register(primer_set: PrimerSet) -> None:
    """Register a primer set, failing fast if a primer contains non-IUPAC bases."""
    if primer_set.name in _REGISTRY:
        raise ValueError(f"primer set {primer_set.name!r} is already registered")
    # reverse_complement raises ValueError on any non-IUPAC base, so the catalog self-checks.
    reverse_complement(primer_set.forward)
    reverse_complement(primer_set.reverse)
    _REGISTRY[primer_set.name] = primer_set


def available_primer_sets() -> list[str]:
    """Return the registered primer-set names, sorted."""
    return sorted(_REGISTRY)


def get_primer_set(name: str) -> PrimerSet:
    """Resolve a registered primer set by name (raises with the valid options)."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown primer set {name!r}; available: {available_primer_sets()}"
        ) from None


# --- Fungal ITS2 region ---
register(
    PrimerSet(
        name="its2_fits7_its4",
        marker="its",
        forward="GTGARTCATCGAATCTTTG",  # fITS7
        reverse="TCCTCCGCTTATTGATATGC",  # ITS4
        reference="fITS7 (Ihrmark et al. 2012) / ITS4 (White et al. 1990)",
    )
)
register(
    PrimerSet(
        name="its2_its3_its4",
        marker="its",
        forward="GCATCGATGAAGAACGCAGC",  # ITS3
        reverse="TCCTCCGCTTATTGATATGC",  # ITS4
        reference="ITS3 / ITS4 (White et al. 1990)",
    )
)
# Forward-only ITS2: crop from the fITS7 site to the end of the sequence (empty reverse
# -> reverse_primer resolves to None -> trim-to-end). fITS7 is the fungal-specific ITS2
# forward primer; dropping the ITS4 reverse boundary matches the trim-to-end extraction used
# to build the cropped UNITE database in ai-sequence-identification spikes/cropped_database.
register(
    PrimerSet(
        name="its2_fits7_fwd",
        marker="its",
        forward="GTGARTCATCGAATCTTTG",  # fITS7
        reverse="",  # no reverse boundary; keeps everything downstream of the forward site
        reference="fITS7 (Ihrmark et al. 2012), forward-only trim-to-end (fungal ITS2)",
    )
)

# --- Animal COI (co1) barcode region ---
register(
    PrimerSet(
        name="folmer_coi",
        marker="co1",
        forward="GGTCAACAAATCATAAAGATATTGG",  # LCO1490
        reverse="TAAACTTCAGGGTGACCAAAAAATCA",  # HCO2198
        reference="LCO1490 / HCO2198 (Folmer et al. 1994)",
    )
)
register(
    PrimerSet(
        name="leray_coi",
        marker="co1",
        forward="GGWACWGGWTGAACWGTWTAYCCYCC",  # mlCOIintF
        reverse="TANACYTCNGGRTGNCCRAARAAYCA",  # jgHCO2198 (inosine written as N)
        reference="mlCOIintF (Leray et al. 2013) / jgHCO2198 (Geller et al. 2013; I as N)",
    )
)
# Forward-only Leray: crop from the mlCOIintF match to the end of the sequence (empty
# reverse -> reverse_primer resolves to None -> trim-to-end). Matches the reference
# extraction in ai-sequence-identification spikes/cropped_database/extract_primer_regions.py,
# which trims the reverse (jgHCO2198) site rather than requiring it as a right boundary.
register(
    PrimerSet(
        name="leray_coi_fwd",
        marker="co1",
        forward="GGWACWGGWTGAACWGTWTAYCCYCC",  # mlCOIintF
        reverse="",  # no reverse boundary; keeps everything downstream of the forward site
        reference="mlCOIintF (Leray et al. 2013), forward-only trim-to-end (~313 bp on BOLD COI-5P)",
    )
)
