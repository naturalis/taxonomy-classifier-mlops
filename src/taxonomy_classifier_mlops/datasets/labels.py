"""Rare-label collapse for the dataset stage (P2).

Collapses genus/species labels that are too rare to learn (by *train-split* counts) to the
empty sentinel, cascading so a dropped genus also drops its species. Counting on the train
split only avoids leaking val/test label frequencies into the training label space.

Pure standard library so importing the dataset package stays cheap.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RareCollapse:
    """A precomputed set of genus/species labels to blank out, with cascade semantics."""

    rare_genera: frozenset[str]
    rare_species: frozenset[str]

    def apply(self, taxonomy: Mapping[str, str]) -> dict[str, str]:
        """Return a copy of ``taxonomy`` with rare genus/species labels blanked.

        A rare genus cascades: its species label is blanked too. A rare species alone
        blanks only the species. Empty labels are left untouched.
        """
        out = dict(taxonomy)
        genus = out.get("genus", "")
        species = out.get("species", "")
        if genus and genus in self.rare_genera:
            out["genus"] = ""
            out["species"] = ""
        elif species and species in self.rare_species:
            out["species"] = ""
        return out


def build_rare_collapse(
    train_taxonomies: list[Mapping[str, str]],
    *,
    min_genus: int,
    min_species: int,
) -> RareCollapse:
    """Build a :class:`RareCollapse` from train-split taxonomy dicts.

    Genera occurring in fewer than ``min_genus`` train records, and species occurring in
    fewer than ``min_species`` train records, are marked rare.
    """
    genus_counts = Counter(t["genus"] for t in train_taxonomies if t.get("genus"))
    species_counts = Counter(t["species"] for t in train_taxonomies if t.get("species"))
    rare_genera = frozenset(g for g, c in genus_counts.items() if c < min_genus)
    rare_species = frozenset(s for s, c in species_counts.items() if c < min_species)
    return RareCollapse(rare_genera=rare_genera, rare_species=rare_species)
