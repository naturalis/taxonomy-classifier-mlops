"""Generate a small, synthetic sample dataset for the blueprint's golden path.

The data is fully synthetic (random sequences over a tiny fake taxonomy) so it carries no
licensing constraints and is safe to commit. It is deterministic: running this script always
produces the same files, which makes smoke runs reproducible.

Outputs (written under ``samples/``):
* ``reference.tsv``     - reference records: id, sequence, and the taxonomy ranks.
* ``query.tsv``         - unclassified query sequences: id, sequence.
* ``ground_truth.tsv``  - true labels for the query ids (id + taxonomy ranks).

Usage:
    python scripts/generate_sample_data.py [--out samples] [--reference-size 40] [--query-size 10]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]

# A tiny fake taxonomy tree. Each leaf is a full lineage; sequences are generated per record.
_LINEAGES = [
    [
        "Fungi",
        "Ascomycota",
        "Eurotiomycetes",
        "Eurotiales",
        "Aspergillaceae",
        "Aspergillus",
        "Aspergillus niger",
    ],
    [
        "Fungi",
        "Ascomycota",
        "Eurotiomycetes",
        "Eurotiales",
        "Aspergillaceae",
        "Penicillium",
        "Penicillium chrysogenum",
    ],
    [
        "Fungi",
        "Basidiomycota",
        "Agaricomycetes",
        "Agaricales",
        "Agaricaceae",
        "Agaricus",
        "Agaricus bisporus",
    ],
    [
        "Fungi",
        "Basidiomycota",
        "Agaricomycetes",
        "Boletales",
        "Boletaceae",
        "Boletus",
        "Boletus edulis",
    ],
    [
        "Fungi",
        "Ascomycota",
        "Sordariomycetes",
        "Hypocreales",
        "Nectriaceae",
        "Fusarium",
        "Fusarium oxysporum",
    ],
]

_BASES = "ACGT"


def _random_sequence(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(_BASES) for _ in range(length))


def _mutate(rng: random.Random, sequence: str, edits: int) -> str:
    chars = list(sequence)
    for _ in range(edits):
        pos = rng.randrange(len(chars))
        chars[pos] = rng.choice(_BASES)
    return "".join(chars)


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header)]
    lines.extend("\t".join(row) for row in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Single-letter rank prefixes for FASTA header taxonomy (k__..;p__..;..;s__..).
_RANK_PREFIXES = ["k", "p", "c", "o", "f", "g", "s"]


def _write_fasta(path: Path, records: list[tuple[str, str, list[str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for record_id, sequence, lineage in records:
        taxonomy = ";".join(f"{prefix}__{value}" for prefix, value in zip(_RANK_PREFIXES, lineage))
        lines.append(f">{record_id} {taxonomy}")
        lines.append(sequence)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_query_fasta(path: Path, rows: list[list[str]]) -> None:
    """Write a query FASTA (headers carry only the id; queries are unlabelled)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for record_id, sequence in rows:
        lines.append(f">{record_id}")
        lines.append(sequence)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(out_dir: Path, reference_size: int, query_size: int, seed: int, length: int) -> None:
    rng = random.Random(seed)  # nosec B311 - synthetic fixture data, not security-sensitive

    # Per-purpose subfolders so each dataset mode can bind a folder that holds only its input.
    reference_dir = out_dir / "reference"
    query_dir = out_dir / "query"
    ground_truth_dir = out_dir / "ground_truth"

    reference_rows: list[list[str]] = []
    reference_sequences: list[tuple[str, str, list[str]]] = []  # (id, sequence, lineage)
    for i in range(reference_size):
        lineage = _LINEAGES[i % len(_LINEAGES)]
        record_id = f"ref_{i:04d}"
        sequence = _random_sequence(rng, length)
        reference_rows.append([record_id, sequence, *lineage])
        reference_sequences.append((record_id, sequence, lineage))
    # FASTA drives the reference mode; the table serves ground-truth matching and validation.
    _write_fasta(reference_dir / "reference.fasta", reference_sequences)
    _write_tsv(reference_dir / "reference.tsv", ["id", "sequence", *RANKS], reference_rows)

    # Queries are near-copies of reference sequences (0-2 edits), with their own ids; ground
    # truth carries the source record's lineage so evaluation has a known answer.
    query_rows: list[list[str]] = []
    truth_rows: list[list[str]] = []
    for j in range(query_size):
        _, source_seq, lineage = reference_sequences[rng.randrange(len(reference_sequences))]
        query_id = f"query_{j:04d}"
        query_seq = _mutate(rng, source_seq, rng.randint(0, 2))
        query_rows.append([query_id, query_seq])
        truth_rows.append([query_id, *lineage])
    _write_query_fasta(query_dir / "query.fasta", query_rows)
    _write_tsv(query_dir / "query.tsv", ["id", "sequence"], query_rows)
    _write_tsv(ground_truth_dir / "ground_truth.tsv", ["id", *RANKS], truth_rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sample data")
    parser.add_argument("--out", default="samples", help="Output directory.")
    parser.add_argument("--reference-size", type=int, default=40)
    parser.add_argument("--query-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--length", type=int, default=200)
    args = parser.parse_args(argv)
    generate(Path(args.out), args.reference_size, args.query_size, args.seed, args.length)
    print(f"Wrote synthetic sample data to {args.out}/")


if __name__ == "__main__":
    main()
