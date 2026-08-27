#!/usr/bin/env python3
"""Sample data for embedding EDA: 10 random families × 100 records + optional query sequences.

Supports BOLD (CO1) and UNITE (ITS) reference datasets.

Outputs (in dataset-specific output directory):
    <prefix>_sample.fasta        — 1000 reference records (10 families × 100)
    <prefix>_sample_meta.csv     — taxonomy metadata
    <prefix>_query_sample.fasta  — 10 random query sequences (if available)
    sampling_report.txt          — summary of what was selected

Usage:
    python scripts/sample_reference_data.py --dataset bold [--seed 42]
    python scripts/sample_reference_data.py --dataset unite [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

DATASETS = {
    "bold": {
        "zip_path": Path("data/referencedata/BOLD/20260327/BOLD_Public.27-Mar-2026.zip"),
        "fasta_name": "BOLD_Public.27-Mar-2026.fasta",
        "query_fasta": Path("data/raw/CO1.fasta"),
        "output_dir": Path("data/random_sample_10_families_1k_bold"),
        "sample_prefix": "bold_sample",
        "query_prefix": "co1_query_sample",
    },
    "unite": {
        "zip_path": Path("data/referencedata/UNITE/20250219/UNITE_public_all_19.02.2025.zip"),
        "fasta_name": "UNITE_public_all_19.02.2025.fasta",
        "query_fasta": Path("data/raw/ITS.fasta"),
        "output_dir": Path("data/random_sample_10_families_1k_unite"),
        "sample_prefix": "unite_sample",
        "query_prefix": "its_query_sample",
    },
}

N_FAMILIES = 10
N_PER_FAMILY = 100
N_QUERIES = 10

# Minimum records a family must have to be eligible for selection
MIN_FAMILY_SIZE = N_PER_FAMILY

# Regex to parse FASTA headers from BOLD or UNITE:
#   >BOLD|<process_id>|<marker> k__...;p__...;f__<family>;g__<genus>;s__<species>;...
#   >UNITE|<udb_id>|<sh_id> k__...;p__...;f__<family>;g__<genus>;s__<species>;...
TAXONOMY_PATTERN = re.compile(
    r">(?P<source>BOLD|UNITE)\|(?P<process_id>[^|]+)\|(?P<marker>[^\s]+)\s+"
    r"(?P<lineage>.+)"
)
RANK_PATTERN = re.compile(r"(?P<rank>[a-z]+)__(?P<value>[^;]+)")


def parse_bold_header(header: str) -> dict | None:
    """Parse a BOLD FASTA header into a metadata dict."""
    m = TAXONOMY_PATTERN.match(header)
    if not m:
        return None

    info = {
        "process_id": m.group("process_id"),
        "marker": m.group("marker"),
    }

    for rm in RANK_PATTERN.finditer(m.group("lineage")):
        rank, value = rm.group("rank"), rm.group("value")
        if value == "None":
            value = ""
        rank_map = {
            "k": "kingdom", "skg": "subkingdom", "p": "phylum", "sp": "subphylum",
            "c": "class", "o": "order", "f": "family", "sf": "subfamily",
            "t": "tribe", "g": "genus", "s": "species", "ss": "subspecies",
        }
        if rank in rank_map:
            info[rank_map[rank]] = value

    return info


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Read a FASTA file, returning list of (header, sequence) tuples."""
    records = []
    header = None
    seq_parts = []

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_parts)))
                header = line
                seq_parts = []
            else:
                seq_parts.append(line)

    if header is not None:
        records.append((header, "".join(seq_parts)))

    return records


def stream_fasta_from_zip(
    zip_path: Path, fasta_name: str
) -> "__import__('typing').Generator[tuple[str, str], None, None]":
    """Stream FASTA records from a file inside a zip without extracting to disk."""
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(fasta_name) as raw:
            f = io.TextIOWrapper(raw, encoding="utf-8")
            header = None
            seq_parts: list[str] = []
            for line in f:
                line = line.rstrip("\n")
                if line.startswith(">"):
                    if header is not None:
                        yield (header, "".join(seq_parts))
                    header = line
                    seq_parts = []
                else:
                    seq_parts.append(line)
            if header is not None:
                yield (header, "".join(seq_parts))


def write_fasta(records: list[tuple[str, str]], path: Path, wrap: int = 80) -> None:
    """Write records as a FASTA file with line-wrapped sequences."""
    with open(path, "w") as f:
        for header, seq in records:
            f.write(f"{header}\n")
            for i in range(0, len(seq), wrap):
                f.write(f"{seq[i:i+wrap]}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        default="bold",
        help="Reference dataset to sample from (default: bold)",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ds = DATASETS[args.dataset]
    ref_zip = ds["zip_path"]
    fasta_name = ds["fasta_name"]
    query_fasta = ds["query_fasta"]
    output_dir = ds["output_dir"]
    sample_prefix = ds["sample_prefix"]
    query_prefix = ds["query_prefix"]

    # --- Validate inputs ---
    if not ref_zip.exists():
        print(f"ERROR: {ref_zip} not found. Run data/download-data.sh first.", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Stream headers to build family index ---
    # Two-pass approach: first pass reads only headers to index families,
    # second pass reads the full records for selected indices.
    print(f"Pass 1: Indexing families from {ref_zip} (streaming)...")
    family_to_indices: dict[str, list[int]] = defaultdict(list)
    header_cache: dict[int, str] = {}  # index -> header (lightweight, ~200 bytes each)
    record_count = 0

    for header, _seq in stream_fasta_from_zip(ref_zip, fasta_name):
        meta = parse_bold_header(header)
        if meta and meta.get("family"):
            family_to_indices[meta["family"]].append(record_count)
            header_cache[record_count] = header
        record_count += 1
        if record_count % 500_000 == 0:
            print(f"  ...scanned {record_count:,} records")

    print(f"  Total records: {record_count:,}")
    print(f"  Total families: {len(family_to_indices):,}")

    eligible_families = {
        fam: indices
        for fam, indices in family_to_indices.items()
        if len(indices) >= MIN_FAMILY_SIZE
    }
    print(f"  Families with >= {MIN_FAMILY_SIZE} records: {len(eligible_families)}")

    if len(eligible_families) < N_FAMILIES:
        print(
            f"ERROR: Only {len(eligible_families)} eligible families, need {N_FAMILIES}.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Step 2: Randomly select families and choose record indices ---
    selected_families = rng.sample(sorted(eligible_families.keys()), N_FAMILIES)
    print(f"  Selected families: {selected_families}")

    target_indices: set[int] = set()
    family_for_index: dict[int, str] = {}
    for family in selected_families:
        chosen = rng.sample(eligible_families[family], N_PER_FAMILY)
        for idx in chosen:
            target_indices.add(idx)
            family_for_index[idx] = family

    # --- Step 3: Second pass — read full records for selected indices ---
    print(f"Pass 2: Reading {len(target_indices)} selected records (streaming)...")
    index_to_record: dict[int, tuple[str, str]] = {}
    current_idx = 0

    for header, seq in stream_fasta_from_zip(ref_zip, fasta_name):
        if current_idx in target_indices:
            index_to_record[current_idx] = (header, seq)
            if len(index_to_record) == len(target_indices):
                break  # all found, stop early
        current_idx += 1

    # Assemble in family-sorted order
    sampled_bold: list[tuple[str, str]] = []
    sampled_bold_meta: list[dict] = []

    for family in sorted(selected_families):
        chosen = [
            idx for idx in sorted(target_indices) if family_for_index.get(idx) == family
        ]
        for idx in chosen:
            record = index_to_record[idx]
            sampled_bold.append(record)
            sampled_bold_meta.append(parse_bold_header(record[0]))

    # --- Step 4: Randomly select query sequences ---
    co1_sample = []
    if query_fasta and query_fasta.exists():
        print(f"Reading queries: {query_fasta}")
        co1_records = read_fasta(query_fasta)
        print(f"  Total records: {len(co1_records):,}")
        co1_sample = rng.sample(co1_records, min(N_QUERIES, len(co1_records)))

    # --- Step 5: Write outputs ---
    bold_fasta_out = output_dir / f"{sample_prefix}.fasta"
    bold_meta_out = output_dir / f"{sample_prefix}_meta.csv"
    co1_fasta_out = output_dir / f"{query_prefix}.fasta"
    report_out = output_dir / "sampling_report.txt"

    write_fasta(sampled_bold, bold_fasta_out)
    print(f"  Wrote {len(sampled_bold)} records to {bold_fasta_out}")

    if co1_sample:
        write_fasta(co1_sample, co1_fasta_out)
        print(f"  Wrote {len(co1_sample)} queries to {co1_fasta_out}")

    # Write metadata CSV
    meta_fields = [
        "process_id", "marker", "kingdom", "phylum", "class", "order",
        "family", "subfamily", "genus", "species",
    ]
    with open(bold_meta_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=meta_fields, extrasaction="ignore")
        writer.writeheader()
        for meta in sampled_bold_meta:
            writer.writerow({k: meta.get(k, "") for k in meta_fields})
    print(f"  Wrote metadata to {bold_meta_out}")

    # Write sampling report
    family_counts = defaultdict(int)
    genus_counts = defaultdict(int)
    species_counts = defaultdict(int)
    for meta in sampled_bold_meta:
        family_counts[meta.get("family", "")] += 1
        if meta.get("genus"):
            genus_counts[meta["genus"]] += 1
        if meta.get("species"):
            species_counts[meta["species"]] += 1

    with open(report_out, "w") as f:
        f.write("Embedding EDA Sampling Report\n")
        f.write(f"{'=' * 40}\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Date: auto-generated\n\n")
        f.write(f"Reference source: {ref_zip} ({fasta_name})\n")
        f.write(f"Total records in reference: {record_count:,}\n")
        if query_fasta:
            f.write(f"Query source: {query_fasta}\n")
        f.write(f"\nSample: {N_FAMILIES} families × {N_PER_FAMILY} records = {len(sampled_bold)}\n")
        f.write(f"Query sample: {len(co1_sample)} records\n\n")
        f.write("Selected families (records):\n")
        for fam in sorted(selected_families):
            total_available = len(eligible_families[fam])
            f.write(f"  {fam}: {family_counts[fam]} sampled / {total_available} available\n")
        f.write(f"\nUnique genera in sample: {len(genus_counts)}\n")
        f.write(f"Unique species in sample: {len(species_counts)}\n")
        f.write(f"Records with no species label: {sum(1 for m in sampled_bold_meta if not m.get('species'))}\n")

    print(f"  Wrote report to {report_out}")
    print("\nDone.")


if __name__ == "__main__":
    main()
