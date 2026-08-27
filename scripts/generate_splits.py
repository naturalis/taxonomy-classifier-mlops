#!/usr/bin/env python3
"""Generate leakage-safe train/validation split for the cleaned UNITE table.

Implements the split design documented in docs/data/splits.md:
  1. Collapse exact duplicate sequences (by sequence_hash).
  2. Group rows by sequence_hash.
  3. Stratify groups by family into train (85%) and validation (15%).
  4. Save sequence ID manifests and a full split manifest.

Inputs (one of):
  --cleaned-tsv   Path to the cleaned UNITE TSV with columns:
                  ID, Kingdom, Phylum, Class, Order, Family, Genus, Species,
                  SH, Lowest_Known_Level, Sequence
  --taxonomy-tsv  Path to taxonomy TSV (Feature ID / Taxon) + --fasta for sequences

Outputs (in --output-dir):
  train_ids.txt         — one sequence ID per line (train set)
  val_ids.txt           — one sequence ID per line (validation set)
  split_manifest.tsv    — full manifest: sequence_id, sequence_hash, family, split
  split_summary.txt     — human-readable summary with validation checks

Usage:
  python scripts/generate_splits.py --cleaned-tsv data/cleaned_unite.tsv --output-dir data/splits
  python scripts/generate_splits.py --taxonomy-tsv data/error_analysis/unite_taxonomy.txt \\
      --fasta data/referencedata/UNITE/20250219/UNITE_public_all_19.02.2025.fasta \\
      --output-dir data/splits
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


TRAIN_FRACTION = 0.85
VAL_FRACTION = 0.15
RANDOM_SEED = 42

# Subsampling defaults (per docs/data/splits.md)
DEFAULT_SUBSAMPLE_SIZE = 125_000
MIN_PER_FAMILY = 5
MAX_PER_FAMILY = 2000


def compute_sequence_hash(sequence: str) -> str:
    """Compute a stable hash for a normalized sequence."""
    normalized = sequence.upper().strip().replace("\n", "").replace("\r", "")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_taxonomy_string(taxon_str: str) -> dict[str, str]:
    """Parse a semicolon-separated taxonomy string into a dict of rank -> value."""
    rank_map = {"k": "kingdom", "p": "phylum", "c": "class", "o": "order",
                "f": "family", "g": "genus", "s": "species"}
    result = {}
    for field in taxon_str.split(";"):
        field = field.strip()
        if "__" in field:
            prefix, value = field.split("__", 1)
            rank = rank_map.get(prefix.strip())
            if rank:
                result[rank] = value if value and value != "None" else ""
    return result


def load_cleaned_tsv(path: Path) -> pd.DataFrame:
    """Load the cleaned UNITE TSV with pre-parsed columns."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    required = {"ID", "Sequence", "Family"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cleaned TSV missing columns: {missing}")
    df = df.rename(columns={"ID": "sequence_id"})
    df["family"] = df["Family"].fillna("").str.strip()
    df["sequence_hash"] = df["Sequence"].apply(compute_sequence_hash)
    return df[["sequence_id", "sequence_hash", "family"]]


def load_fasta(fasta_path: Path) -> pd.DataFrame:
    """Load from a FASTA file with taxonomy embedded in headers.

    Expected header format:
        >UNITE|<id>|<sh> k__...;p__...;f__<family>;g__...;s__...
    """
    rows: list[dict[str, str]] = []
    current_id: str | None = None
    current_family: str = ""
    current_seq: list[str] = []

    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_id:
                    rows.append({
                        "sequence_id": current_id,
                        "family": current_family,
                        "sequence_hash": compute_sequence_hash("".join(current_seq)),
                    })
                # Parse header: ID is first token, taxonomy follows
                header = line[1:]
                parts = header.split(None, 1)
                current_id = parts[0]
                current_family = ""
                if len(parts) > 1:
                    tax = parse_taxonomy_string(parts[1])
                    current_family = tax.get("family", "")
                current_seq = []
            else:
                current_seq.append(line)
        if current_id:
            rows.append({
                "sequence_id": current_id,
                "family": current_family,
                "sequence_hash": compute_sequence_hash("".join(current_seq)),
            })

    return pd.DataFrame(rows)


def load_taxonomy_and_fasta(taxonomy_path: Path, fasta_path: Path) -> pd.DataFrame:
    """Load from separate taxonomy TSV + FASTA files."""
    # Parse taxonomy
    tax_records: dict[str, dict[str, str]] = {}
    with open(taxonomy_path) as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t", 1)
            if len(parts) == 2:
                feature_id, taxon = parts
                parsed = parse_taxonomy_string(taxon)
                tax_records[feature_id] = parsed

    # Parse FASTA to get sequences
    sequences: dict[str, str] = {}
    current_id = None
    current_seq: list[str] = []
    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_id:
                    sequences[current_id] = "".join(current_seq)
                # Extract ID: first word after >
                current_id = line[1:].split()[0]
                current_seq = []
            else:
                current_seq.append(line)
        if current_id:
            sequences[current_id] = "".join(current_seq)

    # Merge
    rows = []
    for seq_id, seq in sequences.items():
        tax = tax_records.get(seq_id, {})
        rows.append({
            "sequence_id": seq_id,
            "family": tax.get("family", ""),
            "sequence_hash": compute_sequence_hash(seq),
        })

    return pd.DataFrame(rows)


def stratified_group_split(
    df: pd.DataFrame,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Split sequence-hash groups into train/val, stratified by family.

    Steps:
      1. Build one row per unique sequence_hash with its family label.
      2. Stratify those groups by family into train and validation.
      3. Map split labels back onto all rows.
    """
    # Build group-level dataframe: one row per sequence_hash
    groups = df.groupby("sequence_hash").agg(
        family=("family", "first"),
        count=("sequence_id", "count"),
    ).reset_index()

    n_groups = len(groups)

    # Short-circuit: if too few groups to split, assign all to train
    if n_groups < 2:
        df["split"] = "train"
        return df

    n_val = max(1, int(round(n_groups * val_fraction)))

    # For stratification, families with very few groups get a fallback label
    # to avoid errors in train_test_split with too-small strata.
    # Also merge families when there are more distinct families than the
    # smaller split partition can accommodate.
    family_counts = groups["family"].value_counts()
    min_strata_size = 2  # need at least 2 to split

    # Determine how many distinct strata we can support
    max_strata = min(n_val, n_groups - n_val)

    # Disable stratification when the smallest partition cannot support ≥2 strata
    if max_strata < 2:
        stratify = None
    else:
        # If we have more families than supported strata, merge the smallest
        # families into __RARE__ until we're within limits.
        if len(family_counts) > max_strata:
            # Keep the top (max_strata - 1) families; merge the rest
            keep_families = set(family_counts.head(max(1, max_strata - 1)).index)
            rare_families = set(family_counts.index) - keep_families
        else:
            rare_families = set(family_counts[family_counts < min_strata_size].index)

        strat_labels = groups["family"].apply(
            lambda f: f if f not in rare_families else "__RARE__"
        )

        # If all labels collapsed to a single value, stratification is meaningless
        if strat_labels.nunique() < 2:
            stratify = None
        else:
            stratify = strat_labels

    # Perform the split
    train_groups, val_groups = train_test_split(
        groups["sequence_hash"],
        test_size=val_fraction,
        random_state=seed,
        stratify=stratify,
    )

    val_hashes = set(val_groups)
    df["split"] = np.where(df["sequence_hash"].isin(val_hashes), "val", "train")
    return df


def subsample_training_data(
    df: pd.DataFrame,
    target_size: int = DEFAULT_SUBSAMPLE_SIZE,
    min_per_family: int = MIN_PER_FAMILY,
    max_per_family: int = MAX_PER_FAMILY,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create a stratified family-preserving subsample of training data.

    Operates on sequence_hash groups to respect leakage rules.
    Applies per-family min/cap constraints, then samples remaining budget
    proportionally across families.

    Args:
        df: DataFrame with columns [sequence_id, sequence_hash, family, split].
            Only rows where split == 'train' are subsampled.
        target_size: Target number of unique sequence_hash groups in the subsample.
        min_per_family: Minimum hash groups per family (take all if fewer exist).
        max_per_family: Maximum hash groups per family.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame subset of the input containing only the subsampled rows,
        with the original split labels preserved.
    """
    import numpy as np

    rng = np.random.default_rng(seed)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    # Build group-level view: one row per sequence_hash
    groups = train_df.groupby("sequence_hash").agg(
        family=("family", "first"),
        count=("sequence_id", "count"),
    ).reset_index()

    # Per-family allocation
    family_groups = groups.groupby("family")["sequence_hash"].apply(list).to_dict()

    selected_hashes: set[str] = set()

    # Phase 1: Guarantee minimum per family (or all if fewer exist)
    for family, hashes in family_groups.items():
        n_take = min(len(hashes), min_per_family)
        chosen = rng.choice(hashes, size=n_take, replace=False).tolist()
        selected_hashes.update(chosen)

    # Phase 2: Apply cap and fill remaining budget proportionally
    budget_remaining = target_size - len(selected_hashes)

    if budget_remaining > 0:
        # Build pool of available hashes (not yet selected, respecting cap)
        family_available: dict[str, list[str]] = {}
        for family, hashes in family_groups.items():
            already_selected = [h for h in hashes if h in selected_hashes]
            remaining = [h for h in hashes if h not in selected_hashes]
            cap_room = max(0, max_per_family - len(already_selected))
            family_available[family] = remaining[:cap_room] if cap_room < len(remaining) else remaining

        # Total available across all families
        total_available = sum(len(v) for v in family_available.values())

        if total_available <= budget_remaining:
            # Take everything available
            for hashes in family_available.values():
                selected_hashes.update(hashes)
        else:
            # Proportional allocation
            for family, available in family_available.items():
                if not available:
                    continue
                proportion = len(available) / total_available
                n_alloc = int(round(proportion * budget_remaining))
                n_take = min(n_alloc, len(available))
                if n_take > 0:
                    chosen = rng.choice(available, size=n_take, replace=False).tolist()
                    selected_hashes.update(chosen)

    # Map selected hashes back to rows
    subsample_train = train_df[train_df["sequence_hash"].isin(selected_hashes)]
    return subsample_train


def validate_split(df: pd.DataFrame) -> list[str]:
    """Run validation checks per docs/data/splits.md."""
    issues = []

    family_series = df["family"].fillna("").astype(str).str.strip()

    train_hashes = set(df.loc[df["split"] == "train", "sequence_hash"])
    val_hashes = set(df.loc[df["split"] == "val", "sequence_hash"])
    train_ids = set(df.loc[df["split"] == "train", "sequence_id"])
    val_ids = set(df.loc[df["split"] == "val", "sequence_id"])

    # Check 0: Upstream family-label cleaning assumptions still hold
    blank_family_rows = int((family_series == "").sum())
    if blank_family_rows > 0:
        issues.append(
            "WARN: "
            f"{blank_family_rows} rows have blank family labels; expected upstream "
            "label cleaning to replace missing values before splitting"
        )

    # Check 1: No sequence_hash overlap
    hash_overlap = train_hashes & val_hashes
    if hash_overlap:
        issues.append(f"FAIL: {len(hash_overlap)} sequence_hash values in both splits")

    # Check 2: No sequence_id overlap
    id_overlap = train_ids & val_ids
    if id_overlap:
        issues.append(f"FAIL: {len(id_overlap)} sequence_id values in both splits")

    # Check 3: Proportions within expected range
    n_train = len(df[df["split"] == "train"])
    n_val = len(df[df["split"] == "val"])
    total = n_train + n_val
    train_pct = n_train / total * 100 if total else 0
    val_pct = n_val / total * 100 if total else 0
    if not (80 <= train_pct <= 90):
        issues.append(f"WARN: Train proportion {train_pct:.1f}% outside [80, 90] range")
    if not (10 <= val_pct <= 20):
        issues.append(f"WARN: Val proportion {val_pct:.1f}% outside [10, 20] range")

    # Check 4: Family coverage in validation
    val_families = df.loc[df["split"] == "val", "family"].value_counts()
    if len(val_families) > 0:
        top3_share = val_families.head(3).sum() / val_families.sum() * 100
        if top3_share > 50:
            issues.append(
                f"WARN: Top 3 families dominate {top3_share:.1f}% of validation set"
            )

    return issues


def write_outputs(
    df: pd.DataFrame,
    output_dir: Path,
    storage_url: str | None = None,
    subsample_df: pd.DataFrame | None = None,
    subsample_params: dict | None = None,
    overwrite: bool = False,
) -> None:
    """Write split manifests and ID lists locally, and optionally upload to Azure Storage."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Guard against accidental overwrites
    if not overwrite:
        existing = [f.name for f in output_dir.iterdir() if f.suffix in (".txt", ".tsv")]
        if existing:
            raise FileExistsError(
                f"Output directory '{output_dir}' already contains split files: "
                f"{existing}. Use --overwrite to replace them."
            )

    # Train IDs (full)
    train_ids = df.loc[df["split"] == "train", "sequence_id"].sort_values()
    train_ids.to_csv(output_dir / "train_ids.txt", index=False, header=False)

    # Val IDs
    val_ids = df.loc[df["split"] == "val", "sequence_id"].sort_values()
    val_ids.to_csv(output_dir / "val_ids.txt", index=False, header=False)

    # Full manifest
    manifest = df[["sequence_id", "sequence_hash", "family", "split"]].sort_values("sequence_id")
    manifest.to_csv(output_dir / "split_manifest.tsv", sep="\t", index=False)

    # Subsampled train (if requested)
    if subsample_df is not None:
        sample_ids = subsample_df["sequence_id"].sort_values()
        sample_ids.to_csv(output_dir / "train_sample_ids.txt", index=False, header=False)

    # Summary
    n_train = len(train_ids)
    n_val = len(val_ids)
    total = n_train + n_val
    n_families_train = df.loc[df["split"] == "train", "family"].nunique()
    n_families_val = df.loc[df["split"] == "val", "family"].nunique()
    n_hashes_train = df.loc[df["split"] == "train", "sequence_hash"].nunique()
    n_hashes_val = df.loc[df["split"] == "val", "sequence_hash"].nunique()

    issues = validate_split(df)

    train_pct = (n_train / total * 100) if total > 0 else 0.0
    val_pct = (n_val / total * 100) if total > 0 else 0.0

    summary_lines = [
        "Split Summary",
        "=============",
        f"Total sequences:         {total:,}",
        f"Train sequences:         {n_train:,} ({train_pct:.1f}%)",
        f"Validation sequences:    {n_val:,} ({val_pct:.1f}%)",
        f"",
        f"Unique hashes (train):   {n_hashes_train:,}",
        f"Unique hashes (val):     {n_hashes_val:,}",
        f"Families (train):        {n_families_train:,}",
        f"Families (val):          {n_families_val:,}",
        f"",
        f"Random seed:             {RANDOM_SEED}",
        f"Target split:            {TRAIN_FRACTION * 100:.0f}/{VAL_FRACTION * 100:.0f}",
        "",
        "Validation Checks",
        "-----------------",
    ]
    if issues:
        summary_lines.extend(issues)
    else:
        summary_lines.append("ALL CHECKS PASSED")

    # Subsample details
    if subsample_df is not None and subsample_params:
        n_sample = len(subsample_df)
        n_sample_hashes = subsample_df["sequence_hash"].nunique()
        n_sample_families = subsample_df["family"].nunique()
        summary_lines.extend([
            "",
            "Train Subsample",
            "---------------",
            f"Sample sequences:        {n_sample:,}",
            f"Sample unique hashes:    {n_sample_hashes:,}",
            f"Sample families:         {n_sample_families:,}",
            f"Target hash groups:      {subsample_params.get('target_size', 'N/A'):,}",
            f"Min per family:          {subsample_params.get('min_per_family', 'N/A')}",
            f"Max per family:          {subsample_params.get('max_per_family', 'N/A')}",
            f"Output file:             train_sample_ids.txt",
        ])

    summary = "\n".join(summary_lines) + "\n"
    (output_dir / "split_summary.txt").write_text(summary)
    print(summary)

    # Upload to Azure Storage if requested
    if storage_url:
        upload_to_storage(output_dir, storage_url)


def upload_to_storage(output_dir: Path, storage_url: str) -> None:
    """Upload split outputs to Azure ADLS Gen2 / Blob Storage.

    Args:
        output_dir: Local directory containing the split outputs.
        storage_url: ADLS Gen2 URL, e.g.
            https://<account>.dfs.core.windows.net/<container>/splits/<version>
            or https://<account>.blob.core.windows.net/<container>/splits/<version>
    """
    from urllib.parse import urlparse

    from azure.identity import DefaultAzureCredential

    parsed = urlparse(storage_url.rstrip("/"))
    hostname = parsed.hostname or ""
    # Path format: /<container>/<directory/path>
    path_parts = parsed.path.strip("/").split("/", 1)
    container_name = path_parts[0]
    directory_path = path_parts[1] if len(path_parts) > 1 else ""

    credential = DefaultAzureCredential()

    # Normalize blob URLs to dfs for DataLakeServiceClient
    if ".blob.core.windows.net" in hostname:
        dfs_hostname = hostname.replace(".blob.core.windows.net", ".dfs.core.windows.net")
    else:
        dfs_hostname = hostname
    account_url = f"{parsed.scheme}://{dfs_hostname}"

    from azure.storage.filedatalake import DataLakeServiceClient

    service_client = DataLakeServiceClient(account_url=account_url, credential=credential)
    fs_client = service_client.get_file_system_client(container_name)

    files_to_upload = [
        "train_ids.txt",
        "train_sample_ids.txt",
        "val_ids.txt",
        "split_manifest.tsv",
        "split_summary.txt",
    ]

    for filename in files_to_upload:
        local_path = output_dir / filename
        if not local_path.exists():
            continue
        remote_path = f"{directory_path}/{filename}" if directory_path else filename
        file_client = fs_client.get_file_client(remote_path)
        with open(local_path, "rb") as f:
            file_client.upload_data(f, overwrite=True)
        print(f"  Uploaded: {remote_path}")

    print(f"Upload complete: {storage_url}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate leakage-safe train/validation split for UNITE data."
    )
    parser.add_argument(
        "--cleaned-tsv",
        type=Path,
        help="Path to cleaned UNITE TSV (ID, Kingdom, ..., Sequence columns).",
    )
    parser.add_argument(
        "--taxonomy-tsv",
        type=Path,
        help="Path to taxonomy TSV (Feature ID / Taxon format).",
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        help="Path to FASTA file. Use alone if headers contain taxonomy, or with --taxonomy-tsv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/splits"),
        help="Output directory for manifests (default: data/splits).",
    )
    parser.add_argument(
        "--storage-url",
        type=str,
        default=None,
        help=(
            "Azure ADLS Gen2 URL to upload outputs. "
            "E.g. https://stoembedaiseqdevdl31x0.dfs.core.windows.net/artifacts/splits/unite-its2-v20250219"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Subsample training data to N unique sequence-hash groups. "
            "Uses stratified family-preserving sampling with min/cap constraints. "
            f"Suggested range: 100k-150k (default: disabled)."
        ),
    )
    parser.add_argument(
        "--min-per-family",
        type=int,
        default=MIN_PER_FAMILY,
        help=f"Minimum sequence-hash groups per family in subsample (default: {MIN_PER_FAMILY}).",
    )
    parser.add_argument(
        "--max-per-family",
        type=int,
        default=MAX_PER_FAMILY,
        help=f"Maximum sequence-hash groups per family in subsample (default: {MAX_PER_FAMILY}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing output files. Without this flag, the script exits if outputs exist.",
    )
    args = parser.parse_args()

    seed = args.seed

    # Load data
    if args.cleaned_tsv:
        print(f"Loading cleaned TSV: {args.cleaned_tsv}")
        try:
            df = load_cleaned_tsv(args.cleaned_tsv)
        except ValueError as e:
            sys.exit(f"ERROR: {e}")
    elif args.taxonomy_tsv and args.fasta:
        print(f"Loading taxonomy: {args.taxonomy_tsv}")
        print(f"Loading FASTA: {args.fasta}")
        df = load_taxonomy_and_fasta(args.taxonomy_tsv, args.fasta)
    elif args.fasta:
        print(f"Loading FASTA (taxonomy from headers): {args.fasta}")
        df = load_fasta(args.fasta)
    else:
        parser.error(
            "Provide one of: --cleaned-tsv, --fasta (with taxonomy in headers), "
            "or --taxonomy-tsv + --fasta."
        )

    print(f"Loaded {len(df):,} sequences with {df['sequence_hash'].nunique():,} unique hashes")
    print(f"Families: {df['family'].nunique():,}")

    # Split
    print("Generating stratified split...")
    df = stratified_group_split(df, val_fraction=VAL_FRACTION, seed=seed)

    # Subsample if requested
    subsample_df = None
    subsample_params = None
    if args.subsample:
        print(f"Subsampling training data to ~{args.subsample:,} hash groups...")
        subsample_df = subsample_training_data(
            df,
            target_size=args.subsample,
            min_per_family=args.min_per_family,
            max_per_family=args.max_per_family,
            seed=seed,
        )
        subsample_params = {
            "target_size": args.subsample,
            "min_per_family": args.min_per_family,
            "max_per_family": args.max_per_family,
        }
        n_sample_hashes = subsample_df["sequence_hash"].nunique()
        print(f"Subsample: {n_sample_hashes:,} training hash groups retained")

    # Write outputs
    write_outputs(
        df, args.output_dir,
        storage_url=args.storage_url,
        subsample_df=subsample_df,
        subsample_params=subsample_params,
        overwrite=args.overwrite,
    )
    print(f"\nManifests written to: {args.output_dir}")
    if args.storage_url:
        print(f"Uploaded to: {args.storage_url}")


if __name__ == "__main__":
    main()
