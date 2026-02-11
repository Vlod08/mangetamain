#!/usr/bin/env python3
"""Preprocessing script for mangetamain data.

This script prepares the raw Food.com CSV files for production use by:
1. Loading and preprocessing raw CSVs
2. Computing derived columns (country, season)
3. Pre-computing TF-IDF signatures for countries and seasons
4. Exporting optimized Parquet files
5. Generating checksums for verification

Usage:
    python scripts/prepare_data.py [--input-dir DATA_DIR] [--output-dir OUTPUT_DIR]

The output files should be uploaded to a GitHub Release for distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from mangetamain.config import (
    DATA_DIR,
    INTERACTIONS_PARQUET,
    INTERACTIONS_SAMPLE_PARQUET,
    RECIPES_PARQUET,
    RECIPES_SAMPLE_PARQUET,
)
from mangetamain.core.app_logging import get_logger, setup_logging
from mangetamain.core.dataset import InteractionsDataset, RecipesDataset
from mangetamain.core.handlers.country_handler import CountryHandler
from mangetamain.core.handlers.seasonnality_handler import SeasonalityHandler
from mangetamain.core.recipes_eda import RecipesEDAService


# Initialize logging
setup_logging()
logger = get_logger("prepare_data")


def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def format_duration(seconds: float) -> str:
    """Format duration in human-readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes)}m {secs:.1f}s"


def format_size(bytes_size: int) -> str:
    """Format file size in human-readable format."""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_size < 1024:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024
    return f"{bytes_size:.1f} TB"


def preprocess_recipes(
    input_dir: Path,
    output_dir: Path,
    countries_file: Path,
    sample_frac: float = 0.2,
) -> tuple[pd.DataFrame, dict]:
    """Preprocess recipes dataset with all derived columns.

    Args:
        input_dir: Directory containing raw CSV files.
        output_dir: Directory for output files.
        countries_file: Path to countries.json reference file.

    Returns:
        Tuple of (preprocessed DataFrame, metadata dict).
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING RECIPES DATASET")
    logger.info("=" * 60)

    start_time = time.time()
    metadata = {"recipes": {}, "recipes_sample": {}}

    # Step 1: Load and basic preprocessing
    logger.info("Step 1/4: Loading and basic preprocessing...")
    step_start = time.time()

    recipes_ds = RecipesDataset(data_dir=input_dir)
    df = recipes_ds.load(preprocess=True)

    metadata["recipes"]["raw_rows"] = len(df)
    metadata["recipes"]["columns"] = list(df.columns)
    logger.info(
        f"  Loaded {len(df):,} recipes in {format_duration(time.time() - step_start)}"
    )

    # Step 2: Add country information
    logger.info("Step 2/4: Extracting country information...")
    step_start = time.time()

    country_handler = CountryHandler(ref_path=str(countries_file))
    country_handler.build_ref()

    columns_to_fetch = ["tags"]
    df_with_country = country_handler.fetch(df.copy(), columns_to_fetch)
    df_with_country = country_handler.infer(df_with_country)

    # Rename 'region' to 'continent' for clarity
    if "region" in df_with_country.columns:
        df_with_country.rename(columns={"region": "continent"}, inplace=True)

    countries_found = df_with_country["country"].ne("").sum()
    metadata["recipes"]["countries_found"] = int(countries_found)
    logger.info(
        f"  Found country for {countries_found:,} recipes "
        f"({100 * countries_found / len(df):.1f}%) "
        f"in {format_duration(time.time() - step_start)}"
    )

    # Step 3: Add season information
    logger.info("Step 3/4: Extracting season information...")
    step_start = time.time()

    season_handler = SeasonalityHandler()
    df_final = season_handler.get_periods_all(df_with_country)

    seasons_found = df_final["season"].ne("").sum()
    metadata["recipes"]["seasons_found"] = int(seasons_found)
    logger.info(
        f"  Found season for {seasons_found:,} recipes "
        f"({100 * seasons_found / len(df):.1f}%) "
        f"in {format_duration(time.time() - step_start)}"
    )

    # Step 4: Export to Parquet
    logger.info("Step 4/4: Exporting to Parquet...")
    step_start = time.time()

    full_path = output_dir / RECIPES_PARQUET
    df_final.to_parquet(full_path, index=False, compression="snappy")

    full_size = full_path.stat().st_size
    metadata["recipes"]["output_file"] = str(full_path.name)
    metadata["recipes"]["output_size_bytes"] = full_size
    metadata["recipes"]["checksum_sha256"] = compute_sha256(full_path)
    metadata["recipes"]["final_rows"] = len(df_final)

    logger.info(
        f"  Exported full dataset to {full_path.name} ({format_size(full_size)}) "
        f"in {format_duration(time.time() - step_start)}"
    )

    # Also create a sampled, lightweight version for fast evaluation / downloads
    if 0 < sample_frac < 1.0:
        sample_step_start = time.time()
        n_sample = max(1, int(len(df_final) * sample_frac))
        logger.info(
            f"Creating sampled recipes dataset ({sample_frac:.0%}, ~{n_sample:,} rows)..."
        )

        df_sample = df_final.sample(frac=sample_frac, random_state=42)
        sample_path = output_dir / RECIPES_SAMPLE_PARQUET
        df_sample.to_parquet(sample_path, index=False, compression="snappy")

        sample_size = sample_path.stat().st_size
        metadata["recipes_sample"]["output_file"] = str(sample_path.name)
        metadata["recipes_sample"]["output_size_bytes"] = sample_size
        metadata["recipes_sample"]["checksum_sha256"] = compute_sha256(sample_path)
        metadata["recipes_sample"]["final_rows"] = len(df_sample)

        logger.info(
            f"  Exported sample dataset to {sample_path.name} "
            f"({format_size(sample_size)}) in {format_duration(time.time() - sample_step_start)}"
        )

    total_time = time.time() - start_time
    metadata["recipes"]["processing_time_seconds"] = round(total_time, 2)
    logger.info(f"Recipes preprocessing complete in {format_duration(total_time)}")

    return df_final, metadata


def preprocess_interactions(
    input_dir: Path,
    output_dir: Path,
    sample_frac: float = 0.2,
) -> tuple[pd.DataFrame, dict]:
    """Preprocess interactions dataset.

    Args:
        input_dir: Directory containing raw CSV files.
        output_dir: Directory for output files.

    Returns:
        Tuple of (preprocessed DataFrame, metadata dict).
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING INTERACTIONS DATASET")
    logger.info("=" * 60)

    start_time = time.time()
    metadata = {"interactions": {}, "interactions_sample": {}}

    # Step 1: Load and preprocess
    logger.info("Step 1/2: Loading and preprocessing...")
    step_start = time.time()

    interactions_ds = InteractionsDataset(data_dir=input_dir)
    df = interactions_ds.load(preprocess=True)

    metadata["interactions"]["raw_rows"] = len(df)
    metadata["interactions"]["columns"] = list(df.columns)
    logger.info(
        f"  Loaded {len(df):,} interactions in {format_duration(time.time() - step_start)}"
    )

    # Step 2: Export to Parquet
    logger.info("Step 2/2: Exporting to Parquet...")
    step_start = time.time()

    full_path = output_dir / INTERACTIONS_PARQUET
    df.to_parquet(full_path, index=False, compression="snappy")

    full_size = full_path.stat().st_size
    metadata["interactions"]["output_file"] = str(full_path.name)
    metadata["interactions"]["output_size_bytes"] = full_size
    metadata["interactions"]["checksum_sha256"] = compute_sha256(full_path)
    metadata["interactions"]["final_rows"] = len(df)

    logger.info(
        f"  Exported full dataset to {full_path.name} ({format_size(full_size)}) "
        f"in {format_duration(time.time() - step_start)}"
    )

    # Also create a sampled, lightweight version for fast evaluation / downloads
    if 0 < sample_frac < 1.0:
        sample_step_start = time.time()
        n_sample = max(1, int(len(df) * sample_frac))
        logger.info(
            f"Creating sampled interactions dataset ({sample_frac:.0%}, ~{n_sample:,} rows)..."
        )

        df_sample = df.sample(frac=sample_frac, random_state=42)
        sample_path = output_dir / INTERACTIONS_SAMPLE_PARQUET
        df_sample.to_parquet(sample_path, index=False, compression="snappy")

        sample_size = sample_path.stat().st_size
        metadata["interactions_sample"]["output_file"] = str(sample_path.name)
        metadata["interactions_sample"]["output_size_bytes"] = sample_size
        metadata["interactions_sample"]["checksum_sha256"] = compute_sha256(sample_path)
        metadata["interactions_sample"]["final_rows"] = len(df_sample)

        logger.info(
            f"  Exported sample dataset to {sample_path.name} "
            f"({format_size(sample_size)}) in {format_duration(time.time() - sample_step_start)}"
        )

    total_time = time.time() - start_time
    metadata["interactions"]["processing_time_seconds"] = round(total_time, 2)
    logger.info(f"Interactions preprocessing complete in {format_duration(total_time)}")

    return df, metadata


def compute_signatures(
    df_recipes: pd.DataFrame,
    output_dir: Path,
) -> dict:
    """Pre-compute TF-IDF signatures for countries and seasons.

    Args:
        df_recipes: Preprocessed recipes DataFrame with country/season columns.
        output_dir: Directory for output files.

    Returns:
        Metadata dict with signature information.
    """
    logger.info("=" * 60)
    logger.info("COMPUTING TF-IDF SIGNATURES")
    logger.info("=" * 60)

    start_time = time.time()
    metadata = {"signatures": {}}

    # Filter to recipes with country/season info
    df_with_country = df_recipes[df_recipes["country"].ne("")]
    df_with_season = df_recipes[df_recipes["season"].ne("")]

    # Country signatures
    if len(df_with_country) > 0:
        logger.info("Computing country signatures...")
        step_start = time.time()

        try:
            signatures_tfidf, signatures_tf = RecipesEDAService.get_signatures_countries(
                df_with_country, top_n=50
            )

            # Save signatures
            sig_path = output_dir / "signatures_country.json"
            with open(sig_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"tfidf": signatures_tfidf, "tf": signatures_tf},
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            metadata["signatures"]["countries"] = len(signatures_tfidf)
            metadata["signatures"]["country_file"] = str(sig_path.name)
            logger.info(
                f"  Computed signatures for {len(signatures_tfidf)} countries "
                f"in {format_duration(time.time() - step_start)}"
            )
        except Exception as e:
            logger.error(f"  Failed to compute country signatures: {e}")
            metadata["signatures"]["country_error"] = str(e)

    # Season signatures
    if len(df_with_season) > 0:
        logger.info("Computing season signatures...")
        step_start = time.time()

        try:
            signatures_tfidf, signatures_tf = RecipesEDAService.get_signatures_seasons(
                df_with_season, top_n=50
            )

            # Save signatures
            sig_path = output_dir / "signatures_season.json"
            with open(sig_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"tfidf": signatures_tfidf, "tf": signatures_tf},
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            metadata["signatures"]["seasons"] = len(signatures_tfidf)
            metadata["signatures"]["season_file"] = str(sig_path.name)
            logger.info(
                f"  Computed signatures for {len(signatures_tfidf)} seasons "
                f"in {format_duration(time.time() - step_start)}"
            )
        except Exception as e:
            logger.error(f"  Failed to compute season signatures: {e}")
            metadata["signatures"]["season_error"] = str(e)

    total_time = time.time() - start_time
    metadata["signatures"]["processing_time_seconds"] = round(total_time, 2)
    logger.info(f"Signature computation complete in {format_duration(total_time)}")

    return metadata


def write_checksums(output_dir: Path, metadata: dict) -> None:
    """Write checksums file for verification.

    Args:
        output_dir: Directory containing output files.
        metadata: Metadata dict with checksum information.
    """
    checksums_path = output_dir / "checksums.sha256"

    with open(checksums_path, "w", encoding="utf-8") as f:
        # Full datasets
        if "recipes" in metadata and "checksum_sha256" in metadata["recipes"]:
            f.write(
                f"{metadata['recipes']['checksum_sha256']}  "
                f"{metadata['recipes']['output_file']}\n"
            )
        if "interactions" in metadata and "checksum_sha256" in metadata["interactions"]:
            f.write(
                f"{metadata['interactions']['checksum_sha256']}  "
                f"{metadata['interactions']['output_file']}\n"
            )

        # Sampled datasets
        if "recipes_sample" in metadata and "checksum_sha256" in metadata["recipes_sample"]:
            f.write(
                f"{metadata['recipes_sample']['checksum_sha256']}  "
                f"{metadata['recipes_sample']['output_file']}\n"
            )
        if "interactions_sample" in metadata and "checksum_sha256" in metadata["interactions_sample"]:
            f.write(
                f"{metadata['interactions_sample']['checksum_sha256']}  "
                f"{metadata['interactions_sample']['output_file']}\n"
            )

    logger.info(f"Wrote checksums to {checksums_path}")


def main() -> int:
    """Main entry point for preprocessing script."""
    parser = argparse.ArgumentParser(
        description="Preprocess Food.com data for production deployment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Use default directories
    python scripts/prepare_data.py

    # Specify input/output directories
    python scripts/prepare_data.py --input-dir ./raw_data --output-dir ./processed

After running, upload the output files to a GitHub Release:
    - recipes.parquet
    - interactions.parquet
    - checksums.sha256
    - signatures_country.json (optional)
    - signatures_season.json (optional)
        """,
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory containing raw CSV files (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory for output files (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--countries-file",
        type=Path,
        default=DATA_DIR / "countries.json",
        help="Path to countries.json reference file",
    )
    parser.add_argument(
        "--skip-signatures",
        action="store_true",
        help="Skip computing TF-IDF signatures (faster)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.input_dir.exists():
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return 1

    raw_recipes = args.input_dir / "RAW_recipes.csv"
    raw_interactions = args.input_dir / "RAW_interactions.csv"

    if not raw_recipes.exists():
        logger.error(f"Recipes file not found: {raw_recipes}")
        return 1

    if not raw_interactions.exists():
        logger.error(f"Interactions file not found: {raw_interactions}")
        return 1

    if not args.countries_file.exists():
        logger.error(f"Countries file not found: {args.countries_file}")
        return 1

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("MANGETAMAIN DATA PREPROCESSING")
    logger.info("=" * 60)
    logger.info(f"Input directory:  {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("")

    total_start = time.time()
    all_metadata = {}

    try:
        # Preprocess recipes (full + sample)
        df_recipes, recipes_meta = preprocess_recipes(
            args.input_dir,
            args.output_dir,
            args.countries_file,
        )
        all_metadata.update(recipes_meta)
        print()

        # Preprocess interactions (full + sample)
        _, interactions_meta = preprocess_interactions(
            args.input_dir,
            args.output_dir,
        )
        all_metadata.update(interactions_meta)
        print()

        # Compute signatures
        if not args.skip_signatures:
            sig_meta = compute_signatures(df_recipes, args.output_dir)
            all_metadata.update(sig_meta)
            print()

        # Write checksums
        write_checksums(args.output_dir, all_metadata)

        # Write metadata
        metadata_path = args.output_dir / "preprocessing_metadata.json"
        all_metadata["total_processing_time_seconds"] = round(
            time.time() - total_start, 2
        )
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(all_metadata, f, indent=2, default=str)

        logger.info("=" * 60)
        logger.info("PREPROCESSING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total time: {format_duration(time.time() - total_start)}")
        logger.info("")
        logger.info("Output files:")
        for f in args.output_dir.glob("*.parquet"):
            logger.info(f"  - {f.name} ({format_size(f.stat().st_size)})")
        logger.info("")
        logger.info("Next steps:")
        logger.info("  1. Create a GitHub Release (e.g., 'v1.0-data')")
        logger.info("  2. Upload the Parquet files to the release")
        logger.info("  3. Update GITHUB_RELEASE_BASE_URL in config.py")
        logger.info("")

        return 0

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
