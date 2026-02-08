"""Configuration constants for mangetamain.

This module defines paths, URLs, and version information used throughout
the application. Modify GITHUB_RELEASE_BASE_URL after creating a release.
"""
from pathlib import Path

# -----------------------------------------------------------------------------
# Version Information
# -----------------------------------------------------------------------------
__version__ = "1.0.0"
DATA_VERSION = "v1.0-data"

# -----------------------------------------------------------------------------
# Project Paths
# -----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
LOGS_DIR = ROOT_DIR / "logs"
ASSETS_DIR = ROOT_DIR / "assets"

# -----------------------------------------------------------------------------
# Data File Names
# -----------------------------------------------------------------------------
RECIPES_CSV = "RAW_recipes.csv"
INTERACTIONS_CSV = "RAW_interactions.csv"

RECIPES_PARQUET = "recipes.parquet"
INTERACTIONS_PARQUET = "interactions.parquet"

SIGNATURES_COUNTRY_FILE = "signatures_country.json"
SIGNATURES_SEASON_FILE = "signatures_season.json"

DB_NAME = "mangetamain_db"
COUNTRIES_FILE = "countries.json"

# -----------------------------------------------------------------------------
# GitHub Release Configuration
# -----------------------------------------------------------------------------
# Repository information
GITHUB_OWNER = "Vlod08"
GITHUB_REPO = "mangetamain"

# After creating a GitHub Release, update this URL.
# Format: https://github.com/{owner}/{repo}/releases/download/{tag}
# Example: https://github.com/Vlod08/mangetamain/releases/download/v1.0-data
GITHUB_RELEASE_BASE_URL = (
    f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/releases/download/{DATA_VERSION}"
)

# Alternative data sources (fallback order)
KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "shuyangli94/food-com-recipes-and-user-interactions"
)

# -----------------------------------------------------------------------------
# Data File Checksums (SHA256)
# -----------------------------------------------------------------------------
# Update these after running scripts/prepare_data.py
# Format: {"filename": "sha256_hash"}
DATA_CHECKSUMS = {
    RECIPES_PARQUET: "187a287df5752994818493f1d86cb8dd169c0bc1328798f98eaebe94b6d96606",
    INTERACTIONS_PARQUET: "fc2f1c37df73ba5c9d944fba69f909b3c5e5d9676da0dfb9f51f9d1f0ccb5fbf",
}
