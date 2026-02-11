"""Data loading utilities for mangetamain.

This module handles downloading, caching, and loading datasets from various
sources including GitHub Releases, local files, and fallback to Kaggle.
Designed for deployment scenarios where end-users don't have pre-existing data.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
import streamlit as st
from streamlit_lottie import st_lottie

from mangetamain.config import (
    DATA_CHECKSUMS,
    DATA_DIR,
    GITHUB_RELEASE_BASE_URL,
    INTERACTIONS_PARQUET,
    INTERACTIONS_SAMPLE_PARQUET,
    RECIPES_PARQUET,
    RECIPES_SAMPLE_PARQUET,
)
from mangetamain.core.app_logging import get_logger
from mangetamain.core.utils.utils import load_lottie

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Expected file sizes for progress estimation (approximate, in bytes)
EXPECTED_SIZES = {
    # Full datasets
    RECIPES_PARQUET: 110 * 1024 * 1024,  # ~110 MB
    INTERACTIONS_PARQUET: 190 * 1024 * 1024,  # ~190 MB
    # Sampled datasets (lighter)
    RECIPES_SAMPLE_PARQUET: 25 * 1024 * 1024,  # ~25 MB
    INTERACTIONS_SAMPLE_PARQUET: 40 * 1024 * 1024,  # ~40 MB
}

# Chunk size for streaming downloads
DOWNLOAD_CHUNK_SIZE = 8192

# Number of retry attempts for failed downloads
MAX_RETRIES = 3


# -----------------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------------


class DataDownloadError(Exception):
    """Raised when data download fails after all retries."""

    pass


class ChecksumMismatchError(Exception):
    """Raised when downloaded file checksum doesn't match expected value."""

    pass


class DataNotAvailableError(Exception):
    """Raised when required data cannot be loaded from any source."""

    pass


# -----------------------------------------------------------------------------
# Download Progress Tracking
# -----------------------------------------------------------------------------


@dataclass
class DownloadProgress:
    """Tracks download progress for UI updates."""

    filename: str
    total_bytes: int
    downloaded_bytes: int = 0
    status: str = "pending"

    @property
    def percent(self) -> float:
        """Return download progress as percentage (0-100)."""
        if self.total_bytes <= 0:
            return 0.0
        return min(100.0, (self.downloaded_bytes / self.total_bytes) * 100)

    @property
    def downloaded_mb(self) -> float:
        """Return downloaded size in megabytes."""
        return self.downloaded_bytes / (1024 * 1024)

    @property
    def total_mb(self) -> float:
        """Return total size in megabytes."""
        return self.total_bytes / (1024 * 1024)


# -----------------------------------------------------------------------------
# Checksum Utilities
# -----------------------------------------------------------------------------


def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 checksum of a file.

    Args:
        filepath: Path to the file.

    Returns:
        Hexadecimal SHA256 hash string.
    """
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(DOWNLOAD_CHUNK_SIZE), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def verify_checksum(filepath: Path, expected_checksum: str) -> bool:
    """Verify file checksum matches expected value.

    Args:
        filepath: Path to the file to verify.
        expected_checksum: Expected SHA256 hash (hex string).

    Returns:
        True if checksum matches, False otherwise.
    """
    if not expected_checksum:
        logger.warning(
            f"No checksum provided for {filepath.name}, skipping verification"
        )
        return True

    actual = compute_sha256(filepath)
    matches = actual.lower() == expected_checksum.lower()

    if not matches:
        logger.error(
            f"Checksum mismatch for {filepath.name}: "
            f"expected {expected_checksum[:16]}..., got {actual[:16]}..."
        )

    return matches


# -----------------------------------------------------------------------------
# Download Functions
# -----------------------------------------------------------------------------


def download_file(
    url: str,
    dest_path: Path,
    progress_callback: Callable[[DownloadProgress], None] | None = None,
    expected_checksum: str | None = None,
) -> Path:
    """Download a file from URL with progress tracking and retry logic.

    Args:
        url: URL to download from.
        dest_path: Destination path for the downloaded file.
        progress_callback: Optional callback for progress updates.
        expected_checksum: Optional SHA256 checksum for verification.

    Returns:
        Path to the downloaded file.

    Raises:
        DataDownloadError: If download fails after all retries.
        ChecksumMismatchError: If checksum verification fails.
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"Download attempt {attempt}/{MAX_RETRIES}: {url}")

            # Use a temporary file to avoid partial downloads
            with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tmp_file:
                tmp_path = Path(tmp_file.name)

            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()

            # Get total size from headers or estimate
            total_size = int(response.headers.get("content-length", 0))
            if total_size == 0:
                total_size = EXPECTED_SIZES.get(dest_path.name, 50 * 1024 * 1024)

            progress = DownloadProgress(
                filename=dest_path.name,
                total_bytes=total_size,
                status="downloading",
            )

            with open(tmp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
                        progress.downloaded_bytes += len(chunk)
                        if progress_callback:
                            progress_callback(progress)

            # Verify checksum if provided
            if expected_checksum:
                progress.status = "verifying"
                if progress_callback:
                    progress_callback(progress)

                if not verify_checksum(tmp_path, expected_checksum):
                    tmp_path.unlink(missing_ok=True)
                    raise ChecksumMismatchError(
                        f"Checksum verification failed for {dest_path.name}"
                    )

            # Move to final destination
            shutil.move(str(tmp_path), str(dest_path))
            progress.status = "complete"
            if progress_callback:
                progress_callback(progress)

            logger.info(f"Successfully downloaded {dest_path.name}")
            return dest_path

        except requests.RequestException as e:
            last_error = e
            logger.warning(f"Download attempt {attempt} failed: {e}")
            if attempt < MAX_RETRIES:
                continue

        except ChecksumMismatchError:
            raise

        except Exception as e:
            last_error = e
            logger.error(f"Unexpected error during download: {e}")
            if attempt < MAX_RETRIES:
                continue

    raise DataDownloadError(
        f"Failed to download {url} after {MAX_RETRIES} attempts: {last_error}"
    )


def download_from_github_release(
    filename: str,
    dest_dir: Path | None = None,
    progress_callback: Callable[[DownloadProgress], None] | None = None,
    checksum: str | None = None,
) -> Path:
    """Download a data file from the GitHub Release.

    Args:
        filename: Name of the file to download (e.g., 'recipes.parquet').
        dest_dir: Destination directory. Defaults to DATA_DIR.
        progress_callback: Optional callback for progress updates.
        checksum: Optional SHA256 checksum for verification.

    Returns:
        Path to the downloaded file.

    Raises:
        DataDownloadError: If download fails.
    """
    if dest_dir is None:
        dest_dir = DATA_DIR

    dest_dir = Path(dest_dir)
    dest_path = dest_dir / filename
    url = f"{GITHUB_RELEASE_BASE_URL}/{filename}"

    logger.info(f"Downloading {filename} from GitHub Release...")
    return download_file(url, dest_path, progress_callback, checksum)


# -----------------------------------------------------------------------------
# Data Availability Checks
# -----------------------------------------------------------------------------


def check_local_data(data_dir: Path | None = None) -> dict[str, bool]:
    """Check which data files are available locally.

    Args:
        data_dir: Directory to check. Defaults to DATA_DIR.

    Returns:
        Dictionary mapping filenames to availability status.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    data_dir = Path(data_dir)

    return {
        # A dataset is considered "parquet-available" if either the full or
        # the sampled variant is present locally.
        "recipes_parquet": (
            (data_dir / RECIPES_PARQUET).exists()
            or (data_dir / RECIPES_SAMPLE_PARQUET).exists()
        ),
        "interactions_parquet": (
            (data_dir / INTERACTIONS_PARQUET).exists()
            or (data_dir / INTERACTIONS_SAMPLE_PARQUET).exists()
        ),
        "recipes_csv": (data_dir / "RAW_recipes.csv").exists(),
        "interactions_csv": (data_dir / "RAW_interactions.csv").exists(),
    }


def get_best_data_source(data_dir: Path | None = None) -> dict[str, str]:
    """Determine the best available data source for each dataset.

    Preference order: Parquet > CSV > Download required

    Args:
        data_dir: Directory to check. Defaults to DATA_DIR.

    Returns:
        Dictionary with 'recipes' and 'interactions' keys,
        values are 'parquet', 'csv', or 'download'.
    """
    availability = check_local_data(data_dir)

    sources = {}

    # Recipes
    if availability["recipes_parquet"]:
        sources["recipes"] = "parquet"
    elif availability["recipes_csv"]:
        sources["recipes"] = "csv"
    else:
        sources["recipes"] = "download"

    # Interactions
    if availability["interactions_parquet"]:
        sources["interactions"] = "parquet"
    elif availability["interactions_csv"]:
        sources["interactions"] = "csv"
    else:
        sources["interactions"] = "download"

    return sources


# -----------------------------------------------------------------------------
# Streamlit Integration
# -----------------------------------------------------------------------------


def ensure_data_available(data_dir: Path | None = None) -> dict[str, Path]:
    """Ensure all required data files are available, downloading if necessary.

    Displays Streamlit progress UI during downloads.

    Args:
        data_dir: Directory for data files. Defaults to DATA_DIR.

    Returns:
        Dictionary mapping dataset names to their file paths.

    Raises:
        DataNotAvailableError: If data cannot be obtained.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    sources = get_best_data_source(data_dir)
    paths = {}

    files_to_download = []

    # Check what needs downloading
    if sources["recipes"] == "download":
        # Download the lighter sampled dataset by default for a faster first run
        files_to_download.append(("recipes", RECIPES_SAMPLE_PARQUET))
    elif sources["recipes"] == "parquet":
        paths["recipes"] = data_dir / RECIPES_PARQUET
    else:
        paths["recipes"] = data_dir / "RAW_recipes.csv"

    if sources["interactions"] == "download":
        # Download the lighter sampled dataset by default for a faster first run
        files_to_download.append(("interactions", INTERACTIONS_SAMPLE_PARQUET))
    elif sources["interactions"] == "parquet":
        paths["interactions"] = data_dir / INTERACTIONS_PARQUET
    else:
        paths["interactions"] = data_dir / "RAW_interactions.csv"

    # Download missing files
    if files_to_download:
        st.info(
            "📦 Data files not found locally. Downloading from GitHub Release...\n\n"
            "This only happens once. Files will be cached for future runs."
        )

        # Show the same Lottie animation used during data loading
        # while we fetch the parquet files from GitHub Releases.
        lottie_placeholder = st.empty()
        try:
            lottie = load_lottie()
            with lottie_placeholder:
                st_lottie(lottie, height=200, speed=1, loop=True)
        except Exception:
            # Animation is optional; fall back silently if anything goes wrong.
            pass

        for dataset_name, filename in files_to_download:
            _download_with_streamlit_progress(filename, data_dir)
            paths[dataset_name] = data_dir / filename

        # Remove the animation once everything is downloaded
        lottie_placeholder.empty()

        st.success("✅ All data files downloaded successfully!")

    return paths


def _download_with_streamlit_progress(filename: str, dest_dir: Path) -> None:
    """Download a file with Streamlit progress bar.

    Args:
        filename: Name of the file to download.
        dest_dir: Destination directory.
    """
    progress_bar = st.progress(0, text=f"Downloading {filename}...")
    status_text = st.empty()

    def update_progress(progress: DownloadProgress) -> None:
        pct = progress.percent / 100
        if progress.status == "downloading":
            status_text.text(
                f"⬇️ {progress.filename}: "
                f"{progress.downloaded_mb:.1f} / {progress.total_mb:.1f} MB "
                f"({progress.percent:.0f}%)"
            )
        elif progress.status == "verifying":
            status_text.text(f"🔍 Verifying {progress.filename}...")
        elif progress.status == "complete":
            status_text.text(f"✅ {progress.filename} complete!")

        progress_bar.progress(min(1.0, pct))

    try:
        download_from_github_release(
            filename=filename,
            dest_dir=dest_dir,
            progress_callback=update_progress,
            checksum=DATA_CHECKSUMS.get(filename),
        )
    except DataDownloadError as e:
        progress_bar.empty()
        status_text.empty()
        st.error(
            f"❌ Failed to download {filename}.\n\n"
            f"Error: {e}\n\n"
            "Please check your internet connection and try again, "
            "or download the data manually from the GitHub repository."
        )
        raise DataNotAvailableError(f"Could not download {filename}") from e
    finally:
        # Clean up progress indicators after a short delay
        import time

        time.sleep(0.5)
        progress_bar.empty()
        status_text.empty()


# -----------------------------------------------------------------------------
# High-Level Data Loading
# -----------------------------------------------------------------------------


@dataclass
class DataManager:
    """Manages data loading and caching for the application.

    Provides a unified interface for loading datasets from various sources
    with automatic fallback handling.
    """

    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    _recipes_df: pd.DataFrame | None = field(default=None, repr=False)
    _interactions_df: pd.DataFrame | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Initialize the data manager."""
        self.data_dir = Path(self.data_dir)
        self.logger = get_logger(self.__class__.__name__)

    @property
    def recipes(self) -> pd.DataFrame:
        """Get the recipes DataFrame, loading if necessary."""
        if self._recipes_df is None:
            self._recipes_df = self.load_recipes()
        return self._recipes_df

    @property
    def interactions(self) -> pd.DataFrame:
        """Get the interactions DataFrame, loading if necessary."""
        if self._interactions_df is None:
            self._interactions_df = self.load_interactions()
        return self._interactions_df

    def load_recipes(self) -> pd.DataFrame:
        """Load the recipes dataset.

        Returns:
            Recipes DataFrame.

        Raises:
            DataNotAvailableError: If data cannot be loaded.
        """
        paths = ensure_data_available(self.data_dir)
        path = paths["recipes"]

        self.logger.info(f"Loading recipes from {path}")

        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        else:
            return pd.read_csv(path)

    def load_interactions(self) -> pd.DataFrame:
        """Load the interactions dataset.

        Returns:
            Interactions DataFrame.

        Raises:
            DataNotAvailableError: If data cannot be loaded.
        """
        paths = ensure_data_available(self.data_dir)
        path = paths["interactions"]

        self.logger.info(f"Loading interactions from {path}")

        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        else:
            return pd.read_csv(path)

    def clear_cache(self) -> None:
        """Clear cached DataFrames."""
        self._recipes_df = None
        self._interactions_df = None
        self.logger.info("Data cache cleared")
