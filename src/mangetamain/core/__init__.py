"""Core module for mangetamain application.

This module provides the core functionality including:
- Dataset loaders and managers
- Data download utilities
- EDA services
- Clustering algorithms
- Handler services
"""

from mangetamain.core.data_loader import (
    DataManager,
    DownloadProgress,
    download_file,
    download_from_github_release,
    ensure_data_available,
)
from mangetamain.core.dataset import RecipesDataset, InteractionsDataset

__all__ = [
    "DataManager",
    "DownloadProgress",
    "download_file",
    "download_from_github_release",
    "ensure_data_available",
    "RecipesDataset",
    "InteractionsDataset",
]
