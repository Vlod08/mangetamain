"""Mangetamain Streamlit Application Entry Point.

This module serves as the main entry point for the mangetamain Streamlit
application. It handles:
- Data availability checks and automatic downloads
- Page navigation setup
- Application initialization and logging

Usage:
    streamlit run src/mangetamain/main.py
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st
from streamlit_lottie import st_lottie

from mangetamain.config import DATA_DIR, ROOT_DIR
from mangetamain.core.app_logging import get_logger, setup_logging
from mangetamain.core.data_loader import (
    DataNotAvailableError,
    ensure_data_available,
)
from mangetamain.core.dataset import (
    DatasetLoaderThread,
    InteractionsDataset,
    RecipesDataset,
)
from mangetamain.core.utils.utils import load_lottie


# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------


def create_navigation() -> st.navigation:
    """Create and return the application navigation structure.

    Returns:
        Streamlit navigation object with all configured pages.
    """
    pages_dir = ROOT_DIR / "src" / "mangetamain" / "app" / "pages"

    # Define all application pages
    index_page = st.Page(
        pages_dir / "index_page.py",
        title="Index & Guide",
        icon="📚",
        url_path="/index",
    )
    home_page = st.Page(
        pages_dir / "home_page.py",
        title="Home",
        icon="🏠",
        url_path="",
        default=True,
    )
    recipes_explorer = st.Page(
        pages_dir / "recipes" / "recipes_explorer_page.py",
        title="Recipes Explorer",
        url_path="/recipes",
        icon="📖",
    )
    interactions_explorer = st.Page(
        pages_dir / "interactions" / "interactions_explorer_page.py",
        title="Interactions Explorer",
        url_path="/interactions",
        icon="🔍",
    )
    country_season = st.Page(
        pages_dir / "recipes" / "country_season_page.py",
        title="Country & Season",
        url_path="/recipes_country_season",
        icon="🌍",
    )
    clustering = st.Page(
        pages_dir / "recipes" / "clustering_page.py",
        title="Clustering",
        url_path="/recipes_clustering",
        icon="🧑‍🤝‍🧑",
    )
    interactions_analysis = st.Page(
        pages_dir / "interactions" / "interactions_analysis_page.py",
        title="Interactions Analysis",
        url_path="/interactions_analysis",
        icon="📊",
    )
    admin_page = st.Page(
        pages_dir / "admin_page.py",
        title="Admin",
        url_path="/admin",
        icon="🛠️",
    )
    about_page = st.Page(
        pages_dir / "about_page.py",
        title="About",
        url_path="/about",
        icon="ℹ️",
    )

    # Organize pages into navigation groups
    navigation = st.navigation(
        {
            "Main Menu": [home_page, index_page, admin_page, about_page],
            "Recipes": [recipes_explorer, country_season, clustering],
            "Interactions": [interactions_explorer, interactions_analysis],
        },
        position="top",
        expanded=False,
    )

    return navigation


# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------


def _is_dataset_loaded(name: str) -> bool:
    """Check if a dataset is already loaded in session state.

    Args:
        name: Dataset name ('recipes' or 'interactions').

    Returns:
        True if dataset is loaded and non-empty.
    """
    return (
        name in st.session_state
        and st.session_state[name] is not None
        and not st.session_state[name].empty
    )


def _get_required_datasets(page_url: str) -> list[str]:
    """Determine which datasets are needed for a given page.

    Args:
        page_url: The URL path of the current page.

    Returns:
        List of dataset names required ('recipes', 'interactions', or both).
    """
    if "recipes" in page_url.lower():
        return ["recipes"]
    elif "interactions" in page_url.lower():
        return ["interactions"]
    else:
        # Home page and others need both datasets
        return ["recipes", "interactions"]


def load_datasets_with_progress(
    datasets: list[str],
    data_dir: Path | None = None,
) -> None:
    """Load specified datasets with animated progress UI.

    Args:
        datasets: List of dataset names to load ('recipes', 'interactions').
        data_dir: Optional directory to load from. Defaults to DATA_DIR.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    logger = st.session_state.get("logger")

    # Skip if all requested datasets are already loaded
    datasets_to_load = [d for d in datasets if not _is_dataset_loaded(d)]
    if not datasets_to_load:
        return

    # Create UI placeholders
    header_placeholder = st.empty()
    lottie_placeholder = st.empty()
    progress_placeholder = st.empty()
    text_placeholder = st.empty()

    # Set header based on what we're loading
    if len(datasets_to_load) == 2:
        header_placeholder.header("📊 Loading Recipes & Interactions")
    elif "recipes" in datasets_to_load:
        header_placeholder.header("🍳 Loading Recipes Dataset")
    else:
        header_placeholder.header("💬 Loading Interactions Dataset")

    # Display loading animation
    try:
        lottie = load_lottie()
        with lottie_placeholder:
            st_lottie(lottie, height=200, speed=1, loop=True)
    except Exception:
        pass  # Lottie is optional

    # Initialize progress
    text_placeholder.text("Initializing data loading...")
    progress_bar = progress_placeholder.progress(0)

    # Create loader threads
    threads = []
    for dataset_name in datasets_to_load:
        if dataset_name == "recipes":
            loader = RecipesDataset(data_dir=data_dir)
        else:
            loader = InteractionsDataset(data_dir=data_dir)
        threads.append(DatasetLoaderThread(loader, label=dataset_name))

    # Start all threads
    for thread in threads:
        thread.start()
        if logger:
            logger.info(f"Started loading {thread.label} dataset")

    # Monitor progress
    thread_alive = [True] * len(threads)
    step_size = 100 // len(threads)

    while any(thread_alive):
        for i, thread in enumerate(threads):
            if thread_alive[i] and not thread.is_alive():
                # Store loaded data in session state
                st.session_state[thread.label] = thread.return_value
                if "issues" not in st.session_state:
                    st.session_state["issues"] = {}
                st.session_state["issues"][thread.label] = thread.issues

                thread_alive[i] = False
                completed = len(threads) - sum(thread_alive)
                progress_bar.progress(min(100, completed * step_size))
                text_placeholder.text(f"✓ {thread.label.capitalize()} loaded")

                if logger:
                    rows = (
                        len(thread.return_value)
                        if thread.return_value is not None
                        else 0
                    )
                    logger.info(f"Loaded {thread.label}: {rows:,} rows")

        time.sleep(0.3)

    # Wait for all threads to complete
    for thread in threads:
        thread.join()

    # Clean up loading UI
    header_placeholder.empty()
    lottie_placeholder.empty()
    progress_placeholder.empty()
    text_placeholder.empty()

    # Show success notification
    st.toast("Data loaded successfully!", icon="✅")

    # Update ready flag if we loaded everything
    if set(datasets_to_load) == {"recipes", "interactions"}:
        st.session_state["data_ready"] = True

    # Brief success message
    success_placeholder = st.empty()
    with success_placeholder:
        if len(datasets_to_load) == 2:
            st.success("All datasets loaded successfully!")
        else:
            st.success(f"{datasets_to_load[0].capitalize()} dataset loaded!")

    time.sleep(1.5)
    success_placeholder.empty()


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------


def initialize_session() -> None:
    """Initialize session state variables and logging."""
    if "logger" not in st.session_state:
        setup_logging()
        st.session_state["logger"] = get_logger("mangetamain.main")
        st.session_state["logger"].info("=" * 50)
        st.session_state["logger"].info("Application started")
    else:
        st.session_state["logger"].debug("Page rerun")

    # Initialize issues dict if not present
    if "issues" not in st.session_state:
        st.session_state["issues"] = {}


def app() -> None:
    """Main application entry point."""
    logger = st.session_state.get("logger")

    # Create navigation
    navigation = create_navigation()

    # Fast path: if data is already loaded, just run the page
    if st.session_state.get("data_ready", False):
        navigation.run()
        return

    # Ensure data files are available (downloads from GitHub Release if needed)
    try:
        ensure_data_available(DATA_DIR)
    except DataNotAvailableError as e:
        if logger:
            logger.error(f"Failed to obtain data: {e}")
        st.error(
            "❌ **Data Unavailable**\n\n"
            "Could not download or locate the required data files. "
            "Please check your internet connection and try again.\n\n"
            "If the problem persists, you can download the data manually from:\n"
            "https://github.com/Vlod08/mangetamain/releases"
        )
        st.stop()

    # Determine which datasets are needed for the current page
    required_datasets = _get_required_datasets(navigation.url_path)

    # Load required datasets
    load_datasets_with_progress(required_datasets, DATA_DIR)

    # Run the current page
    navigation.run()


# -----------------------------------------------------------------------------
# Entry Point
# -----------------------------------------------------------------------------


if __name__ == "__main__":
    initialize_session()
    app()
