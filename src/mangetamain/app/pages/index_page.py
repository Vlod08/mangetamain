# app/pages/index_page.py
from __future__ import annotations

import streamlit as st

from mangetamain.app.app_utils.ui import use_global_ui


def app() -> None:
    use_global_ui(
        page_title="Mangetamain — Index & Guide",
        subtitle="Where to find each analysis, plot and tool",
        logo="assets/mangetamain-logo.jpg",
        logo_size_px=90,
        round_logo=True,
        wide=True,
    )

    st.markdown(
        """
        This page is a **guide to the app**, similar to the index of a book.
        It lists the main sections, the questions they answer, and where to
        find specific plots and tools.

        Use it as a quick reference when exploring or evaluating the project.
        """
    )

    st.divider()

    # ---------------------- Home ----------------------
    st.header("🏠 Home")
    st.markdown(
        """
        **Path**: Main menu → *Home*  

        **Purpose**  

        - Introduces the project context and goals.
        - Loads both datasets once per session with a Lottie progress animation.
        - Provides quick links to recipes and interactions sections.

        **Key elements**  

        - Project overview and methodology.
        - Entry point to all other analyses.
        """
    )
    st.page_link(
        "app/pages/home_page.py",
        label="Open Home page",
        icon="🏠",
    )

    st.divider()

    # ---------------------- Recipes Explorer ----------------------
    st.header("🍳 Recipes Explorer")
    st.markdown(
        """
        **Path**: Main menu → Recipes → *Recipes Explorer*  

        **Questions addressed**  

        - What is the distribution of **preparation time** and **number of steps**?
        - How many recipes are there over time? Which **years** are most active?
        - Which **ingredients** are the most common?
        - Are there typical patterns between **minutes**, **steps** and
          number of **ingredients**?

        **Main tools & plots**  

        - Sidebar filters on minutes and steps (with KDE plots).
        - Quality tab: schema, missing values, duplicates, descriptive stats,
          and global completeness KPIs.
        - Exploration tab:
          - Histograms of minutes and steps.
          - Line chart: recipes by year.
          - Top-ingredients bar chart.
          - Scatter: minutes vs number of steps.
          - Distribution of number of ingredients.
        - Table tab: preview and CSV export of the filtered recipes.
        """
    )
    st.page_link(
        "app/pages/recipes/recipes_explorer_page.py",
        label="Open Recipes Explorer",
        icon="📖",
    )

    st.divider()

    # ---------------------- Country & Season ----------------------
    st.header("🌍 Country & Seasonality")
    st.markdown(
        """
        **Path**: Main menu → Recipes → *Country & Season*  

        **Questions addressed**  

        - What are the **culinary signatures** (distinctive ingredients) by
          **country** and by **season**?
        - How are recipes geographically distributed?
        - How are recipes distributed across **seasons**?

        **Main tools & plots**  

        - Interactive world/continent bubble map (clickable countries).
        - Country signature word clouds (TF–IDF).
        - TF vs TF–IDF scatter to see which ingredients are both frequent and
          specific to a country.
        - Seasonal signature word clouds.
        - Seasonal recipe distribution pie chart.
        """
    )
    st.page_link(
        "app/pages/recipes/country_season_page.py",
        label="Open Country & Season page",
        icon="🌍",
    )

    st.divider()

    # ---------------------- Clustering ----------------------
    st.header("🧩 Clustering & Similarity")
    st.markdown(
        """
        **Path**: Main menu → Recipes → *Clustering*  

        **Questions addressed**  

        - How can we group recipes into **textual clusters** (themes)?
        - Which recipes are most similar by **ingredients**?
        - Which recipes are similar by **time-related tags**?
        - Which recipes are similar in terms of **nutrition profiles**?

        **Main tools & plots**  

        - Text clustering (TF–IDF + KMeans) with 2‑D projection of clusters.
        - Top terms per cluster and per‑cluster summary stats
          (size, median minutes, mean rating).
        - Ingredient similarity: sample selector and table of nearest
          neighbours by ingredient overlap.
        - Time‑tag similarity: nearest neighbours based on time-related tags.
        - Nutrition similarity: nearest neighbours based on normalized
          nutrition columns.
        """
    )
    st.page_link(
        "app/pages/recipes/clustering_page.py",
        label="Open Clustering page",
        icon="🧪",
    )

    st.divider()

    # ---------------------- Interactions Explorer ----------------------
    st.header("💬 Interactions Explorer")
    st.markdown(
        """
        **Path**: Main menu → Interactions → *Interactions Explorer*  

        **Questions addressed**  

        - What is the distribution of **ratings** and **review lengths**?
        - How do **reviews** and **average rating** evolve over **time**?
        - Who are the **top users** and which are the most reviewed recipes?
        - How complete is the cleaned interactions dataset (NaNs, duplicates)?

        **Main tools & plots**  

        - Sidebar filters on rating, review length, and year.
        - Quality tab: schema, NaN overview, duplicates, descriptive stats,
          cardinalities, and global completeness KPIs.
        - Exploration tab:
          - Ratings and review-length histograms.
          - Monthly trend of volume and average rating, with yearly zoom.
          - Yearly volume and average rating view.
          - Aggregations by user and by recipe.
        - Table tab: preview and CSV export of filtered interactions.
        """
    )
    st.page_link(
        "app/pages/interactions/interactions_explorer_page.py",
        label="Open Interactions Explorer",
        icon="🔍",
    )

    st.divider()

    # ---------------------- Interactions Analysis ----------------------
    st.header("📊 Interactions — Advanced Analysis")
    st.markdown(
        """
        **Path**: Main menu → Interactions → *Interactions Analysis*  

        **Questions addressed**  

        - What are the **temporal dynamics** of reviews (trend, seasonality,
          anomalies, weekly/hourly patterns)?
        - How strong is **user rating bias** and how does it relate to review
          volume or review length?
        - Which tokens are most **overrepresented** in each rating bucket
          (text ↔ rating link)?

        **Main tools & plots**  

        - Time Series section:
          - Monthly series, rolling averages, YoY growth.
          - Seasonal decomposition (trend/seasonal/residual, if
            `statsmodels` is available).
          - Monthly anomaly detection (z-score based).
          - Weekday profile and hour×weekday heatmap.
          - User cohorts (first-interaction month vs age in months).
        - User Bias section:
          - Per-user statistics table.
          - Histogram of user mean ratings.
          - Scatter: review volume vs mean rating.
          - Scatter: rating vs review length (with optional trendline).
        - Text ↔ Rating section:
          - Distinctive tokens per rounded rating (log-frequency ratio).
          - Bar chart of top tokens by rating bucket.
        """
    )
    st.page_link(
        "app/pages/interactions/interactions_analysis_page.py",
        label="Open Interactions Analysis",
        icon="📊",
    )

    st.divider()

    # ---------------------- Admin & About ----------------------
    st.header("🛠️ Admin & ℹ️ About")
    st.markdown(
        """
        **Admin (logs & status)**  

        - Path: Main menu → *Admin*  
        - View and filter application logs (levels, search, tail of files).
        - Download or clear log files, write a test log entry.
        - Dataset status summary (whether recipes/interactions are loaded,
          and recorded data issues).

        **About (project & resources)**  

        - Path: Main menu → *About*  
        - Short description of the project and context.
        - Team members and contact details.
        - Links to repository, documentation, and Kaggle dataset.
        """
    )

    cols = st.columns(2)
    with cols[0]:
        st.page_link(
            "app/pages/admin_page.py",
            label="Open Admin page",
            icon="🛠️",
        )
    with cols[1]:
        st.page_link(
            "app/pages/about_page.py",
            label="Open About page",
            icon="ℹ️",
        )


if __name__ == "__main__":
    app()
