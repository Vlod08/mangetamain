# Dockerfile for mangetamain Streamlit app
# =============================================================================
# Multi-stage build for optimized production deployment
#
# Build options:
#   1. With bundled data (recommended for distribution):
#      docker build -t mangetamain:latest .
#
#   2. Without data (will download on first run):
#      docker build --build-arg INCLUDE_DATA=false -t mangetamain:lite .
#
# Run:
#   docker run --rm -p 8501:8501 mangetamain:latest
#   Access at http://localhost:8501
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: Builder - Install dependencies and prepare environment
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS builder

# Build arguments
ARG INCLUDE_DATA=true
ARG GITHUB_RELEASE_URL=https://github.com/Vlod08/mangetamain/releases/download/v1.0-data

WORKDIR /opt/mangetamain

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first (for better layer caching)
COPY pyproject.toml poetry.lock* ./

# Install Poetry and dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir "poetry==2.0.1" \
    && poetry config virtualenvs.create false \
    && poetry install --no-interaction --no-root --only main

# Download data files if INCLUDE_DATA is true
RUN mkdir -p /opt/mangetamain/data
COPY data/countries.json /opt/mangetamain/data/

# Copy local parquet files if they exist, otherwise download
COPY data/*.parquet* /opt/mangetamain/data/

# If no local parquet files found and INCLUDE_DATA=true, download from release
RUN if [ "$INCLUDE_DATA" = "true" ]; then \
        if [ ! -f /opt/mangetamain/data/recipes.parquet ]; then \
            echo "Downloading recipes.parquet from GitHub Release..." && \
            curl -L -o /opt/mangetamain/data/recipes.parquet \
                "${GITHUB_RELEASE_URL}/recipes.parquet" || \
            echo "Warning: Could not download recipes.parquet (will download at runtime)"; \
        fi && \
        if [ ! -f /opt/mangetamain/data/interactions.parquet ]; then \
            echo "Downloading interactions.parquet from GitHub Release..." && \
            curl -L -o /opt/mangetamain/data/interactions.parquet \
                "${GITHUB_RELEASE_URL}/interactions.parquet" || \
            echo "Warning: Could not download interactions.parquet (will download at runtime)"; \
        fi; \
    fi

# -----------------------------------------------------------------------------
# Stage 2: Production - Minimal runtime image
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS production

# Runtime environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /opt/mangetamain

# Create non-root user for security
RUN groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --shell /bin/bash --create-home appuser

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy data files from builder
COPY --from=builder /opt/mangetamain/data /opt/mangetamain/data

# Copy application source code
COPY --chown=appuser:appgroup . /opt/mangetamain/

# Create necessary directories with proper permissions
RUN mkdir -p /opt/mangetamain/logs \
    && chown -R appuser:appgroup /opt/mangetamain

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit app
CMD ["python", "-m", "streamlit", "run", "src/mangetamain/main.py"]