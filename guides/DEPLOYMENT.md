# Deployment Guide

This guide explains how to prepare and deploy the **mangetamain** Streamlit application for distribution, whether for teacher evaluation, public sharing, or production use.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Data Preparation](#data-preparation)
3. [GitHub Release Setup](#github-release-setup)
4. [Docker Deployment](#docker-deployment)
5. [Alternative Deployment Options](#alternative-deployment-options)
6. [Troubleshooting](#troubleshooting)

---

## Quick Start

### For Users (Running the App)

**Option 1: Docker (Recommended)**
```bash
docker run --rm -p 8501:8501 ghcr.io/vlod08/mangetamain:latest
# OR
docker run --rm -p 8501:8501 mangetamain:latest
```
Access the app at http://localhost:8501

**Option 2: Local Python**
```bash
# Clone the repository
git clone https://github.com/Vlod08/mangetamain.git
cd mangetamain

# Install dependencies
poetry install

# Run the app (data downloads automatically)
poetry run streamlit run src/mangetamain/main.py
```

---

## Data Preparation

Before deploying, you need to preprocess the raw CSV files into optimized Parquet format.

### Step 1: Obtain Raw Data

Download the Food.com dataset from Kaggle:
- https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions

Place these files in the `data/` directory:
- `RAW_recipes.csv`
- `RAW_interactions.csv`
- `countries.json` (already included in repository)

### Step 2: Run Preprocessing Script

```bash
# From project root
python scripts/prepare_data.py

# Or with custom directories
python scripts/prepare_data.py --input-dir ./raw_data --output-dir ./data
```

This script:
- Cleans and normalizes the data
- Adds country and season columns
- Computes TF-IDF signatures for countries/seasons
- Exports to compressed Parquet files
- Generates SHA256 checksums

**Output files in `data/`:**
```
recipes.parquet           (~20-30 MB)
interactions.parquet      (~40-60 MB)
checksums.sha256
signatures_country.json   (optional)
signatures_season.json    (optional)
preprocessing_metadata.json
```

### Step 3: Verify Output

```bash
# Check file sizes
ls -lh data/*.parquet

# Verify checksums
cd data && sha256sum -c checksums.sha256
```

---

## GitHub Release Setup

After preprocessing, upload the Parquet files to a GitHub Release for automatic downloading.

### Step 1: Create a Release

1. Go to your repository on GitHub
2. Click **Releases** → **Create a new release**
3. Create a new tag (e.g., `v1.0-data`)
4. Title: "Data Release v1.0"
5. Description: Include file sizes and checksums

### Step 2: Upload Files

Attach these files to the release:
- `recipes.parquet`
- `interactions.parquet`
- `checksums.sha256`
- (Optional) `signatures_country.json`
- (Optional) `signatures_season.json`

### Step 3: Update Configuration

Edit `src/mangetamain/config.py`:

```python
# Update the data version tag
DATA_VERSION = "v1.0-data"

# Update checksums (from checksums.sha256)
DATA_CHECKSUMS = {
    RECIPES_PARQUET: "abc123...",  # Replace with actual SHA256
    INTERACTIONS_PARQUET: "def456...",  # Replace with actual SHA256
}
```

### Verify Download URL

The download URL will be:
```
https://github.com/Vlod08/mangetamain/releases/download/v1.0-data/recipes.parquet
```

---

## Docker Deployment

### Building the Image

**With bundled data (recommended):**
```bash
# Ensure parquet files exist in data/ OR will be downloaded during build
docker build -t mangetamain:latest .
```

**Without data (lightweight, downloads at runtime):**
```bash
docker build --build-arg INCLUDE_DATA=false -t mangetamain:lite .
```

### Running the Container

```bash
# Basic run
docker run --rm -p 8501:8501 mangetamain:latest

# With persistent data volume (optional)
docker run --rm -p 8501:8501 -v mangetamain_data:/opt/mangetamain/data mangetamain:latest

# With custom port
docker run --rm -p 8080:8501 mangetamain:latest
```

### Publishing to Container Registry

**GitHub Container Registry:**
```bash
# Login
echo $GITHUB_TOKEN | docker login ghcr.io -u USERNAME --password-stdin

# Tag
docker tag mangetamain:latest ghcr.io/vlod08/mangetamain:latest
docker tag mangetamain:latest ghcr.io/vlod08/mangetamain:v1.0.0

# Push
docker push ghcr.io/vlod08/mangetamain:latest
docker push ghcr.io/vlod08/mangetamain:v1.0.0
```

**Docker Hub:**
```bash
docker login
docker tag mangetamain:latest vlod08/mangetamain:latest
docker push vlod08/mangetamain:latest
```

---

## Alternative Deployment Options

### Streamlit Community Cloud

1. Fork the repository to your GitHub account
2. Go to https://share.streamlit.io
3. Connect your GitHub account
4. Deploy from the repository
5. Set secrets for any API keys in the Streamlit Cloud dashboard

**Note:** Streamlit Cloud has memory limits. Large datasets may require optimization.

### Heroku

```bash
# Create Procfile
echo "web: streamlit run src/mangetamain/main.py --server.port=\$PORT" > Procfile

# Create app
heroku create mangetamain-app

# Set buildpacks
heroku buildpacks:set heroku/python

# Deploy
git push heroku main
```

### Railway / Render

Both platforms support Docker deployments. Simply connect your GitHub repository and they will detect the Dockerfile.

---

## Troubleshooting

### Data Download Fails

**Symptoms:**
- "Could not download or locate the required data files"
- Network timeout errors

**Solutions:**
1. Check internet connectivity
2. Verify GitHub Release URL is accessible
3. Download files manually and place in `data/` directory
4. Check firewall/proxy settings

### Docker Build Fails

**Symptoms:**
- Poetry installation errors
- Missing dependencies

**Solutions:**
```bash
# Clean build (no cache)
docker build --no-cache -t mangetamain:latest .

# Check available disk space
docker system df
docker system prune
```

### Out of Memory

**Symptoms:**
- Container killed
- Streamlit crashes on clustering/similarity pages

**Solutions:**
```bash
# Increase Docker memory limit
docker run --rm -p 8501:8501 --memory=4g mangetamain:latest
```

### Slow First Load

The first load includes:
1. Data download (if not bundled): ~1-2 minutes
2. Data preprocessing: ~30-60 seconds
3. Loading into memory: ~10-20 seconds

Subsequent loads are much faster as data is cached.

---

## For Evaluators / Teachers

The simplest way to run the application:

```bash
# Option 1: Docker (no setup required)
docker run --rm -p 8501:8501 ghcr.io/vlod08/mangetamain:latest

# Option 2: Local with Poetry
git clone https://github.com/Vlod08/mangetamain.git
cd mangetamain
poetry install
poetry run streamlit run src/mangetamain/main.py
```

Data will be downloaded automatically on first run (~70 MB total).

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     User / Evaluator                         │
│                          │                                   │
│                          ▼                                   │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              GitHub Release                          │   │
│   │   recipes.parquet + interactions.parquet            │   │
│   └─────────────────────────────────────────────────────┘   │
│                          │                                   │
│                    (auto-download)                          │
│                          │                                   │
│                          ▼                                   │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              Streamlit Application                   │   │
│   │                                                      │   │
│   │   ┌─────────┐  ┌─────────┐  ┌─────────────────┐    │   │
│   │   │ data/   │  │  core/  │  │  app/pages/     │    │   │
│   │   │ loader  │─▶│ dataset │─▶│  UI components  │    │   │
│   │   └─────────┘  └─────────┘  └─────────────────┘    │   │
│   │                                                      │   │
│   └─────────────────────────────────────────────────────┘   │
│                          │                                   │
│                          ▼                                   │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              Browser (localhost:8501)               │   │
│   └─────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

---

## Checklist Before Submission

- [ ] Parquet files generated via `scripts/prepare_data.py`
- [ ] GitHub Release created with data files attached
- [ ] `config.py` updated with correct `DATA_VERSION`
- [ ] Docker image builds successfully
- [ ] Application runs with `docker run` command
- [ ] README.md includes quick start instructions
- [ ] All pages load without errors
