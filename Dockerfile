# =============================================================================
# Japanese Mispronunciation Detection (MDD) - Dockerfile
# =============================================================================
#
# Multi-stage build for the Japanese MDD training/inference environment.
#
# Build:
#   docker build -t japanese-mdd:latest .
#
# Run training:
#   docker run --gpus all --env-file .env \
#     -v ./data:/app/data -v ./outputs:/app/outputs \
#     japanese-mdd:latest scripts/train.py
#
# Run inference:
#   docker run --gpus all \
#     -v ./data:/app/data -v ./outputs:/app/outputs \
#     japanese-mdd:latest scripts/inference.py \
#       inference.checkpoint_path=outputs/checkpoints/best.ckpt
#
# For GPU support, use NVIDIA Container Toolkit:
#   https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/
#
# For CUDA-enabled base image, replace python:3.11-slim with:
#   nvidia/cuda:12.1.0-runtime-ubuntu22.04
# and install Python manually in the base stage.
# =============================================================================

# ===========================================================================
# Stage 1: Builder — install dependencies in a virtual environment
# ===========================================================================
FROM python:3.11-slim AS builder

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies required for building Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create a virtual environment for clean dependency isolation
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies (cached layer — only rebuilds on requirements change)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt

# ===========================================================================
# Stage 2: Runtime — lean production image
# ===========================================================================
FROM python:3.11-slim AS runtime

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install only runtime system dependencies (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy the virtual environment from the builder stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set the working directory
WORKDIR /app

# Copy project source code, scripts, configuration, and package metadata
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY configs/ /app/configs/
COPY pyproject.toml README.md /app/

# Install the project package in editable mode (source already copied)
RUN pip install --no-cache-dir -e .

# Create directories for data and outputs (to be mounted as volumes)
RUN mkdir -p /app/data /app/outputs

# Default command: show help
ENTRYPOINT ["python"]
CMD ["scripts/train.py", "--help"]
