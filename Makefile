# =============================================================================
# Japanese Mispronunciation Detection (MDD) - Makefile
# =============================================================================
# Common commands for development, training, evaluation, and deployment.
#
# Usage:
#   make install        # Install dependencies
#   make train          # Train the model
#   make evaluate       # Evaluate on test set
#   make help           # Show all available targets
# =============================================================================

.PHONY: help install install-dev train evaluate inference test lint format \
        clean clean-all docker-build docker-run setup-data check

# Default target
.DEFAULT_GOAL := help

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

PYTHON         ?= python
PIP            ?= pip
PROJECT_NAME   := japanese-mdd
DOCKER_IMAGE   := $(PROJECT_NAME):latest
DOCKER_TAG     ?= latest

# Training defaults (override via CLI: make train EPOCHS=100 LR=1e-4)
EPOCHS         ?= 50
BATCH_SIZE     ?= 8
LR             ?= 3e-5
MODEL          ?= wav2vec2_ctc
EXPERIMENT     ?= japanese_mdd
EXTRA_ARGS     ?=

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------

help: ## Show this help message
	@echo "======================================================================"
	@echo "  $(PROJECT_NAME) - Development Commands"
	@echo "======================================================================"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""

# ---------------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------------

install: ## Install project dependencies
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev: ## Install project with development dependencies
	$(PIP) install -r requirements.txt
	$(PIP) install -e ".[dev]"
	pre-commit install

# ---------------------------------------------------------------------------
# Training & Evaluation
# ---------------------------------------------------------------------------

train: ## Train the MDD model (override: make train EPOCHS=100 MODEL=wav2vec2_mdd)
	$(PYTHON) scripts/train.py \
		model=$(MODEL) \
		training.max_epochs=$(EPOCHS) \
		training.batch_size=$(BATCH_SIZE) \
		training.optimizer.learning_rate=$(LR) \
		experiment_name=$(EXPERIMENT) \
		$(EXTRA_ARGS)

evaluate: ## Evaluate model on the test set (set CKPT=path/to/checkpoint)
	$(PYTHON) scripts/evaluate.py \
		inference.checkpoint_path=$(CKPT) \
		$(EXTRA_ARGS)

inference: ## Run inference on audio file(s) (set INPUT=path/to/audio CKPT=path/to/checkpoint)
	$(PYTHON) scripts/inference.py \
		inference.checkpoint_path=$(CKPT) \
		+inference.audio_path=$(INPUT) \
		$(EXTRA_ARGS)

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------

test: ## Run all tests
	$(PYTHON) -m pytest tests/ -v

test-cov: ## Run tests with coverage report
	$(PYTHON) -m pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

test-fast: ## Run tests excluding slow and GPU tests
	$(PYTHON) -m pytest tests/ -v -m "not slow and not gpu"

# ---------------------------------------------------------------------------
# Code Quality
# ---------------------------------------------------------------------------

lint: ## Run linter (ruff) on source code
	$(PYTHON) -m ruff check src/ tests/
	$(PYTHON) -m mypy src/

format: ## Format code with black and sort imports with ruff
	$(PYTHON) -m black src/ tests/
	$(PYTHON) -m ruff check src/ tests/ --fix

check: ## Run all code quality checks (lint + format check + type check)
	$(PYTHON) -m black --check src/ tests/
	$(PYTHON) -m ruff check src/ tests/
	$(PYTHON) -m mypy src/

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

clean: ## Remove build artifacts, caches, and temporary files
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage

clean-all: clean ## Remove everything including outputs and data caches
	rm -rf outputs/ wandb/ tb_logs/

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

docker-build: ## Build Docker image
	docker build -t $(DOCKER_IMAGE) .

docker-run: ## Run training in Docker container (mount data/ and outputs/)
	docker run --gpus all \
		--env-file .env \
		-v $(PWD)/data:/app/data \
		-v $(PWD)/outputs:/app/outputs \
		$(DOCKER_IMAGE) \
		scripts/train.py $(EXTRA_ARGS)

# ---------------------------------------------------------------------------
# Data Setup
# ---------------------------------------------------------------------------

setup-data: ## Prepare dataset directory structure
	mkdir -p data/japanese_mdd/audio
	mkdir -p data/japanese_mdd/manifests
	mkdir -p data/noise
	@echo "Data directory structure created."
	@echo "Place your audio files in data/japanese_mdd/audio/"
	@echo "Place your manifest files in data/japanese_mdd/manifests/"
