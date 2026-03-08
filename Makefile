.PHONY: help setup run train test lint format clean viz

MODEL ?= v_jepa
PYTHON = uv run python

help:
	@echo "Usage:"
	@echo "  make run MODEL=v_jepa"
	@echo "  make train MODEL=v_jepa"
	@echo ""
	@echo "Targets:"
	@echo "  setup    - Install dependencies"
	@echo "  run      - Run model script"
	@echo "  train    - Train model"
	@echo "  viz      - Run visualization"
	@echo "  test     - Run pytest"
	@echo "  lint     - Run ruff"
	@echo "  format   - Format code"
	@echo "  clean    - Remove caches and venv"

setup:
	uv sync

run:
	$(PYTHON) ami/models/$(MODEL)/visual_encoder.py

train:
	$(PYTHON) ami/models/$(MODEL)/train.py

viz:
	$(PYTHON) -m ami.interpretabilty.$(MODEL)_viz --dataset

test:
	uv run pytest tests

lint:
	uv run ruff check .

format:
	uv run ruff format .

clean:
	rm -rf .venv
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type d -name ".uv" -exec rm -rf {} +