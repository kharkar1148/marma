.PHONY: help env test lint typecheck check run-ui eval eval-live eval-record clean

help:
	@echo "marma development targets:"
	@echo "  make env        Create envs/.env from envs/.env.example (never overwrites)"
	@echo "  make test       Run the test suite"
	@echo "  make lint       Run Ruff"
	@echo "  make typecheck  Run mypy in strict mode"
	@echo "  make check      Run lint, typecheck, and tests"
	@echo "  make run-ui     Start the local demo UI on http://127.0.0.1:5001"
	@echo "  make eval       Run deterministic replay evals (no API key)"
	@echo "  make eval-live  Run evals against the configured live model"
	@echo "  make eval-record Record replay cassettes from the live model"
	@echo "  make clean      Remove build and cache artifacts"

env:
	@if [ -f envs/.env ]; then \
		echo "envs/.env already exists; leaving it untouched."; \
	else \
		cp envs/.env.example envs/.env; \
		echo "Created envs/.env. Add your MARMA_API_KEY to it (or configure a keyless endpoint)."; \
	fi

test:
	poetry run pytest

lint:
	poetry run ruff check .

typecheck:
	poetry run mypy

check: lint typecheck test

run-ui:
	poetry run python examples/ui/server.py

eval:
	poetry run python -m evals run --suite all --mode replay

eval-live:
	poetry run python -m evals run --suite all --mode live

eval-record:
	poetry run python -m evals run --suite all --mode record

clean:
	rm -rf dist build .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
