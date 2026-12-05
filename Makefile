.PHONY: help env test lint typecheck check run-ui clean

help:
	@echo "marma development targets:"
	@echo "  make env        Create envs/.env from envs/.env.example (never overwrites)"
	@echo "  make test       Run the test suite"
	@echo "  make lint       Run Ruff"
	@echo "  make typecheck  Run mypy in strict mode"
	@echo "  make check      Run lint, typecheck, and tests"
	@echo "  make run-ui     Start the local demo UI on http://127.0.0.1:5001"
	@echo "  make clean      Remove build and cache artifacts"

env:
	@if [ -f envs/.env ]; then \
		echo "envs/.env already exists; leaving it untouched."; \
	else \
		cp envs/.env.example envs/.env; \
		echo "Created envs/.env. Add your OPENAI_API_KEY to it."; \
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

clean:
	rm -rf dist build .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
