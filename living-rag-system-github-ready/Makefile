.PHONY: install dev lint test fmt

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

lint:
	ruff check .
	black --check .

fmt:
	ruff check . --fix
	black .

test:
	pytest -q
