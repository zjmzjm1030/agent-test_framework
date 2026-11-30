.PHONY: install test test-unit test-int cov demo clean

install:
	pip install -e ".[dev]"

test:
	pytest

test-unit:
	pytest tests/unit

test-int:
	pytest tests/integration

cov:
	pytest --cov=mini_agent --cov-report=term-missing

demo:
	PYTHONPATH=src python -m mini_agent.main "What is 25 * 4 + 10?"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov build dist *.egg-info
