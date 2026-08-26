PYTHON ?= python3
PIP := $(PYTHON) -m pip
CORE_COVERAGE := */data/schema.py,*/data/mapping.py,*/data/filters.py,*/factors/core.py,*/factors/alignment.py,*/factors/preprocess.py,*/factors/registry.py,*/backtest/metrics.py,*/backtest/costs.py,*/backtest/realistic.py,*/models/base.py,*/models/baseline.py,*/models/linear.py,*/models/nonlinear.py,*/models/leakage.py

.PHONY: install lint format test coverage demo-data demo-run app clean

install:
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,app,report,service]"

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check src tests app service scripts code.py
	$(PYTHON) -m mypy

format:
	$(PYTHON) -m ruff check --fix src tests app service scripts code.py
	$(PYTHON) -m ruff format src tests app service scripts code.py

test:
	$(PYTHON) -m pytest -q

coverage:
	$(PYTHON) -m pytest --cov=quantfactorlab --cov-report=term-missing --cov-report=xml --cov-fail-under=55
	$(PYTHON) -m coverage report --include='$(CORE_COVERAGE)' --fail-under=75

demo-data:
	$(PYTHON) scripts/generate_synthetic_market.py --output-dir data/demo --stocks 80 --days 360 --seed 20260826

demo-run: demo-data
	$(PYTHON) -m quantfactorlab --config configs/demo.yaml --run-id demo-local --backtest-mode realistic

app:
	$(PYTHON) -m streamlit run app/Home.py

clean:
	rm -rf .coverage coverage.xml htmlcov .pytest_cache .ruff_cache .mypy_cache build dist
