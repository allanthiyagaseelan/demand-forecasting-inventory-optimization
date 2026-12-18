PY ?= python
DATA ?= data/m5
MAX_ITEMS ?=            # e.g. make forecast MAX_ITEMS=500 for a laptop run
TIME_LIMIT ?= 30

ITEMS_FLAG = $(if $(MAX_ITEMS),--max-items $(MAX_ITEMS),)

.PHONY: install test lint data forecast optimize sensitivity figures readme pipeline app demo clean

install:        ## package + app + dev tools, editable
	$(PY) -m pip install -e ".[app,dev]"

test:
	$(PY) -m pytest --cov=inventory_opt --cov-report=term-missing

lint:
	ruff check .

data:           ## needs a Kaggle API token and the competition rules accepted on kaggle.com
	kaggle competitions download -c m5-forecasting-accuracy -p $(DATA)
	cd $(DATA) && unzip -o m5-forecasting-accuracy.zip

forecast:
	$(PY) -m inventory_opt.forecast --data-dir $(DATA) $(ITEMS_FLAG)

optimize:
	$(PY) -m inventory_opt.optimize --forecasts outputs/forecasts.csv --time-limit $(TIME_LIMIT)

sensitivity:
	$(PY) -m inventory_opt.sensitivity --forecasts outputs/forecasts.csv --max-items 300

figures:
	$(PY) -m inventory_opt.plots --outputs outputs --figures reports/figures

readme:         ## copy the numbers from outputs/*.json into README.md
	$(PY) scripts/update_readme.py

pipeline: forecast optimize sensitivity figures readme

app:
	streamlit run app/streamlit_app.py

demo:           ## whole pipeline on synthetic data (~1 min); results go to outputs_demo/, README untouched
	$(PY) -m inventory_opt.synthetic --out data/synthetic --items 60 --stores 3
	$(PY) -m inventory_opt.forecast --data-dir data/synthetic --out outputs_demo
	$(PY) -m inventory_opt.optimize --forecasts outputs_demo/forecasts.csv --out outputs_demo --time-limit 10
	$(PY) -m inventory_opt.sensitivity --forecasts outputs_demo/forecasts.csv --out outputs_demo --max-items 60 --time-limit 5
	$(PY) -m inventory_opt.plots --outputs outputs_demo --figures outputs_demo/figures

clean:
	rm -rf .pytest_cache .ruff_cache .coverage outputs_demo data/synthetic
